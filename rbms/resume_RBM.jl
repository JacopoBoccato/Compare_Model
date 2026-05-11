#!/usr/bin/env julia

using Distributed
using CUDA

# ----------------------------------------------------------
# Launch workers: one per GPU
# ----------------------------------------------------------
if nprocs() == 1
    ngpus = length(CUDA.devices())
    @info "Found $ngpus GPUs"
    ngpus == 0 && error("No CUDA GPUs detected!")

    project = Base.active_project()
    project === nothing && error("Run Julia with --project pointing to an environment containing the required packages.")
    addprocs(ngpus; exeflags="--project=$(project)")
end

@info "Workers launched: $(nworkers())"

@everywhere using CUDA

# ----------------------------------------------------------
# Imports shared across workers
# ----------------------------------------------------------
@everywhere begin
    using LinearAlgebra
    using Random
    using Distributions

    using RestrictedBoltzmannMachines: gpu, cpu

    using Optimisers: Adam
    using AdvRBMs
    using JLD2
    using NPZ
end

# ----------------------------------------------------------
# Load generated Python data
# ----------------------------------------------------------
data_npz = get(ENV, "DATA_NPZ", "artifacts/generated_data.npz")
param = npzread(data_npz)

s = Vector{Float64}(param["s"])
g = Vector{Float64}(param["g"])
C = Matrix{Float64}(param["C"])

function normalize_if_needed(v; atol=1e-8)
    nv = norm(v)

    if isapprox(nv, 1.0; atol=atol)
        return v
    end

    @assert nv > atol "Cannot normalize a vector with near-zero norm"

    return v / nv
end

println("norm(s) before = ", norm(s))
println("norm(g) before = ", norm(g))

s = normalize_if_needed(s)
g = normalize_if_needed(g)

println("norm(s) after = ", norm(s))
println("norm(g) after = ", norm(g))

@assert isapprox(norm(s), 1.0; atol=1e-8)
@assert isapprox(norm(g), 1.0; atol=1e-8)

# ----------------------------------------------------------
# Generate Gaussian samples
# ----------------------------------------------------------
n = length(s)

@assert length(g) == n
@assert size(C) == (n, n)

Random.seed!(123)

N = parse(Int, get(ENV, "N_PER_CLASS", "10000"))
sigma = parse(Float64, get(ENV, "SIGMA", "0.5"))

# X ~ N(0, C)
μ1 = zeros(n)
Σ1 = Symmetric(C)

dist1 = MvNormal(μ1, Σ1)
X = rand(dist1, N)   # size n × N

# Y ~ N(s, C + sigma * g*g')
μ2 = s
Σ2 = Symmetric(C + sigma * (g * g'))

dist2 = MvNormal(μ2, Σ2)
Y = rand(dist2, N)   # size n × N

# Training data: each column is a sample
train_data = hcat(X, Y)

println("size(X) = ", size(X))
println("size(Y) = ", size(Y))
println("size(train_data) = ", size(train_data))

# ----------------------------------------------------------
# Define adversarial direction q
# ----------------------------------------------------------
q = g

@assert length(q) == size(train_data, 1)

# ----------------------------------------------------------
# Resume-training configuration
# ----------------------------------------------------------
rbm_repo_dir = get(ENV, "RBM_REPO_DIR", get(ENV, "RBM_OUTDIR", "artifacts/rbms"))
overwrite = lowercase(get(ENV, "OVERWRITE_RBMS", "true")) in ("1", "true", "yes")
resume_iters = parse(Int, get(ENV, "RESUME_ITERS", "300000"))

resume_outdir = overwrite ? rbm_repo_dir : "artifacts/rbms_resumed"
mkpath(resume_outdir)

hidden_start = 2

function find_rbm_files(root::AbstractString)
    isdir(root) || error("RBM repository directory does not exist: $root")
    files = String[]
    for (dir, _, names) in walkdir(root)
        for name in names
            endswith(name, ".jld2") && push!(files, joinpath(dir, name))
        end
    end
    return sort(files)
end

function resumed_output_path(path::AbstractString, rbm_repo_dir::AbstractString, resume_outdir::AbstractString, overwrite::Bool)
    overwrite && return path
    rel = relpath(path, rbm_repo_dir)
    return joinpath(resume_outdir, rel)
end

rbm_files = find_rbm_files(rbm_repo_dir)
isempty(rbm_files) && error("No .jld2 RBM files found under $rbm_repo_dir")

jobs = [
    (
        inpath,
        resumed_output_path(inpath, rbm_repo_dir, resume_outdir, overwrite),
    )
    for inpath in rbm_files
]

println("Resume jobs:")
println("  RBM_REPO_DIR = ", rbm_repo_dir)
println("  RESUME_RBM_OUTDIR = ", resume_outdir)
println("  OVERWRITE_RBMS = ", overwrite)
println("  RESUME_ITERS = ", resume_iters)
for (inpath, outpath) in jobs
    println("  ", inpath, " -> ", outpath)
end

# ----------------------------------------------------------
# Define resume-training task
# ----------------------------------------------------------
@everywhere function _rbm_nhidden(rbm)
    hasproperty(rbm, :w) || error("Loaded object does not look like an RBM: missing field/property `w`")
    return size(rbm.w, ndims(rbm.w))
end

@everywhere function resume_rbm_job(
    inpath::String,
    outpath::String,
    hidden_start::Int,
    gpu_id::Int,
    train_data,
    q,
    resume_iters::Int,
)

    CUDA.device!(gpu_id)

    @info "Loading RBM for resume: $inpath"
    rbm = JLD2.load_object(inpath)
    nhidden = _rbm_nhidden(rbm)

    @assert hidden_start >= 1
    @assert hidden_start <= nhidden "hidden_start=$hidden_start must be <= nhidden=$nhidden for $inpath"

    hidden_range = hidden_start:nhidden

    @info "Resuming $inpath with nhidden=$nhidden and hidden_range=$hidden_range"

    rbm_gpu = gpu(rbm)

    data_gpu = cu(Float32.(train_data))
    q_gpu = reshape(cu(Float32.(q)), :, 1)

    training_ok = true

    try
        AdvRBMs.advpcd!(
            rbm_gpu,
            data_gpu;
            batchsize = 256,
            iters = resume_iters,
            steps = 100,
            optim = Adam(1f-5, (0.9, 0.999)),
            l2l1_weights = 0.05,
            qs = [q_gpu],
            ℋs = [CartesianIndices((hidden_range,))],
        )
    catch e
        training_ok = false
        @warn "Resume training failed on pid=$(myid()) for $inpath: $e"
    end

    if !training_ok
        @warn "Skipping save for failed model $inpath"
        return nothing
    end

    rbm_cpu = cpu(rbm_gpu)

    outdir = dirname(outpath)
    if outdir != ""
        mkpath(outdir)
    end

    JLD2.save_object(outpath, rbm_cpu)

    @info "Saved resumed RBM: $outpath"

    return outpath
end

# ----------------------------------------------------------
# Multi-GPU dispatch
# ----------------------------------------------------------
@everywhere function run_resume_job_chunk(
    jobs_chunk,
    gpu_id,
    hidden_start,
    train_data,
    q,
    resume_iters,
)
    CUDA.device!(gpu_id)

    @info "Worker $(myid()) bound to GPU $gpu_id"

    for (inpath, outpath) in jobs_chunk
        @info "[Worker $(myid())] starting resume $inpath on GPU=$gpu_id"

        resume_rbm_job(
            inpath,
            outpath,
            hidden_start,
            gpu_id,
            train_data,
            q,
            resume_iters,
        )

        @info "[Worker $(myid())] finished resume $inpath on GPU=$gpu_id"

        CUDA.reclaim()
    end

    return nothing
end

wks = workers()
ngpus = length(CUDA.devices())

@assert length(wks) == ngpus "Expected one worker per GPU, got $(length(wks)) workers for $ngpus GPUs"

# Split jobs into chunks, one chunk per worker
job_chunks = [jobs[i:length(wks):end] for i in 1:length(wks)]

futs = Future[]

for (chunk_idx, pid) in enumerate(wks)
    gpu_id = chunk_idx - 1

    push!(
        futs,
        @spawnat pid run_resume_job_chunk(
            job_chunks[chunk_idx],
            gpu_id,
            hidden_start,
            train_data,
            q,
           resume_iters,
        )
    )
end

@info "Waiting for resume-training jobs..."
fetch.(futs)
@info "All RBM resume-training jobs finished!"
