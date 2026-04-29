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

    using RestrictedBoltzmannMachines: RBM, Gaussian, Binary, initialize!, gpu, cpu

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
# Define model-training task
# ----------------------------------------------------------
@everywhere function train_rbm_job(
    fname::String,
    nhidden::Int,
    hidden_start::Int,
    gpu_id::Int,
    train_data,
    q,
)

    CUDA.device!(gpu_id)

    nvisible = size(train_data, 1)

    @assert hidden_start >= 1
    @assert hidden_start <= nhidden "hidden_start=$hidden_start must be <= nhidden=$nhidden"

    hidden_range = hidden_start:nhidden

    @info "Training $fname with nhidden=$nhidden and hidden_range=$hidden_range"

    rbm = RBM(
        Gaussian((nvisible,)),
        Binary((nhidden,)),
        zeros(Float32, nvisible, nhidden),
    )

    rbm_gpu = gpu(rbm)

    data_gpu = cu(Float32.(train_data))
    q_gpu = reshape(cu(Float32.(q)), :, 1)

    initialize!(rbm_gpu, data_gpu)

    training_ok = true

    try
        AdvRBMs.advpcd!(
            rbm_gpu,
            data_gpu;
            batchsize = 256,
            iters = 300000,
            steps = 100,
            optim = Adam(1f-5, (0.9, 0.999)),
            l2l1_weights = 0.05,
            qs = [q_gpu],
            ℋs = [CartesianIndices((hidden_range,))],
        )
    catch e
        training_ok = false
        @warn "Training failed on pid=$(myid()) for $fname: $e"
    end

    if !training_ok
        @warn "Skipping save for failed model $fname"
        return nothing
    end

    rbm_cpu = cpu(rbm_gpu)

    outdir = dirname(fname)
    if outdir != ""
        mkpath(outdir)
    end

    JLD2.save_object(fname, rbm_cpu)

    @info "Saved trained RBM: $fname"

    return fname
end

# ----------------------------------------------------------
# Job definitions
# ----------------------------------------------------------
hidden_start = 2

# Vary the total number of hidden units.
# The adversarial hidden range will be hidden_start:nhidden.
hidden_sizes = parse.(Int, split(get(ENV, "HIDDEN_SIZES", "50,100,150,250,500"), ","))

outdir = get(ENV, "RBM_OUTDIR", "artifacts/rbms")
mkpath(outdir)

jobs = [
    (
        joinpath(outdir, "Binary_hidden_$(nhidden)_start_$(hidden_start).jld2"),
        nhidden,
    )
    for nhidden in hidden_sizes
]

println("Jobs:")
for (fname, nhidden) in jobs
    println("  $fname with nhidden=$nhidden and hidden_range=$(hidden_start):$(nhidden)")
end

# ----------------------------------------------------------
# Multi-GPU Dispatch
# ----------------------------------------------------------
@everywhere function run_job_chunk(jobs_chunk, gpu_id, hidden_start, train_data, q)
    CUDA.device!(gpu_id)

    @info "Worker $(myid()) bound to GPU $gpu_id"

    for (fname, nhidden) in jobs_chunk
        @info "[Worker $(myid())] starting $fname on GPU=$gpu_id"

        train_rbm_job(
            fname,
            nhidden,
            hidden_start,
            gpu_id,
            train_data,
            q,
        )

        @info "[Worker $(myid())] finished $fname on GPU=$gpu_id"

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
        @spawnat pid run_job_chunk(
            job_chunks[chunk_idx],
            gpu_id,
            hidden_start,
            train_data,
            q,
        )
    )
end

@info "Waiting for training jobs..."
fetch.(futs)
@info "All RBM jobs finished!"
