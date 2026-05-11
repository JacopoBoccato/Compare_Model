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
# Dataset loading and sampling
# ----------------------------------------------------------
@everywhere function normalize_if_needed(v; atol=1e-8)
    nv = norm(v)

    if isapprox(nv, 1.0; atol=atol)
        return v
    end

    @assert nv > atol "Cannot normalize a vector with near-zero norm"

    return v / nv
end

@everywhere function npz_scalar_float(param, key::String)
    haskey(param, key) || error("Missing key '$key' in dataset. Expected s, g, sigma, and C.")
    value = param[key]
    if value isa Number
        return Float64(value)
    end
    return Float64(only(value))
end

@everywhere function sample_gaussian_mixture(data_npz::String, sigma_override::Union{Nothing,Float64}, n_per_class::Int, seed::Int)
    param = npzread(data_npz)

    s = normalize_if_needed(Vector{Float64}(param["s"]))
    g = normalize_if_needed(Vector{Float64}(param["g"]))
    sigma = sigma_override === nothing ? npz_scalar_float(param, "sigma") : sigma_override
    C = Matrix{Float64}(param["C"])

    n = length(s)

    @assert length(g) == n
    @assert size(C) == (n, n)
    @assert isapprox(norm(s), 1.0; atol=1e-8)
    @assert isapprox(norm(g), 1.0; atol=1e-8)

    Random.seed!(seed)

    # X ~ N(0, C)
    dist1 = MvNormal(zeros(n), Symmetric(C))
    X = rand(dist1, n_per_class)   # size n × N

    # Y ~ N(s, C + sigma * g*g')
    dist2 = MvNormal(s, Symmetric(C + sigma * (g * g')))
    Y = rand(dist2, n_per_class)   # size n × N

    # Training data: each column is a sample. q is the adversarial direction.
    train_data = hcat(X, Y)
    q = g

    @assert length(q) == size(train_data, 1)

    return train_data, q, sigma
end

function dataset_files()
    data_npz = get(ENV, "DATA_NPZ", "")
    if data_npz != ""
        isfile(data_npz) || error("DATA_NPZ does not exist: $data_npz")
        return [data_npz]
    end

    data_dir = get(ENV, "DATA_DIR", "artifacts/data")
    isdir(data_dir) || error("Dataset directory does not exist: $data_dir")

    files = sort(filter(f -> endswith(lowercase(f), ".npz"), readdir(data_dir; join=true)))
    isempty(files) && error("No .npz datasets found in $data_dir")
    return files
end

function dataset_name(path::String)
    return splitext(basename(path))[1]
end

# ----------------------------------------------------------
# Define model-training task
# ----------------------------------------------------------
@everywhere function train_rbm_job(
    data_npz::String,
    fname::String,
    nhidden::Int,
    hidden_start::Int,
    gpu_id::Int,
    sigma_override::Union{Nothing,Float64},
    n_per_class::Int,
    seed::Int,
)

    CUDA.device!(gpu_id)

    train_data, q, sigma = sample_gaussian_mixture(data_npz, sigma_override, n_per_class, seed)
    @info "Loaded $data_npz with train_data size=$(size(train_data)) and sigma=$sigma"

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
hidden_start = parse(Int, get(ENV, "HIDDEN_START", "2"))
nhidden = parse(Int, get(ENV, "RBM_HIDDEN_UNITS", "100"))
outdir = get(ENV, "RBM_OUTDIR", "artifacts/rbms")
n_per_class = parse(Int, get(ENV, "N_PER_CLASS", "10000"))
sigma_env = strip(get(ENV, "SIGMA", ""))
sigma_override = isempty(sigma_env) ? nothing : parse(Float64, sigma_env)
base_seed = parse(Int, get(ENV, "SEED", "123"))

mkpath(outdir)

datasets = dataset_files()

jobs = [
    (
        data_npz,
        joinpath(
            outdir,
            dataset_name(data_npz),
            "Binary_hidden_$(nhidden)_start_$(hidden_start).jld2",
        ),
        nhidden,
        base_seed + dataset_idx - 1,
    )
    for (dataset_idx, data_npz) in enumerate(datasets)
]

println("Jobs:")
for (data_npz, fname, job_nhidden, seed) in jobs
    println("  dataset=$data_npz -> $fname with nhidden=$job_nhidden, hidden_range=$(hidden_start):$(job_nhidden), seed=$seed")
end

# ----------------------------------------------------------
# Multi-GPU Dispatch
# ----------------------------------------------------------
@everywhere function run_job_chunk(jobs_chunk, gpu_id, hidden_start, sigma_override, n_per_class)
    CUDA.device!(gpu_id)

    @info "Worker $(myid()) bound to GPU $gpu_id"

    for (data_npz, fname, nhidden, seed) in jobs_chunk
        @info "[Worker $(myid())] starting $fname on GPU=$gpu_id"

        train_rbm_job(
            data_npz,
            fname,
            nhidden,
            hidden_start,
            gpu_id,
            sigma_override,
            n_per_class,
            seed,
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
            sigma_override,
            n_per_class,
        )
    )
end

@info "Waiting for training jobs..."
fetch.(futs)
@info "All RBM jobs finished!"
