using LinearAlgebra
using Distributions
using Plots

include("kernels.jl")
include("kernel_matrix.jl")
include("../data/load_data.jl")


function vary_random_features_and_plot()

    # Load synthetic dataset
    d = Uniform(-pi, pi)
    N = 100
    x = rand(d, N)
    X = reshape(x, 1, N)
    λ = 1e-2
    y = sin.(2 .* x) .+ (λ .* randn(N))
    k = rbf_kernel

    # Plotting
    plots = Plots.Plot[]

    # Build kernel matrix
    svec = [1, 2, 5, 10, 20]
    M = 500
    xgrid = range(-pi, pi, M)
    for s in svec

        # Random Fourier features approximation
        d, N = size(X)
        ω = randn(d, s)
        Z = [exp(im * dot(ω[:,j], X[:,i])) for i=1:N, j=1:s] ./sqrt(s)
        # Use push-forward to solve in feature space
        w = (Z' * Z + λ*I) \ (Z' * y)

        # Evaluate kernel regressor
        # Need to use the Fourier features
        ygrid = real([exp(im * ω[1,j] * xgrid[i])/sqrt(s) for i=1:M, j=1:s] * w)
        
        # Plot and add to vector
        p = scatter(x, y; title="s=$s", alpha=0.3)
        plot!(p, xgrid, ygrid, alpha=1.0)
        push!(plots, p)
    end

    # Exact solution
    data = KernelMatrix(k, X)
    K = build_kernel_matrix(data)
    α = (K + λ*I) \ y
    ygrid = [k(xgrid[i], x[j]) for i=1:M, j=1:N] * α
    p = scatter(x, y; title="full", alpha=0.3)
    plot!(p, xgrid, ygrid)
    push!(plots, p)

    # Plot
    plot(plots...; layout=(2,3), size=(1200, 700))

end



display(vary_random_features_and_plot())
