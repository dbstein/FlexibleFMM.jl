# The FFT translations' product kernels alone on the finest level of a full tree, random spectra
# (a zero chunk after the last parent), against the first (R1).
# julia --check-bounds=no --project=bench/cuda bench/method_comparison/fft_m2l_products.jl   (L=5 PS=6,8)
include(joinpath(@__DIR__, "fft_m2l_proto.jl"))
L = parse(Int, get(ENV, "L", "5"))
be = CUDABackend()
for p in parse.(Int, split(get(ENV, "PS", "6,8"), ","))
    nf = (p + 1) * 4p^2
    Kr, Ki = map(CuArray, block_tables(p)); Kc = CuArray(complex.(Array(Kr), Array(Ki)))
    nT = 8^(L - 1)
    Sh = rand(ComplexF32, 8 * nf * (nT + 1)); Sh[8nf*nT+1:end] .= 0
    S = CuArray(Sh); U = similar(S)
    nbr = CuArray(colleagues(L - 1))
    pairs = count(>(0), Array(nbr))
    fl = 512.0 * nf * pairs
    ref = nothing
    for (name, R, gp) in [("R1", 1, 128), ("F4", 4, 128), ("G2", 2, 128), ("G4", 4, 128), ("G8", 8, 128), ("G4/256", 4, 256), ("G2/256", 2, 256), ("G8/64", 8, 64)]
        k = getfield(Main, Symbol(startswith(name, "R") ? :prodR : startswith(name, "F") ? :prodF : :prodG, R, :!))(be, gp)
        per = startswith(name, "R") ? 1 : 8
        nTB = cld(nT, (gp ÷ per) * R)
        f() = k(U, S, Kc, nbr, 1.0f0, nT, nf, nTB; ndrange=gp * nTB * nf)
        t = elapsed(f)
        u = Array(U)[1:8nf*nT]
        ref === nothing && (ref = u)
        @printf("level %d p %d %-7s %7.3f ms %5.1f TFLOP/s  (differs from R1 by %.1e)\n", L, p, name, 1e3t, fl / t / 1e12, maximum(abs, u .- ref) / maximum(abs, ref))
    end
end
