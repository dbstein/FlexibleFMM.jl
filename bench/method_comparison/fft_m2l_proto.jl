# FFT translations on a GPU: a prototype on a full octree, Float32, 3D Laplace (1/r).
#
# Every box carries values on a p³ lattice spanning it (a black box on equally spaced
# nodes; the cube's surface is the same lattice with its interior zero). A translation
# between two boxes of a level is a convolution on that lattice, so with the values
# padded to (2p)³:
#   forward   S_b = rfft(σ_b)                     a tensor transform, pruned DFT matrices
#   products  U_t = Σ_{pairs} κ̂_{d(t,s)} ⊙ S_s     per frequency, 8×8 blocks by parent pair
#   inverse   u_t = irfft(U_t)[0:p-1, …]           a tensor transform, pruned
# Layout: S[c, f, P], the 8 children of parent P contiguous at each frequency f.
#
# The product kernels tried (`docs/boxcode.md`, "FFT translations on a device"):
#   prod_kernel!  a work-item per (target parent, frequency), the blocks' real and imaginary parts
#                 in local memory;
#   prodR{1,2,4}  the same with complex blocks, R targets per work-item;
#   prodF{R}      a work-item per (target, output child), R targets each, its block row in registers;
#   prodG{R}      prodF with the colleague indices staged in local memory and the loads ahead of the
#                 arithmetic (G4 the fastest: 6-7 TFLOP/s on an RTX A6000, bound by L1).
# The kernels have no @inbounds: run with --check-bounds=no, as the logs were.
# The driver also times cuFFT's batched transforms of the padded lattices and the package's
# translations on the same tree (the cube compressed and by parent pairs, the black box).
#
# julia --check-bounds=no --project=bench/cuda bench/method_comparison/fft_m2l_proto.jl   (LEVELS=4,5 PS=4,6,8)
using KernelAbstractions, CUDA, CUDA.CUFFT, LinearAlgebra, Printf, Random, StaticArrays
using FlexibleFMM
using Base.Cartesian: @nexprs
const FFTW = FlexibleFMM.FFTW
const KA = KernelAbstractions

# ---------------------------------------------------------------- the tree
function morton(x, y, z, l)
    b = 0
    for k in 0:l-1
        b |= (((x >> k) & 1) << (3k)) | (((y >> k) & 1) << (3k + 1)) | (((z >> k) & 1) << (3k + 2))
    end
    return b
end
function demorton(b, l)
    x = y = z = 0
    for k in 0:l-1
        x |= ((b >> (3k)) & 1) << k
        y |= ((b >> (3k + 1)) & 1) << k
        z |= ((b >> (3k + 2)) & 1) << k
    end
    return (x, y, z)
end
const OFFS = [(ox, oy, oz) for oz in -1:1 for oy in -1:1 for ox in -1:1 if (ox, oy, oz) != (0, 0, 0)]
cbits(c) = (c & 1, (c >> 1) & 1, (c >> 2) & 1)
# colleagues of the parents at level lp: nbr[o, T] (1-based, 0 when outside)
function colleagues(lp)
    n = 1 << lp
    nb = zeros(Int32, 26, 8^lp)
    for T in 0:8^lp-1
        X, Y, Z = demorton(T, lp)
        for (o, (ox, oy, oz)) in enumerate(OFFS)
            x, y, z = X + ox, Y + oy, Z + oz
            (0 <= x < n && 0 <= y < n && 0 <= z < n) && (nb[o, T+1] = morton(x, y, z, lp) + 1)
        end
    end
    return nb
end

# ---------------------------------------------------------------- tables
kern(v) = (r = norm(v); r == 0 ? 0.0 : 1 / r)
# offset d (source minus target centre, in child widths) of child cs of colleague o from child ct
child_offset(o, ct, cs) = 2 .* OFFS[o] .+ cbits(cs) .- cbits(ct)
# the rfft of the kernel on the lattice differences for a child offset d, box width 1
function table(p, d)
    maximum(abs, d) <= 1 && return zeros(ComplexF64, p + 1, 2p, 2p)
    A = zeros(2p, 2p, 2p)
    h = 1 / (p - 1)
    for m3 in -(p-1):(p-1), m2 in -(p-1):(p-1), m1 in -(p-1):(p-1)
        A[mod(m1, 2p)+1, mod(m2, 2p)+1, mod(m3, 2p)+1] = kern(SVector(-d[1] + h * m1, -d[2] + h * m2, -d[3] + h * m3))
    end
    return FFTW.rfft(A)
end
# Kr/Ki[k, f], k = cs + 8ct + 64o (0-based): the 26 8×8 blocks at each frequency
function block_tables(p)
    nf = (p + 1) * 4p^2
    cache = Dict{NTuple{3,Int},Array{ComplexF64,3}}()
    Kc = zeros(ComplexF32, 1664, nf)
    for o in 1:26, ct in 0:7, cs in 0:7
        d = child_offset(o, ct, cs)
        t = get!(() -> table(p, d), cache, d)
        Kc[cs+8ct+64(o-1)+1, :] .= ComplexF32.(vec(t))
    end
    return real.(Kc), imag.(Kc)
end
function dft_matrices(p)
    N = (2p)^3
    A1 = [cispi(-k * j / p) for k in 0:p, j in 0:p-1]          # (p+1)×p, real input → half spectrum
    A2 = [cispi(-k * j / p) for k in 0:2p-1, j in 0:p-1]       # 2p×p
    B2 = [cispi(i * k / p) for i in 0:p-1, k in 0:2p-1]        # p×2p, the first p outputs only
    B1 = [(k == 0 || k == p ? 1 : 2) * cispi(i * k / p) / N for i in 0:p-1, k in 0:p]   # c2r, p×(p+1)
    f(M) = (Float32.(real.(M)), Float32.(imag.(M)))
    return f(A1), f(A2), f(B2), f(B1)
end

# ---------------------------------------------------------------- kernels
# forward: S[c, f, P] for box b = 8P + c (0-based), one workgroup per box
@kernel function fwd_kernel!(S, @Const(σ), @Const(A1r), @Const(A1i), @Const(A2r), @Const(A2i), nf::Int,
                             ::Val{P}, ::Val{N0}, ::Val{N1}, ::Val{N2}) where {P,N0,N1,N2}
    b = @index(Group, Linear) - 1
    t = Int(@index(Local, Linear)) - 1
    gs = @groupsize()[1]
    H = P + 1
    P2 = 2P
    xs = @localmem Float32 (N0,)
    b1r = @localmem Float32 (N1,)
    b1i = @localmem Float32 (N1,)
    b2r = @localmem Float32 (N2,)
    b2i = @localmem Float32 (N2,)
    i = t
    while i < N0
        xs[i+1] = σ[i+1, b+1]
        i += gs
    end
    @synchronize
    i = t
    while i < N1                      # b1[k1, j2, j3] = Σ_j1 A1[k1, j1] x[j1, j2, j3]
        k1 = i % H
        r = i ÷ H
        ar = 0.0f0
        ai = 0.0f0
        for j1 in 0:P-1
            x = xs[j1+P*r+1]
            ar = muladd(A1r[k1+1, j1+1], x, ar)
            ai = muladd(A1i[k1+1, j1+1], x, ai)
        end
        b1r[i+1] = ar
        b1i[i+1] = ai
        i += gs
    end
    @synchronize
    i = t
    while i < N2                      # b2[k1, k2, j3] = Σ_j2 A2[k2, j2] b1[k1, j2, j3]
        k1 = i % H
        r = i ÷ H
        k2 = r % P2
        j3 = r ÷ P2
        ar = 0.0f0
        ai = 0.0f0
        for j2 in 0:P-1
            q = k1 + H * (j2 + P * j3) + 1
            xr = b1r[q]
            xi = b1i[q]
            cr = A2r[k2+1, j2+1]
            ci = A2i[k2+1, j2+1]
            ar = muladd(cr, xr, muladd(-ci, xi, ar))
            ai = muladd(cr, xi, muladd(ci, xr, ai))
        end
        b2r[i+1] = ar
        b2i[i+1] = ai
        i += gs
    end
    @synchronize
    Pp = b >> 3
    c = b & 7
    i = t
    while i < nf                      # S[k1, k2, k3] = Σ_j3 A2[k3, j3] b2[k1, k2, j3]
        k12 = i % (H * P2)
        k3 = i ÷ (H * P2)
        ar = 0.0f0
        ai = 0.0f0
        for j3 in 0:P-1
            q = k12 + H * P2 * j3 + 1
            xr = b2r[q]
            xi = b2i[q]
            cr = A2r[k3+1, j3+1]
            ci = A2i[k3+1, j3+1]
            ar = muladd(cr, xr, muladd(-ci, xi, ar))
            ai = muladd(cr, xi, muladd(ci, xr, ai))
        end
        S[c+8*i+8*nf*Pp+1] = ComplexF32(ar, ai)
        i += gs
    end
end

# products: one work-item per (target parent T, frequency f), the warp's 32 targets at one f
# (the blocks broadcast from local memory); U[ct, f, T] = α Σ_o Σ_cs K[cs, ct, o; f] S[cs, f, nbr(o, T)]
@kernel function prod_kernel!(U, @Const(S), @Const(Kr), @Const(Ki), @Const(nbr), α::Float32, nT::Int, nf::Int, nTB::Int)
    g = @index(Group, Linear) - 1
    t = Int(@index(Local, Linear)) - 1
    gs = @groupsize()[1]
    fb = g ÷ nTB
    tb = g - fb * nTB
    kr = @localmem Float32 (1664,)
    ki = @localmem Float32 (1664,)
    i = t
    while i < 1664
        kr[i+1] = Kr[i+1, fb+1]
        ki[i+1] = Ki[i+1, fb+1]
        i += gs
    end
    @synchronize
    T = tb * gs + t
    if T < nT
        @nexprs 8 c -> (ar_c = 0.0f0; ai_c = 0.0f0)
        for o in 0:25
            q = Int(nbr[o+1, T+1])
            if q > 0
                base = 8 * fb + 8 * nf * (q - 1)
                @nexprs 8 c -> begin
                    s_c = S[base+c]
                    sr_c = real(s_c)
                    si_c = imag(s_c)
                end
                @nexprs 8 ct -> begin
                    @nexprs 8 cs -> begin
                        k = (cs - 1) + 8 * (ct - 1) + 64 * o + 1
                        mr = kr[k]
                        mi = ki[k]
                        ar_ct = muladd(mr, sr_cs, muladd(-mi, si_cs, ar_ct))
                        ai_ct = muladd(mr, si_cs, muladd(mi, sr_cs, ai_ct))
                    end
                end
            end
        end
        ob = 8 * fb + 8 * nf * T
        @nexprs 8 c -> (U[ob+c] = ComplexF32(α * ar_c, α * ai_c))
    end
end

# products, R targets per work-item (gs·R consecutive targets per group, at one frequency): each block entry,
# one complex load from local memory, serves R targets
for R in (1, 2, 4)
    name = Symbol(:prodR, R, :!)
    @eval @kernel function $name(U, @Const(S), @Const(Kc), @Const(nbr), α::Float32, nT::Int, nf::Int, nTB::Int)
        g = @index(Group, Linear) - 1
        t = Int(@index(Local, Linear)) - 1
        gs = @groupsize()[1]
        fb = g ÷ nTB
        tb = g - fb * nTB
        ks = @localmem ComplexF32 (1664,)
        i = t
        while i < 1664
            ks[i+1] = Kc[i+1, fb+1]
            i += gs
        end
        @synchronize
        @nexprs $R r -> (T_r = tb * gs * $R + (r - 1) * gs + t)
        @nexprs $R r -> (@nexprs 8 c -> (ar_r_c = 0.0f0; ai_r_c = 0.0f0))
        for o in 0:25
            @nexprs $R r -> begin
                q_r = T_r < nT ? Int(nbr[o+1, T_r+1]) : 0
                w_r = q_r > 0 ? 1.0f0 : 0.0f0
                base_r = 8 * fb + 8 * nf * (max(q_r, 1) - 1)
                @nexprs 8 c -> begin
                    s_r_c = S[base_r+c]
                    sr_r_c = w_r * real(s_r_c)
                    si_r_c = w_r * imag(s_r_c)
                end
            end
            @nexprs 8 ct -> begin
                @nexprs 8 cs -> begin
                    m = ks[(cs-1)+8*(ct-1)+64*o+1]
                    mr = real(m)
                    mi = imag(m)
                    @nexprs $R r -> begin
                        ar_r_ct = muladd(mr, sr_r_cs, muladd(-mi, si_r_cs, ar_r_ct))
                        ai_r_ct = muladd(mr, si_r_cs, muladd(mi, sr_r_cs, ai_r_ct))
                    end
                end
            end
        end
        @nexprs $R r -> begin
            if T_r < nT
                ob = 8 * fb + 8 * nf * T_r
                @nexprs 8 c -> (U[ob+c] = ComplexF32(α * ar_r_c, α * ai_r_c))
            end
        end
    end
end

# products, one work-item per (target, output child ct), R targets each: the 8 work-items of a target read
# its sources' chunks together (a broadcast), each holds its row of a block in registers for R targets;
# the blocks' rows padded to 9 entries in local memory (no bank conflicts)
for R in (1, 2, 4, 8)
    name = Symbol(:prodF, R, :!)
    @eval @kernel function $name(U, @Const(S), @Const(Kc), @Const(nbr), α::Float32, nT::Int, nf::Int, nTB::Int)
        g = @index(Group, Linear) - 1
        t = Int(@index(Local, Linear)) - 1
        gs = @groupsize()[1]
        fb = g ÷ nTB
        tb = g - fb * nTB
        ks = @localmem ComplexF32 (1872,)
        i = t
        while i < 1664
            o = i >> 6
            ct_ = (i >> 3) & 7
            cs_ = i & 7
            ks[cs_+9*(ct_+8*o)+1] = Kc[i+1, fb+1]
            i += gs
        end
        @synchronize
        ct = t & 7
        tl = t >> 3
        nl = gs >> 3
        @nexprs $R r -> (T_r = tb * nl * $R + (r - 1) * nl + tl; ar_r = 0.0f0; ai_r = 0.0f0)
        for o in 0:25
            kb = 9 * (ct + 8 * o)
            @nexprs 8 cs -> (k_cs = ks[kb+cs]; kr_cs = real(k_cs); ki_cs = imag(k_cs))
            @nexprs $R r -> begin
                q = T_r < nT ? Int(nbr[o+1, T_r+1]) : 0
                if q > 0
                    base = 8 * fb + 8 * nf * (q - 1)
                    @nexprs 8 cs -> begin
                        s = S[base+cs]
                        sr = real(s)
                        si = imag(s)
                        ar_r = muladd(kr_cs, sr, muladd(-ki_cs, si, ar_r))
                        ai_r = muladd(kr_cs, si, muladd(ki_cs, sr, ai_r))
                    end
                end
            end
        end
        @nexprs $R r -> begin
            if T_r < nT
                U[8*fb+8*nf*T_r+ct+1] = ComplexF32(α * ar_r, α * ai_r)
            end
        end
    end
end

# products as prodF, with the group's colleague indices staged in local memory first and all R targets'
# chunks loaded before the arithmetic; a missing colleague reads the zero chunk after the last parent (nT)
for R in (2, 4, 8)
    name = Symbol(:prodG, R, :!)
    @eval @kernel function $name(U, @Const(S), @Const(Kc), @Const(nbr), α::Float32, nT::Int, nf::Int, nTB::Int)
        g = @index(Group, Linear) - 1
        t = Int(@index(Local, Linear)) - 1
        gs = @groupsize()[1]
        fb = g ÷ nTB
        tb = g - fb * nTB
        ks = @localmem ComplexF32 (1872,)
        ns = @localmem Int32 (26 * 32 * $R,)
        nl = gs >> 3
        i = t
        while i < 1664
            o = i >> 6
            ct_ = (i >> 3) & 7
            cs_ = i & 7
            ks[cs_+9*(ct_+8*o)+1] = Kc[i+1, fb+1]
            i += gs
        end
        T0 = tb * nl * $R
        i = t
        while i < 26 * nl * $R
            j = i ÷ 26
            T = T0 + j
            ns[i+1] = T < nT ? nbr[i-26*j+1, T+1] : Int32(0)
            i += gs
        end
        @synchronize
        ct = t & 7
        tl = t >> 3
        @nexprs $R r -> (ar_r = 0.0f0; ai_r = 0.0f0)
        for o in 0:25
            kb = 9 * (ct + 8 * o)
            @nexprs 8 cs -> (k_cs = ks[kb+cs])
            @nexprs $R r -> begin
                q_r = Int(ns[o+26*((r-1)*nl+tl)+1])
                base_r = 8 * fb + 8 * nf * ifelse(q_r == 0, nT, q_r - 1)
            end
            @nexprs $R r -> (@nexprs 8 cs -> (s_r_cs = S[base_r+cs]))
            @nexprs $R r -> begin
                @nexprs 8 cs -> begin
                    ar_r = muladd(real(k_cs), real(s_r_cs), muladd(-imag(k_cs), imag(s_r_cs), ar_r))
                    ai_r = muladd(real(k_cs), imag(s_r_cs), muladd(imag(k_cs), real(s_r_cs), ai_r))
                end
            end
        end
        @nexprs $R r -> begin
            T_r = T0 + (r - 1) * nl + tl
            if T_r < nT
                U[8*fb+8*nf*T_r+ct+1] = ComplexF32(α * ar_r, α * ai_r)
            end
        end
    end
end

# inverse: u[:, b] = the first p³ of irfft(U_b), one workgroup per box
@kernel function inv_kernel!(u, @Const(U), @Const(B2r), @Const(B2i), @Const(B1r), @Const(B1i), nf::Int,
                             ::Val{P}, ::Val{N0}, ::Val{N1}, ::Val{N2}) where {P,N0,N1,N2}
    b = @index(Group, Linear) - 1
    t = Int(@index(Local, Linear)) - 1
    gs = @groupsize()[1]
    H = P + 1
    P2 = 2P
    ur = @localmem Float32 (N0,)      # (p+1)·2p·2p
    ui = @localmem Float32 (N0,)
    c1r = @localmem Float32 (N1,)     # (p+1)·2p·p
    c1i = @localmem Float32 (N1,)
    c2r = @localmem Float32 (N2,)     # (p+1)·p·p
    c2i = @localmem Float32 (N2,)
    Pp = b >> 3
    c = b & 7
    i = t
    while i < nf
        v = U[c+8*i+8*nf*Pp+1]
        ur[i+1] = real(v)
        ui[i+1] = imag(v)
        i += gs
    end
    @synchronize
    i = t
    while i < N1                      # c1[k1, k2, i3] = Σ_k3 B2[i3, k3] U[k1, k2, k3]
        k12 = i % (H * P2)
        i3 = i ÷ (H * P2)
        ar = 0.0f0
        ai = 0.0f0
        for k3 in 0:P2-1
            q = k12 + H * P2 * k3 + 1
            xr = ur[q]
            xi = ui[q]
            cr = B2r[i3+1, k3+1]
            ci = B2i[i3+1, k3+1]
            ar = muladd(cr, xr, muladd(-ci, xi, ar))
            ai = muladd(cr, xi, muladd(ci, xr, ai))
        end
        c1r[i+1] = ar
        c1i[i+1] = ai
        i += gs
    end
    @synchronize
    i = t
    while i < N2                      # c2[k1, i2, i3] = Σ_k2 B2[i2, k2] c1[k1, k2, i3]
        k1 = i % H
        r = i ÷ H
        i2 = r % P
        i3 = r ÷ P
        ar = 0.0f0
        ai = 0.0f0
        for k2 in 0:P2-1
            q = k1 + H * (k2 + P2 * i3) + 1
            xr = c1r[q]
            xi = c1i[q]
            cr = B2r[i2+1, k2+1]
            ci = B2i[i2+1, k2+1]
            ar = muladd(cr, xr, muladd(-ci, xi, ar))
            ai = muladd(cr, xi, muladd(ci, xr, ai))
        end
        c2r[i+1] = ar
        c2i[i+1] = ai
        i += gs
    end
    @synchronize
    i = t
    while i < P * P * P               # u[i1, i2, i3] = Σ_k1 Re(B1[i1, k1] c2[k1, i2, i3])
        i1 = i % P
        r = i ÷ P
        a = 0.0f0
        for k1 in 0:P
            q = k1 + H * r + 1
            a = muladd(B1r[i1+1, k1+1], c2r[q], muladd(-B1i[i1+1, k1+1], c2i[q], a))
        end
        u[i+1, b+1] = a
        i += gs
    end
end

# ---------------------------------------------------------------- driver
function elapsed(f; n=10)
    f()
    CUDA.synchronize()
    minimum(1:n) do _
        CUDA.@elapsed f()
    end
end

function run_fft(p, L; check=true, R=0, gp=128, F=false, G=false)
    be = CUDABackend()
    nf = (p + 1) * 4p^2
    (A1r, A1i), (A2r, A2i), (B2r, B2i), (B1r, B1i) = map(m -> map(CuArray, m), dft_matrices(p))
    Kr, Ki = map(CuArray, block_tables(p))
    Kc = CuArray(complex.(Array(Kr), Array(Ki)))
    levels = 2:L
    rng = MersenneTwister(1)
    σh = Dict(l => rand(rng, Float32, p^3, 8^l) .- 0.5f0 for l in levels)
    σ = Dict(l => CuArray(σh[l]) for l in levels)
    S = Dict(l => CUDA.zeros(ComplexF32, 8 * nf * (8^(l - 1) + 1)) for l in levels)
    U = Dict(l => CuArray{ComplexF32}(undef, 8 * nf * 8^(l - 1)) for l in levels)
    u = Dict(l => CuArray{Float32}(undef, p^3, 8^l) for l in levels)
    nbr = Dict(l => CuArray(colleagues(l - 1)) for l in levels)
    N0, N1, N2 = p^3, (p + 1) * p^2, (p + 1) * 2p * p
    gsf = 128
    fwd = fwd_kernel!(be, gsf)
    prd = R == 0 ? prod_kernel!(be, 128) : G ? getfield(Main, Symbol(:prodG, R, :!))(be, gp) : F ? getfield(Main, Symbol(:prodF, R, :!))(be, gp) : (R == 1 ? prodR1! : R == 2 ? prodR2! : prodR4!)(be, gp)
    inv = inv_kernel!(be, gsf)
    fwd_all() = for l in levels
        fwd(S[l], σ[l], A1r, A1i, A2r, A2i, nf, Val(p), Val(N0), Val(N1), Val(N2); ndrange=gsf * 8^l)
    end
    prd_all() = for l in levels
        nT = 8^(l - 1)
        if R == 0
            nTB = cld(nT, 128)
            prd(U[l], S[l], Kr, Ki, nbr[l], Float32(2.0^l), nT, nf, nTB; ndrange=128 * nTB * nf)
        else
            nTB = cld(nT, (F || G ? gp ÷ 8 : gp) * R)
            prd(U[l], S[l], Kc, nbr[l], Float32(2.0^l), nT, nf, nTB; ndrange=gp * nTB * nf)
        end
    end
    inv_all() = for l in levels
        inv(u[l], U[l], B2r, B2i, B1r, B1i, nf, Val(p), Val((p + 1) * 4p^2), Val(N2), Val(N1); ndrange=gsf * 8^l)
    end
    tf = elapsed(fwd_all)
    tp = elapsed(prd_all)
    ti = elapsed(inv_all)
    nbox = sum(8^l for l in levels)
    # flops of the products as run (the zero blocks included) and their useful share
    pairs = sum(count(>(0), Array(nbr[l])) for l in levels)          # parent pairs
    fl = 512.0 * nf * pairs
    err = NaN
    if check                                       # a few targets of the finest level against direct sums in Float64
        fwd_all(); prd_all(); inv_all()
        uL = Array(u[L])
        σL = σh[L]
        w = 2.0^-L
        h = w / (p - 1)
        lat = [SVector(i1, i2, i3) for i3 in 0:p-1 for i2 in 0:p-1 for i1 in 0:p-1]
        num = 0.0
        den = 0.0
        n = 1 << L
        for (X, Y, Z) in ((n ÷ 2, n ÷ 2, n ÷ 2), (1, 2, 3), (0, 0, 0), (n - 1, n ÷ 2, 1))
            bt = morton(X, Y, Z, L)
            ct = bt & 7
            Tp = bt >> 3
            ref = zeros(p^3)
            ctr = SVector(X, Y, Z) .* w .+ w / 2
            for (o, q) in enumerate(colleagues(L - 1)[:, Tp+1])
                q == 0 && continue
                for cs in 0:7
                    d = child_offset(o, ct, cs)
                    maximum(abs, d) <= 1 && continue
                    bs = 8 * (q - 1) + cs
                    cs_ = SVector(demorton(bs, L)) .* w .+ w / 2
                    for (i, li) in enumerate(lat), (j, lj) in enumerate(lat)
                        ref[i] += kern((ctr .+ h .* li) .- (cs_ .+ h .* lj)) * σL[j, bs+1]
                    end
                end
            end
            num = max(num, maximum(abs, uL[:, bt+1] .- ref))
            den = max(den, maximum(abs, ref))
        end
        err = num / den
    end
    return (; tf, tp, ti, nbox, fl, err)
end

function run_cufft(p, L)
    nbox = sum(8^l for l in 2:L)
    n = 2p
    x = CUDA.rand(Float32, n, n, n, nbox)
    Pf = plan_rfft(x, 1:3)
    X = Pf * x
    Pi = plan_irfft(X, n, 1:3)
    y = similar(x)
    return elapsed(() -> mul!(X, Pf, x)) + elapsed(() -> mul!(y, Pi, X))
end

# the package's translations on the same full tree: the cube (parent pairs) and the black box (compressed)
function run_package(m, L; compress=true)
    N = 8^L * 30
    rng = MersenneTwister(2)
    pts = [SVector{3,Float32}(rand(rng, 3)) for _ in 1:N]
    plan = DevicePlan(m, CuArray(pts); ppl=max(64, 8 * 30 ÷ 2), bbox=(zero(SVector{3,Float32}), 1.0f0), compress=compress)
    be = get_backend(plan.multipoles)
    nl = length(plan.lists)
    f() = plan.merged ? FlexibleFMM._device_m2l!(plan, 3, be, false) : foreach(l -> FlexibleFMM._device_m2l!(plan, l, be, false), 3:nl)
    return elapsed(f), nl - 1
end

if abspath(PROGRAM_FILE) == @__FILE__
const LEVELS = parse.(Int, split(get(ENV, "LEVELS", "4,5"), ","))
const PS = parse.(Int, split(get(ENV, "PS", "4,6,8"), ","))
const VARIANTS = [(1, 128, false), (4, 128, true), (2, 256, true)]
println(CUDA.name(CUDA.device()), ", Float32, 3D Laplace, full octrees, translations at levels 2 to L")
for L in LEVELS, p in PS
    rs = [(v, run_fft(p, L; check=true, R=v[1], gp=v[2], G=v[3])) for v in VARIANTS]
    for (v, r) in rs
        @printf("L %d p %d | products %s%d, %3d work-items: %7.3f ms, %5.1f TFLOP/s, error %.1e\n", L, p, v[3] ? "G" : "R", v[1], v[2], 1e3r.tp, r.fl / r.tp / 1e12, r.err)
    end
    r = rs[argmin([x[2].tp for x in rs])][2]
    tc = run_cufft(p, L)
    n = p^3 - (p - 2)^3
    tcube, lv = run_package(CubeKernelIndependent{3}(Laplace3D(Float32); p=p), L)
    tcubed, _ = run_package(CubeKernelIndependent{3}(Laplace3D(Float32); p=p), L; compress=false)
    tbb, lv2 = run_package(BlackBox{3}(Laplace3D(Float32); p=p), L)
    tot = r.tf + r.tp + r.ti
    @printf("L %d p %d | boxes %6d | FFT: forward %6.3f + best products %6.3f + inverse %6.3f = %6.3f ms | cuFFT transforms %6.3f ms | cube: compressed %6.3f, parent pairs %6.3f ms (n %d, depth %d) | black box %6.3f ms (depth %d)\n",
            L, p, r.nbox, 1e3r.tf, 1e3r.tp, 1e3r.ti, 1e3tot, 1e3tc, 1e3tcube, 1e3tcubed, n, lv, 1e3tbb, lv2)
end
end
