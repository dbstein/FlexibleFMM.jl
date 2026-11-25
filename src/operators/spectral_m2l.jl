# Spectral (FFT) translation operators for square/cube surfaces.
#
# When the upward-equivalent points of the source box and the downward-check points
# of the target box lie on lattices with the same spacing h (p points per edge), the
# kernel values between them depend only on the lattice index difference J - I (and
# the box offset), so the check potentials are a discrete convolution of the density
# embedded in the p^D lattice with a kernel table on (2p-1)^D differences. Zero
# padding to (2p)^D makes it a circular convolution computed by FFTs:
#   û = κ̂_o ⊙ σ̂,   σ embedded at its lattice indices, κ_o(m) = K(o·w, h·m).
# One forward FFT per source box and one inverse FFT per target box serve all
# offsets; per pair only a Hadamard product remains, (2p)^D flops instead of N²
# (13× fewer at p = 6 in 3D, 20× at p = 8). Vector kernels use one table per
# component pair. The Stokes augmentations (pressure row, point-source column) are
# small dense corrections applied per pair.
#
# Expansions whose eltype is a dual number or complex are split into their real or
# complex parts (the transforms are linear), so the path is differentiable and
# would run on a GPU's real/complex FFTs.

"""
    SpectralM2L{R,D}

Translation operator of one far offset: the FFTs of the kernel tables (`nc²` of
them, index `(a-1)·nc + b`) as real and imaginary parts, over the full `(2p)^D`
spectrum (`tr`, `ti`, used for complex expansions) and over the half spectrum of a
real-input transform (`trh`, `tih`, `(p+1)·(2p)^(D-1)` entries, used for real
expansions of a real kernel), the lattice data (`p`, the linear index of each
surface point in the padded lattice), and the dense pressure row and point-source
column of the Stokes augmentations (empty otherwise).
"""
struct SpectralM2L{R,D}
    tr::Vector{Vector{R}}
    ti::Vector{Vector{R}}
    trh::Vector{Vector{R}}
    tih::Vector{Vector{R}}
    nc::Int
    p::Int
    embed::Vector{Int}
    pin_row::Vector{R}       # length multipole_length, or empty
    src_col::Vector{R}       # length nc·N, or empty
end
function SpectralM2L{R,D}(tables::Vector{Vector{Complex{R}}}, nc::Int, p::Int, embed::Vector{Int},
                          pin_row::Vector{R}, src_col::Vector{R}) where {R,D}
    n = 2p
    dims = ntuple(_ -> n, Val(D))
    half(t) = vec(reshape(t, dims)[1:n ÷ 2 + 1, ntuple(_ -> Colon(), Val(D - 1))...])
    return SpectralM2L{R,D}([real.(t) for t in tables], [imag.(t) for t in tables],
                            [real.(half(t)) for t in tables], [imag.(half(t)) for t in tables],
                            nc, p, embed, pin_row, src_col)
end

# Frequency blocks of the level-wise path: a block's data for a box is 2B·ncp reals,
# and a thread's working set over its pairs is that times the boxes it touches, so
# the block shrinks with the number of columns per box (nc components × np parts)
# to keep the working set in cache: the largest power of two up to 16 (64/ncp when
# that is less, at least 8) that divides the spectrum's length, so that the blocked
# layout is exactly the size of the spectra. 16 rather than 64: with the targets'
# sums held in registers (`_hadamard_target!`) the larger blocks only enlarge the
# working set and leave fewer blocks to share among the threads (on an M3 Max, 3D
# Laplace at p = 8, 60 Gaussians: the products 1.6 times faster at 16 than at 64).
function _block_size(nfreq::Int, ncp::Int)
    B = 16
    while B > 8 && B * ncp > 64
        B >>= 1
    end
    while nfreq % B != 0
        B >>= 1
    end
    return B
end
Base.size(op::SpectralM2L) = (op.nc * length(op.embed) + (isempty(op.pin_row) ? 0 : 1),
                              op.nc * length(op.embed) + (isempty(op.src_col) ? 0 : 1))

# ---- parts: an expansion scalar as a tuple of complex numbers the FFT can take ----
_nparts(::Type{R}) where {R<:Real} = 1
_real_parts(::Type{<:Real}) = true
_real_parts(::Type{<:ForwardDiff.Dual}) = true
_real_parts(::Type{<:Complex}) = false
_nparts(::Type{Complex{R}}) where {R<:Real} = 1
_nparts(::Type{ForwardDiff.Dual{T,V,N}}) where {T,V<:Real,N} = N + 1
_nparts(::Type{Complex{ForwardDiff.Dual{T,V,N}}}) where {T,V<:Real,N} = N + 1
_basereal(::Type{R}) where {R<:Real} = R
_basereal(::Type{Complex{R}}) where {R} = _basereal(R)
_basereal(::Type{ForwardDiff.Dual{T,V,N}}) where {T,V,N} = _basereal(V)
@inline _rpart(x::Real, k::Int) = k == 1 ? x : zero(x)
@inline _rpart(x::ForwardDiff.Dual, k::Int) = k == 1 ? ForwardDiff.value(x) : ForwardDiff.partials(x, k - 1)
@inline _cpart(x::Real, k::Int) = Complex(_rpart(x, k), zero(_rpart(x, k)))
@inline _cpart(x::ForwardDiff.Dual, k::Int) = Complex(_rpart(x, k), zero(_rpart(x, k)))
@inline _cpart(x::Complex, k::Int) = Complex(_rpart(real(x), k), _rpart(imag(x), k))
@inline _cassemble(::Type{R}, parts::Tuple) where {R<:Real} = R(real(parts[1]))
@inline _cassemble(::Type{Complex{R}}, parts::Tuple) where {R<:Real} = Complex{R}(parts[1])
@inline function _cassemble(::Type{ForwardDiff.Dual{T,V,N}}, parts::Tuple) where {T,V<:Real,N}
    return ForwardDiff.Dual{T,V,N}(V(real(parts[1])), ForwardDiff.Partials{N,V}(ntuple(i -> V(real(parts[i+1])), Val(N))))
end
@inline function _cassemble(::Type{Complex{ForwardDiff.Dual{T,V,N}}}, parts::Tuple) where {T,V<:Real,N}
    re = ForwardDiff.Dual{T,V,N}(V(real(parts[1])), ForwardDiff.Partials{N,V}(ntuple(i -> V(real(parts[i+1])), Val(N))))
    im = ForwardDiff.Dual{T,V,N}(V(imag(parts[1])), ForwardDiff.Partials{N,V}(ntuple(i -> V(imag(parts[i+1])), Val(N))))
    return Complex(re, im)
end

"""
    cube_boundary_points(::Val{D}, p, a) -> (points, embed)

The boundary points of the `p^D` lattice spanning `[-a, a]^D` (coordinate 1 fastest)
and the linear index of each in the zero-padded `(2p)^D` lattice.
"""
function cube_boundary_points(::Val{D}, p::Int, a::R) where {D,R}
    p >= 2 || throw(ArgumentError("p must be at least 2"))
    coords = [-a + 2a * R(i - 1) / (p - 1) for i in 1:p]
    pts = SVector{D,R}[]
    embed = Int[]
    lin = LinearIndices(ntuple(_ -> 2p, Val(D)))
    for I in CartesianIndices(ntuple(_ -> p, Val(D)))
        any(i -> i == 1 || i == p, Tuple(I)) || continue
        push!(pts, SVector{D,R}(ntuple(d -> coords[I[d]], Val(D))))
        push!(embed, lin[I])
    end
    return pts, embed
end

# FFT of the circulant kernel table for offset `off` (units of w), lattice spacing h:
# entry m ∈ [-(p-1), p-1]^D at wrapped index mod(m, 2p) + 1. Single-threaded transforms
# (see SpectralWorkspace: FFTW's global thread default is not ours to rely on).
function _kernel_tables(K, ::Val{D}, p::Int, h::R, off::SVector{D,R}, w::R) where {D,R}
    nc = ncomp(K, Val(D))
    n = 2p
    dims = ntuple(_ -> n, Val(D))
    T = eltype(kernel_eltype(K, SVector{D,R}, SVector{D,R}))
    tabs = [zeros(Complex{R}, dims) for _ in 1:nc * nc]
    src = off * w
    for m in CartesianIndices(ntuple(_ -> -(p - 1):(p - 1), Val(D)))
        t = SVector{D,R}(ntuple(d -> h * m[d], Val(D)))
        k = K(src, t)
        idx = CartesianIndex(ntuple(d -> mod(m[d], n) + 1, Val(D)))
        for b in 1:nc, a in 1:nc
            tabs[(a - 1) * nc + b][idx] = nc == 1 ? k : k[a, b]
        end
    end
    return [vec(FFTW.plan_fft(t; num_threads=1) * t) for t in tabs]
end

"""
    apply!(out, op::SpectralM2L, x, α=1)

Single-vector application (tests and references): embed, transform, multiply,
transform back, extract, and add the dense corrections. Allocates; the batched
level-wise path is `m2l_level!`.
"""
function apply!(out::AbstractVector{S}, op::SpectralM2L{R,D}, x::AbstractVector, α=true) where {R,D,S}
    nc = op.nc
    N = length(op.embed)
    n = 2 * op.p
    dims = ntuple(_ -> n, Val(D))
    nfreq = n^D
    np = _nparts(S)      # parts of the output scalar; a real input has zero partials beyond its value
    σ̂ = [zeros(Complex{R}, dims) for _ in 1:nc]
    û = [zeros(Complex{R}, dims) for _ in 1:nc]
    parts = [Vector{Complex{R}}(undef, nfreq) for _ in 1:np, _ in 1:nc]
    for k in 1:np
        for b in 1:nc
            fill!(σ̂[b], 0)
            for i in 1:N
                σ̂[b][op.embed[i]] = _cpart(x[(b - 1) * N + i], k)
            end
            FFTW.plan_fft!(σ̂[b]; num_threads=1) * σ̂[b]
        end
        for a in 1:nc
            fill!(û[a], 0)
            for b in 1:nc
                i = (a - 1) * nc + b
                û[a] .+= reshape(complex.(op.tr[i], op.ti[i]), dims) .* σ̂[b]
            end
            FFTW.plan_ifft!(û[a]; num_threads=1) * û[a]
            copyto!(parts[k, a], vec(û[a]))
        end
    end
    for a in 1:nc, i in 1:N
        out[(a - 1) * N + i] += α * _cassemble(S, ntuple(k -> parts[k, a][op.embed[i]], np))
    end
    if !isempty(op.pin_row)
        out[nc * N + 1] += α * sum(op.pin_row[j] * x[j] for j in eachindex(op.pin_row))
    end
    if !isempty(op.src_col)
        q = x[end]
        for j in 1:nc * N
            out[j] += α * op.src_col[j] * q
        end
    end
    return out
end

# Workspace of the level-wise path: spectra of all boxes of a level, one complex
# (2p)^D lattice per (component, part), and the in-place FFT plans.
# The Hadamard stage runs in a frequency-blocked layout, `(2B, nc·np·nboxes, nblocks)`
# reals with the real parts of a block's B frequencies followed by the imaginary
# parts: a block's data for every box is contiguous and small enough to stay in
# cache while all pairs of the level are processed, a target's sums over its pairs
# stay in registers, W entries at a time (`_hadamard_target!`), and blocks are
# independent, so threads own disjoint blocks with no synchronisation. `Sb` is `Û`'s
# memory and `Ub` is `Σ̂`'s: each transpose writes into the buffer whose contents are
# no longer needed.
#
# Real expansions of a real kernel (`RP`) use real-input transforms: the spectra
# hold the `(p+1)·(2p)^(D-1)` non-redundant frequencies, 0.56× the full spectrum in
# 3D, and the lattice values before the forward and after the backward transform
# live in `X` (aliasing `Û`) and `Y` (aliasing `Σ̂`), which are dead at those times.
struct SpectralWorkspace{R,D,RP,P1,P2}
    Σ̂::Array{Complex{R},3}        # nfreq × (nc·np) × nboxes
    Û::Array{Complex{R},3}
    Sb::Array{R,3}                # blocked spectra of the sources (aliases Û)
    Ub::Array{R,3}                # blocked accumulated spectra of the targets (aliases Σ̂)
    X::Array{R,3}                 # real path: lattice values in (aliases Û) ...
    Y::Array{R,3}                 # ... and out (aliases Σ̂)
    B::Int
    fwd::P1
    bwd::P2
end
function SpectralWorkspace(::Type{R}, ::Val{D}, p::Int, ncp::Int, nboxes::Int, ::Val{RP}) where {R,D,RP}
    n = 2p
    nlat = n^D
    nfreq = RP ? (n ÷ 2 + 1) * n^(D - 1) : nlat
    B = _block_size(nfreq, ncp)
    Σ̂ = zeros(Complex{R}, nfreq, ncp, nboxes)
    Û = zeros(Complex{R}, nfreq, ncp, nboxes)
    bdims = (2B, ncp * nboxes, nfreq ÷ B)
    Sb = unsafe_wrap(Array{R,3}, Ptr{R}(pointer(Û)), bdims)
    Ub = unsafe_wrap(Array{R,3}, Ptr{R}(pointer(Σ̂)), bdims)
    ldims = (ntuple(_ -> n, Val(D))..., ncp, nboxes)
    # the plans transform one box (its ncp lattices), single-threaded and unaligned
    # so that they apply to every box's slab: the transforms of a level run box by
    # box in one thread region (FFTW's own threading spawns tasks for every
    # transform, one region each, which cost 30 ms on a 96-core node). Single-threaded
    # explicitly: a plan without num_threads takes FFTW's global default, which other
    # packages raise (FastTransforms' __init__ sets CPU_THREADS/2 for Float64, and FFTW.jl's
    # set_num_threads(f, n) then copies that to Float32), and threaded single-precision
    # plans run inside these thread regions crashed in FFTW's spawn_apply.
    flags = FFTW.ESTIMATE | FFTW.UNALIGNED
    if RP
        X = unsafe_wrap(Array{R,3}, Ptr{R}(pointer(Û)), (nlat, ncp, nboxes))
        Y = unsafe_wrap(Array{R,3}, Ptr{R}(pointer(Σ̂)), (nlat, ncp, nboxes))
        hdims = (n ÷ 2 + 1, ntuple(_ -> n, Val(D - 1))..., ncp, nboxes)
        fwd = plan_rfft(_slab(reshape(X, ldims), 1), 1:D; flags=flags, num_threads=1)
        bwd = plan_brfft(_slab(reshape(Û, hdims), 1), n, 1:D; flags=flags, num_threads=1)
    else
        X = Y = Array{R,3}(undef, 0, 0, 0)
        fwd = plan_fft!(_slab(reshape(Σ̂, ldims), 1), 1:D; flags=flags, num_threads=1)
        bwd = plan_bfft!(_slab(reshape(Û, ldims), 1), 1:D; flags=flags, num_threads=1)
    end
    return SpectralWorkspace{R,D,RP,typeof(fwd),typeof(bwd)}(Σ̂, Û, Sb, Ub, X, Y, B, fwd, bwd)
end
# box b of a lattice array (…, ncp, nboxes)
@inline _slab(A::AbstractArray, b::Int) = selectdim(A, ndims(A), b)
# f(i) for i in 1:n over the threads: every task owns the contiguous share `@threads` would give it, cut in 8 chunks,
# and claims them from its own counter (one per cache line); a task done with its share takes the chunks the others
# have not yet claimed. With every thread at speed this is the static split; a thread that runs slowly (an efficiency
# core, a share of its core) has its share's tail taken by the others, where `@threads` waits for it.
mutable struct _Claims
    @atomic next::Int
    pad::NTuple{15,Int}
end
function _balanced(f, n::Int)
    nt = min(Threads.nthreads(), n)
    if nt <= 1
        for i in 1:n
            f(i)
        end
        return nothing
    end
    nch = min(n, 8 * nt)
    cl = [_Claims(0, ntuple(_ -> 0, Val(15))) for _ in 1:nt]
    Threads.@threads :dynamic for t in 1:nt
        for s in 0:nt-1
            v = mod1(t + s, nt)                         # own chunks first, then the next tasks'
            c0 = (v - 1) * nch ÷ nt
            m = v * nch ÷ nt - c0
            while true
                k = @atomic cl[v].next += 1
                k > m && break
                c = c0 + k
                for i in (c - 1) * n ÷ nch + 1:c * n ÷ nch
                    f(i)
                end
            end
        end
    end
    return nothing
end
# the transform of every box of a level, threaded over the boxes
_transform_boxes!(f, nl::Int) = _balanced(f, nl)

# One block of one pair for all component pairs at once, on linear indices:
# Ub[a] += Σ_b T_ab ⊙ Sb[b] for a, b in 1:nc, where column a of the target starts at
# ut + (a-1)·stride (real parts of the B entries, then imaginary parts), column b of
# the source at us + (b-1)·stride, and the tables' parts are the separate vectors
# tr[(a-1)nc+b], ti[...] read at tt+q. Generated per nc so that the component loops
# unroll into one vectorised pass: per entry all table and source values are loaded
# first, the 2nc accumulators formed, then the 2nc stores made, so that a symmetric
# kernel (`sym`, T_ab = T_ba) loads each distinct table once (`ivdep`: iteration q
# touches only entry q of every stream). Used for nc ≥ 3 (`_hadamard_level!`).
@generated function _hadamard_block!(Ub::Array{R,3}, ut::Int, Sb::Array{R,3}, us::Int,
                                     tr::Vector{Vector{R}}, ti::Vector{Vector{R}}, tt::Int,
                                     B::Int, stride::Int, ::Val{nc}, ::Val{sym}) where {R,nc,sym}
    idx(a, b) = sym ? (min(a, b) - 1) * nc + max(a, b) : (a - 1) * nc + b
    tabs = unique(idx(a, b) for a in 1:nc for b in 1:nc)
    tr_(i) = Symbol(:tr_, i); ti_(i) = Symbol(:ti_, i); vr(i) = Symbol(:vr_, i); vi(i) = Symbol(:vi_, i)
    sr(b) = Symbol(:sr_, b); si(b) = Symbol(:si_, b); ar(a) = Symbol(:ar_, a); ai(a) = Symbol(:ai_, a)
    hoist = [:($(tr_(i)) = tr[$i]; $(ti_(i)) = ti[$i]) for i in tabs]
    loads = [:($(vr(i)) = $(tr_(i))[tt + q]; $(vi(i)) = $(ti_(i))[tt + q]) for i in tabs]
    sloads = [:($(sr(b)) = Sb[us + ($b - 1) * stride + q]; $(si(b)) = Sb[us + ($b - 1) * stride + B + q]) for b in 1:nc]
    accs = Expr[]
    for a in 1:nc
        push!(accs, :($(ar(a)) = +($([:($(vr(idx(a, b))) * $(sr(b)) - $(vi(idx(a, b))) * $(si(b))) for b in 1:nc]...))))
        push!(accs, :($(ai(a)) = +($([:($(vr(idx(a, b))) * $(si(b)) + $(vi(idx(a, b))) * $(sr(b))) for b in 1:nc]...))))
    end
    stores = [:(Ub[ut + ($a - 1) * stride + q] += $(ar(a)); Ub[ut + ($a - 1) * stride + B + q] += $(ai(a))) for a in 1:nc]
    quote
        $(hoist...)
        @inbounds @simd ivdep for q in 1:B
            $(loads...)
            $(sloads...)
            $(accs...)
            $(stores...)
        end
        return nothing
    end
end

# One target's sums over all its pairs (`kr` of `tsrc`, `tfar`), on W entries of a block
# and for all component pairs at once, on linear indices: Ub[a] = Σ_pairs Σ_b T_ab ⊙ Sb[b]
# for a, b in 1:nc, where column a of the target starts at ut + (a-1)·stride (real parts
# of the block's B entries, then imaginary parts; ut already advanced to the W entries),
# column b of source s at sbase + (s - soff)·sstep + (b-1)·stride, and the tables' parts
# are the separate vectors (trh, tih when `RP`, else tr, ti)[(a-1)nc+b] read at tt + i.
# The 2·nc·W sums stay in registers across the pairs, so a pair costs the loads of its
# tables and its source and no traffic of the target's (the per-pair read-add-store of
# the target was what bounded the products: 4 to 6 GFlop/s a thread on an M3 Max, 2.2
# times faster this way at p = 6 and 1.6 at p = 8). Generated per nc, W: a symmetric
# kernel (`sym`, T_ab = T_ba) loads each distinct table once.
@generated function _hadamard_target!(Ub::Array{R,3}, ut::Int, Sb::Array{R,3}, sbase::Int, soff::Int, sstep::Int,
                                      M2L::Vector{<:SpectralM2L{R}}, tsrc::Vector{Int}, tfar::Vector{Int},
                                      kr::UnitRange{Int}, tt::Int, B::Int, stride::Int,
                                      ::Val{nc}, ::Val{sym}, ::Val{W}, ::Val{RP}) where {R,nc,sym,W,RP}
    idx(a, b) = sym ? (min(a, b) - 1) * nc + max(a, b) : (a - 1) * nc + b
    tabs = unique(idx(a, b) for a in 1:nc for b in 1:nc)
    tr_(t) = Symbol(:tr_, t); ti_(t) = Symbol(:ti_, t)
    vr(t, i) = Symbol(:vr_, t, :_, i); vi(t, i) = Symbol(:vi_, t, :_, i)
    sr(b, i) = Symbol(:sr_, b, :_, i); si(b, i) = Symbol(:si_, b, :_, i)
    ar(a, i) = Symbol(:ar_, a, :_, i); ai(a, i) = Symbol(:ai_, a, :_, i)
    init = [:($(ar(a, i)) = zero(R); $(ai(a, i)) = zero(R)) for a in 1:nc for i in 1:W]
    rf, jf = RP ? (:trh, :tih) : (:tr, :ti)
    hoist = [:($(tr_(t)) = op.$rf[$t]; $(ti_(t)) = op.$jf[$t]) for t in tabs]
    body = Expr[]
    for i in 1:W
        for t in tabs
            push!(body, :($(vr(t, i)) = $(tr_(t))[tt + $i]; $(vi(t, i)) = $(ti_(t))[tt + $i]))
        end
        for b in 1:nc
            push!(body, :($(sr(b, i)) = Sb[s + ($b - 1) * stride + $i]; $(si(b, i)) = Sb[s + ($b - 1) * stride + B + $i]))
        end
        for a in 1:nc, b in 1:nc
            t = idx(a, b)
            push!(body, :($(ar(a, i)) = muladd($(vr(t, i)), $(sr(b, i)), muladd(-$(vi(t, i)), $(si(b, i)), $(ar(a, i))))))
            push!(body, :($(ai(a, i)) = muladd($(vr(t, i)), $(si(b, i)), muladd($(vi(t, i)), $(sr(b, i)), $(ai(a, i))))))
        end
    end
    stores = [:(Ub[ut + ($a - 1) * stride + $i] = $(ar(a, i)); Ub[ut + ($a - 1) * stride + B + $i] = $(ai(a, i)))
              for a in 1:nc for i in 1:W]
    quote
        $(init...)
        @inbounds for kp in kr
            s = sbase + (tsrc[kp] - soff) * sstep
            op = M2L[tfar[kp]]
            $(hoist...)
            $(body...)
        end
        @inbounds begin
            $(stores...)
        end
        return nothing
    end
end
# W, the entries of a pass: 2·nc·W sums, kept within the 32 vector registers of the
# 128-bit SIMD units (two reals each) with room for the loads. Three components or
# more keep the per-pair `_hadamard_block!`: no width pays there (3D Stokeslet,
# p = 6: at 4 the passes over the pairs cost more than the target's traffic they
# save, 2.1 times slower; at 16 the sums spill, 6% slower).
_hadamard_width(nc::Int) = nc == 1 ? 16 : 8

# the Hadamard products of a level in the blocked layout: threads over blocks; per
# block every target in Morton order (its block stays in cache across its passes and
# neighbouring targets share sources), B ÷ W passes over its pairs per part; with
# three components or more, pair by pair into the target's block (`_hadamard_block!`)
_rp(::Val{RP}) where {RP} = RP
function _hadamard_level!(Ub::Array{R,3}, Sb::Array{R,3}, il::InteractionList, M2L::Vector{<:SpectralM2L{R}},
                          off::Int, B::Int, np::Int, NC::Val{nc}, SYM::Val, WV::Val{W}, RPV::Val) where {R,nc,W}
    ncols = size(Ub, 2)
    ncp = nc * np
    _balanced(size(Ub, 3)) do blk
        @inbounds begin
            cbase = (blk - 1) * ncols * 2B          # linear offset of this block's columns
            # columns no pair writes (targets without far pairs, ghosts) stay zero
            for i in cbase + 1:cbase + ncols * 2B
                Ub[i] = zero(R)
            end
            tbase = (blk - 1) * B
            for q in eachindex(il.torder)
                t = (il.torder[q] - off - 1) * ncp
                kr = il.tptr[q]:il.tptr[q+1]-1
                if nc <= 2
                    for k in 1:np, q0 in 0:W:B-1
                        _hadamard_target!(Ub, cbase + (t + k - 1) * 2B + q0, Sb, cbase + (k - 1) * 2B + q0, off + 1, ncp * 2B,
                                          M2L, il.tsrc, il.tfar, kr, tbase + q0, B, np * 2B, NC, SYM, WV, RPV)
                    end
                else
                    for kp in kr
                        s = (il.tsrc[kp] - off - 1) * ncp
                        op = M2L[il.tfar[kp]]
                        for k in 1:np
                            _hadamard_block!(Ub, cbase + (t + k - 1) * 2B, Sb, cbase + (s + k - 1) * 2B,
                                             _rp(RPV) ? op.trh : op.tr, _rp(RPV) ? op.tih : op.ti, tbase, B, np * 2B, NC, SYM)
                        end
                    end
                end
            end
        end
    end
    return Ub
end

# spectra (nfreq × ncols) -> blocked real layout, and back
function _to_blocked!(Sb::Array{R,3}, Z::AbstractMatrix{Complex{R}}, B::Int) where {R}
    nb = size(Sb, 3)
    ncols = size(Z, 2)
    _balanced(nb) do blk
        q0 = (blk - 1) * B
        @inbounds for c in 1:ncols, q in 1:B
            z = Z[q0 + q, c]
            Sb[q, c, blk] = real(z)
            Sb[B + q, c, blk] = imag(z)
        end
    end
    return Sb
end
# back for the columns of the level's targets only (box torder[g] - off, ncp columns each)
function _from_blocked!(Z::AbstractMatrix{Complex{R}}, Ub::Array{R,3}, B::Int, torder::Vector{Int}, off::Int, ncp::Int) where {R}
    nb = size(Ub, 3)
    _balanced(nb) do blk
        q0 = (blk - 1) * B
        @inbounds for g in eachindex(torder), k in 1:ncp
            c = (torder[g] - off - 1) * ncp + k
            for q in 1:B
                Z[q0 + q, c] = Complex(Ub[q, c, blk], Ub[B + q, c, blk])
            end
        end
    end
    return Z
end

"""
    spectral_m2l_level!(pL, ops, Mp, il, off, ws, α, N, nc, sym=false)

The level-wise spectral translation: embed and transform every box's multipole,
accumulate the Hadamard products over the pairs of each far offset into the
targets' spectra, transform back, extract, and add the dense Stokes corrections.
Real expansions of a real kernel go through real-input transforms on the half
spectrum (a workspace built with `Val(true)`); `sym` says the kernel's component
tables are symmetric.
"""
function spectral_m2l_level!(pL::AbstractMatrix, ops::LevelOperators, Mp::AbstractMatrix{S}, il::InteractionList,
                             off::Int, ws::SpectralWorkspace{R,D}, α, N::Int, nc::Int, sym::Bool=false) where {S,R,D}
    return _spectral_m2l_level!(pL, ops, Mp, il, off, ws, α, N, Val(nc), Val(sym))
end
function _spectral_m2l_level!(pL::AbstractMatrix, ops::LevelOperators, Mp::AbstractMatrix{S}, il::InteractionList,
                              off::Int, ws::SpectralWorkspace{R,D,RP}, α, N::Int, NC::Val{nc}, SYM::Val) where {S,R,D,RP,nc}
    np = _nparts(S)
    embed = ops.extra.embed
    nl = size(pL, 2)
    nfreq = size(ws.Σ̂, 1)
    Σ̂, Û = ws.Σ̂, ws.Û
    ncp = nc * np
    n = 2 * ops.extra.p
    ldims = (ntuple(_ -> n, Val(D))..., ncp, nl)
    hdims = (n ÷ 2 + 1, ntuple(_ -> n, Val(D - 1))..., ncp, nl)
    # 1. embed the multipoles, one lattice per (component, part), and transform
    if RP
        X = ws.X
        fill!(X, zero(R))
        _balanced(nl) do j
            @inbounds for b in 1:nc, k in 1:np
                col = (b - 1) * np + k
                for i in 1:N
                    X[embed[i], col, j] = _rpart(Mp[(b - 1) * N + i, off + j], k)
                end
            end
        end
        Xr, Σ̂h = reshape(X, ldims), reshape(Σ̂, hdims)
        _transform_boxes!(nl) do b
            mul!(_slab(Σ̂h, b), ws.fwd, _slab(Xr, b))
        end
    else
        fill!(Σ̂, zero(Complex{R}))
        _balanced(nl) do j
            @inbounds for b in 1:nc, k in 1:np
                col = (b - 1) * np + k
                for i in 1:N
                    Σ̂[embed[i], col, j] = _cpart(Mp[(b - 1) * N + i, off + j], k)
                end
            end
        end
        Σ̂r = reshape(Σ̂, ldims)
        _transform_boxes!(nl) do b
            ws.fwd * _slab(Σ̂r, b)
        end
    end
    # 2. Hadamard products in the blocked layout: every pair of the level per block,
    #    threads over blocks (Sb aliases Û, Ub aliases Σ̂; see SpectralWorkspace)
    B = ws.B
    Sb, Ub = ws.Sb, ws.Ub
    _to_blocked!(Sb, reshape(Σ̂, nfreq, ncp * nl), B)
    _hadamard_level!(Ub, Sb, il, ops.M2L, off, B, np, NC, SYM, Val(min(_hadamard_width(nc), B)), Val(RP))
    _from_blocked!(reshape(Û, nfreq, ncp * nl), Ub, B, il.torder, off, ncp)
    # dense corrections per pair: the pinned pressure and the point-source column,
    # over the level's by-target view in one thread region (the tasks own targets;
    # a region per offset, 316 per level, cost 48 s on a 96-core node)
    if any(op -> !(isempty(op.pin_row) && isempty(op.src_col)), ops.M2L)
        _balanced(length(il.torder)) do g
            @inbounds begin
                t = il.torder[g] - off
                for q in il.tptr[g]:il.tptr[g+1]-1
                    op = ops.M2L[il.tfar[q]]
                    src = il.tsrc[q]
                    if !isempty(op.pin_row)
                        acc = zero(S)
                        for j in eachindex(op.pin_row)
                            acc += op.pin_row[j] * Mp[j, src]
                        end
                        pL[nc * N + 1, t] += α * acc
                    end
                    if !isempty(op.src_col)
                        v = Mp[end, src]
                        for j in 1:nc * N
                            pL[j, t] += α * op.src_col[j] * v
                        end
                    end
                end
            end
        end
    end
    # 3. transform back and extract (unnormalised backward transforms: divide by the lattice size),
    #    for the level's targets only: any other box's spectrum is zero (ghosts are never targets)
    β = α / n^D
    tord = il.torder
    if RP
        Y = ws.Y
        Yr, Ûh = reshape(Y, ldims), reshape(Û, hdims)
        _transform_boxes!(length(tord)) do g
            b = tord[g] - off
            mul!(_slab(Yr, b), ws.bwd, _slab(Ûh, b))
        end
        _balanced(length(tord)) do g
            j = tord[g] - off
            @inbounds for a in 1:nc, i in 1:N
                pL[(a - 1) * N + i, j] += β * _cassemble(S, ntuple(k -> Y[embed[i], (a - 1) * np + k, j], np))
            end
        end
    else
        Ûr = reshape(Û, ldims)
        _transform_boxes!(length(tord)) do g
            ws.bwd * _slab(Ûr, tord[g] - off)
        end
        _balanced(length(tord)) do g
            j = tord[g] - off
            @inbounds for a in 1:nc, i in 1:N
                pL[(a - 1) * N + i, j] += β * _cassemble(S, ntuple(k -> Û[embed[i], (a - 1) * np + k, j], np))
            end
        end
    end
    return pL
end
