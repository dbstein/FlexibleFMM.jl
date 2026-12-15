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

# Workspace of the level-wise path. The Hadamard stage runs in a frequency-blocked
# layout, `(2B, nc·np·nboxes, nblocks)` reals with the real parts of a block's B
# frequencies followed by the imaginary parts: a block's data for every box is
# contiguous and small enough to stay in cache while the pairs are processed, a
# target's sums over its pairs stay in registers, W entries at a time
# (`_hadamard_target!`), and blocks are independent. `Sb` holds the sources' spectra,
# `Ub` the targets' sums. A box goes from its multipole to its blocked spectrum, and a
# target from its blocked sums to its partial local, in one pass each, through the
# lattice and spectrum of the task that takes it (`lat`, `spec`: one per thread), so
# that a level is three thread regions and the lattices never leave the cache. (The
# level-wide lattices, transforms and transposes this replaces were seven regions and
# four passes over the level's spectra: on a 96-core Genoa node, 60 Gaussians at
# p = 6, 87 ms of the 123 the translations took.)
#
# Real expansions of a real kernel (`RP`) use real-input transforms: the spectra
# hold the `(p+1)·(2p)^(D-1)` non-redundant frequencies, 0.56× the full spectrum in
# 3D. Otherwise a task's `spec` is its lattices, transformed in place (`lat` unused).
struct SpectralWorkspace{R,D,RP,P1,P2,LT,ZT}
    Sb::Array{R,3}                # blocked spectra of the sources
    Ub::Array{R,3}                # blocked accumulated spectra of the targets
    B::Int
    fwd::P1
    bwd::P2
    lat::Vector{LT}               # per task: a box's ncp lattices (real path)
    spec::Vector{ZT}              # per task: a box's ncp spectra
end
function SpectralWorkspace(::Type{R}, ::Val{D}, p::Int, ncp::Int, nboxes::Int, ::Val{RP}) where {R,D,RP}
    n = 2p
    nlat = n^D
    nfreq = RP ? (n ÷ 2 + 1) * n^(D - 1) : nlat
    B = _block_size(nfreq, ncp)
    bdims = (2B, ncp * nboxes, nfreq ÷ B)
    Sb = Array{R,3}(undef, bdims)
    Ub = Array{R,3}(undef, bdims)
    nt = Threads.nthreads()
    ldims = (ntuple(_ -> n, Val(D))..., ncp)
    # the plans transform one box (its ncp lattices), single-threaded: the transforms
    # of a level run box by box in one thread region (FFTW's own threading spawns tasks
    # for every transform, one region each, which cost 30 ms on a 96-core node).
    # Single-threaded explicitly: a plan without num_threads takes FFTW's global
    # default, which other packages raise (FastTransforms' __init__ sets CPU_THREADS/2
    # for Float64, and FFTW.jl's set_num_threads(f, n) then copies that to Float32),
    # and threaded single-precision plans run inside these thread regions crashed in
    # FFTW's spawn_apply. Unaligned: they apply to every task's buffers.
    flags = FFTW.ESTIMATE | FFTW.UNALIGNED
    if RP
        hdims = (n ÷ 2 + 1, ntuple(_ -> n, Val(D - 1))..., ncp)
        lat = [zeros(R, ldims) for _ in 1:nt]
        spec = [zeros(Complex{R}, hdims) for _ in 1:nt]
        fwd = plan_rfft(lat[1], 1:D; flags=flags, num_threads=1)
        bwd = plan_brfft(spec[1], n, 1:D; flags=flags, num_threads=1)
    else
        lat = [zeros(R, ntuple(_ -> 0, Val(D + 1))) for _ in 1:nt]
        spec = [zeros(Complex{R}, ldims) for _ in 1:nt]
        fwd = plan_fft!(spec[1], 1:D; flags=flags, num_threads=1)
        bwd = plan_bfft!(spec[1], 1:D; flags=flags, num_threads=1)
    end
    return SpectralWorkspace{R,D,RP,typeof(fwd),typeof(bwd),eltype(lat),eltype(spec)}(Sb, Ub, B, fwd, bwd, lat, spec)
end
# f(i) for i in 1:n over the threads: every task owns the contiguous share `@threads` would give it, cut in 8 chunks,
# and claims them from its own counter (one per cache line); a task done with its share takes the chunks the others
# have not yet claimed. With every thread at speed this is the static split; a thread that runs slowly (an efficiency
# core, a share of its core) has its share's tail taken by the others, where `@threads` waits for it.
mutable struct _Claims
    @atomic next::Int
    pad::NTuple{15,Int}
end
_balanced(f, n::Int) = _balanced_task((i, t) -> f(i), n)
# the same, f(i, t) with t the task's index (1 to nthreads), for its buffers
function _balanced_task(f, n::Int)
    nt = min(Threads.nthreads(), n)
    if nt <= 1
        for i in 1:n
            f(i, 1)
        end
        return nothing
    end
    nch = min(n, 8 * nt)
    cl = [_Claims(0, ntuple(_ -> 0, Val(15))) for _ in 1:nt]
    @_threads for t in 1:nt
        for s in 0:nt-1
            v = mod1(t + s, nt)                         # own chunks first, then the next tasks'
            c0 = (v - 1) * nch ÷ nt
            m = v * nch ÷ nt - c0
            while true
                k = @atomic cl[v].next += 1
                k > m && break
                c = c0 + k
                for i in (c - 1) * n ÷ nch + 1:c * n ÷ nch
                    f(i, t)
                end
            end
        end
    end
    return nothing
end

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

# the Hadamard products of a level in the blocked layout: threads over items of a
# block and a range of its targets (as many ranges as give four items a thread, of at
# least 32 targets: the blocks alone, 63 at p = 6, left a third of a 96-core node
# idle); per item its targets in Morton order (the block stays in cache across their
# passes and neighbouring targets share sources), B ÷ W passes over a target's pairs
# per part; with three components or more, pair by pair into the target's block
# (`_hadamard_block!`), its columns zeroed first. Only the targets' columns are written
# and read.
_rp(::Val{RP}) where {RP} = RP
function _hadamard_level!(Ub::Array{R,3}, Sb::Array{R,3}, il::InteractionList, M2L::Vector{<:SpectralM2L{R}},
                          off::Int, B::Int, np::Int, NC::Val{nc}, SYM::Val, WV::Val{W}, RPV::Val) where {R,nc,W}
    ncols = size(Ub, 2)
    ncp = nc * np
    nb = size(Ub, 3)
    ntg = length(il.torder)
    nch = clamp(cld(4 * Threads.nthreads(), nb), 1, max(1, ntg ÷ 32))
    _balanced(nb * nch) do it
        blk = (it - 1) ÷ nch + 1
        ch = it - (blk - 1) * nch
        @inbounds begin
            cbase = (blk - 1) * ncols * 2B          # linear offset of this block's columns
            tbase = (blk - 1) * B
            qs = (ch - 1) * ntg ÷ nch + 1:ch * ntg ÷ nch
            if nc > 2                               # summed pair by pair into the target's columns
                for q in qs
                    t = (il.torder[q] - off - 1) * ncp
                    for i in cbase + t * 2B + 1:cbase + (t + ncp) * 2B
                        Ub[i] = zero(R)
                    end
                end
            end
            for q in qs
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

# a box's spectra (nfreq × ncp, linear in Z) into its columns of the blocked layout, and back
@inline function _to_blocked_box!(Sb::Array{R,3}, Z::AbstractArray{Complex{R}}, B::Int, j::Int, ncp::Int) where {R}
    nfreq = length(Z) ÷ ncp
    @inbounds for blk in axes(Sb, 3), k in 1:ncp
        c = (j - 1) * ncp + k
        z0 = (k - 1) * nfreq + (blk - 1) * B
        @simd for q in 1:B
            z = Z[z0 + q]
            Sb[q, c, blk] = real(z)
            Sb[B + q, c, blk] = imag(z)
        end
    end
    return Sb
end
@inline function _from_blocked_box!(Z::AbstractArray{Complex{R}}, Ub::Array{R,3}, B::Int, j::Int, ncp::Int) where {R}
    nfreq = length(Z) ÷ ncp
    @inbounds for blk in axes(Ub, 3), k in 1:ncp
        c = (j - 1) * ncp + k
        z0 = (k - 1) * nfreq + (blk - 1) * B
        @simd for q in 1:B
            Z[z0 + q] = Complex(Ub[q, c, blk], Ub[B + q, c, blk])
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
@inline function spectral_m2l_level!(pL::AbstractMatrix, ops::LevelOperators, Mp::AbstractMatrix{S}, il::InteractionList,
                                     off::Int, ws::SpectralWorkspace{R,D}, α, N::Int, nc::Int, sym::Bool=false) where {S,R,D}
    return _spectral_m2l_level!(pL, ops, Mp, il, off, ws, α, N, Val(nc), Val(sym))
end
function _spectral_m2l_level!(pL::AbstractMatrix, ops::LevelOperators, Mp::AbstractMatrix{S}, il::InteractionList,
                              off::Int, ws::SpectralWorkspace{R,D,RP}, α, N::Int, NC::Val{nc}, SYM::Val) where {S,R,D,RP,nc}
    np = _nparts(S)
    embed = ops.extra.embed
    nl = size(pL, 2)
    ncp = nc * np
    n = 2 * ops.extra.p
    nlat = n^D
    B = ws.B
    Sb, Ub = ws.Sb, ws.Ub
    # 1. every box of the level: embed its multipole, one lattice per (component, part),
    #    transform, and store its spectra in the blocked layout
    _balanced_task(nl) do j, t
        if RP
            X, Z = ws.lat[t], ws.spec[t]
            fill!(X, zero(R))
            @inbounds for b in 1:nc, k in 1:np
                c0 = ((b - 1) * np + k - 1) * nlat
                for i in 1:N
                    X[c0 + embed[i]] = _rpart(Mp[(b - 1) * N + i, off + j], k)
                end
            end
            mul!(Z, ws.fwd, X)
        else
            Z = ws.spec[t]
            fill!(Z, zero(Complex{R}))
            @inbounds for b in 1:nc, k in 1:np
                c0 = ((b - 1) * np + k - 1) * nlat
                for i in 1:N
                    Z[c0 + embed[i]] = _cpart(Mp[(b - 1) * N + i, off + j], k)
                end
            end
            ws.fwd * Z
        end
        _to_blocked_box!(Sb, Z, B, j, ncp)
    end
    # 2. Hadamard products in the blocked layout: every pair of the level
    W = _hadamard_width(nc)
    if B >= W                                   # a static call (B ≥ 8 in 3D); a dynamic one boxes its arguments
        _hadamard_level!(Ub, Sb, il, ops.M2L, off, B, np, NC, SYM, Val(W), Val(RP))
    else
        _hadamard_level!(Ub, Sb, il, ops.M2L, off, B, np, NC, SYM, Val(B), Val(RP))
    end
    # 3. every target of the level: its sums out of the blocked layout, the dense
    #    corrections of its pairs (the pinned pressure and the point-source column),
    #    the backward transform (unnormalised: divided by the lattice size) and the
    #    extraction. Any other box's spectrum is zero (ghosts are never targets).
    β = α / n^D
    tord = il.torder
    corr = any(op -> !(isempty(op.pin_row) && isempty(op.src_col)), ops.M2L)
    _balanced_task(length(tord)) do g, t
        j = tord[g] - off
        Z = ws.spec[t]
        _from_blocked_box!(Z, Ub, B, j, ncp)
        corr && _m2l_corrections!(pL, ops.M2L, Mp, il, g, j, α, nc, N)
        if RP
            Y = ws.lat[t]
            mul!(Y, ws.bwd, Z)
            @inbounds for a in 1:nc, i in 1:N
                pL[(a - 1) * N + i, j] += β * _cassemble(S, ntuple(k -> Y[((a - 1) * np + k - 1) * nlat + embed[i]], Val(_nparts(S))))
            end
        else
            ws.bwd * Z
            @inbounds for a in 1:nc, i in 1:N
                pL[(a - 1) * N + i, j] += β * _cassemble(S, ntuple(k -> Z[((a - 1) * np + k - 1) * nlat + embed[i]], Val(_nparts(S))))
            end
        end
    end
    return pL
end
# the dense corrections of target g's pairs (column j of the level's partial locals)
function _m2l_corrections!(pL::AbstractMatrix, M2L, Mp::AbstractMatrix{S}, il::InteractionList, g::Int, j::Int, α,
                           nc::Int, N::Int) where {S}
    @inbounds for q in il.tptr[g]:il.tptr[g+1]-1
        op = M2L[il.tfar[q]]
        src = il.tsrc[q]
        if !isempty(op.pin_row)
            acc = zero(S)
            for i in eachindex(op.pin_row)
                acc += op.pin_row[i] * Mp[i, src]
            end
            pL[nc * N + 1, j] += α * acc
        end
        if !isempty(op.src_col)
            v = Mp[end, src]
            for i in 1:nc * N
                pL[i, j] += α * op.src_col[i] * v
            end
        end
    end
    return pL
end
