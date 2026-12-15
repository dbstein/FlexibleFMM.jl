# Device evaluation with KernelAbstractions: one work-item per target computes the
# local expansion of its leaf (the density on the large surface, as `l2t`) plus the
# direct sum over the leaf's colleagues (as `evaluate_target`), on the flat arrays
# of the tree. The caller chooses the device through a function that moves arrays
# (`identity` for the CPU backend, `MtlArray`, `CuArray`, …), so backends and their
# array types are not dependencies of the package. The same body runs on every
# backend; on the CPU backend it reproduces the threaded evaluation to rounding.

using KernelAbstractions: KernelAbstractions, @kernel, @index, @Const, @localmem, @synchronize, @groupsize, CPU, get_backend, synchronize

# KernelAbstractions 0.10's POCL backend (the CPU through OpenCL) compiles `Base.log`, `exp` and `sincos` to OpenCL's
# builtins (SPIRVIntrinsics' device overrides). Julia's own code, compiled by POCL, runs the near field 2.0–2.2 times
# faster in 2D Laplace (`log`; Stokes 1.3–1.5), 1.6–2.7 in 3D Helmholtz (`sincos`) and 1.0–1.3 in 3D Yukawa (`exp`;
# M3 Max, bench/method_comparison/logs/mac_math_m3max.log). POCL's own method table comes first, so overlays there
# give the kernels' `_klog`, `_kexp` and `_ksincos` (src/kernels.jl) Julia's code on POCL only; OpenCL.jl's devices
# keep the builtins.
@static if isdefined(KernelAbstractions, :POCL) && isdefined(KernelAbstractions.POCL, :method_table)
    Base.Experimental.@overlay KernelAbstractions.POCL.method_table _klog(x::Union{Float32,Float64}) = Base.Math._log(x, Val(:ℯ), :log)
    Base.Experimental.@overlay KernelAbstractions.POCL.method_table _kexp(x::Union{Float32,Float64}) = Base.Math.exp_impl(x, Val(:ℯ))
    Base.Experimental.@overlay KernelAbstractions.POCL.method_table _ksincos(x::Float64) = _sincos_medium(x)
end

# Base's `sincos(::Float64)` (Julia 1.12, base/special/trig.jl), its argument reduction (`rem_pio2_kernel`,
# special/rem_pio2.jl) copied up to its last branch: for |x| ≥ 2²⁰·π/2 Base reduces by Payne–Hanek, whose UInt128
# arithmetic POCL does not compile, and this takes `sin` and `cos` there (on POCL the builtins). Equal to `sincos` on
# the host, bit for bit (test/test_device.jl).
function _sincos_medium(x::Float64)
    M = Base.Math
    if abs(x) < pi / 4
        x == 0 && return (x, 1.0)
        return M.sincos_kernel(x)
    end
    isnan(x) && return (x, x)
    xhp = M.poshighword(x)
    xhp < 0x413921fb || return (sin(x), cos(x))           # |x| ≥ 2²⁰·π/2, or infinite
    n, y = _rem_pio2_medium(x, xhp)
    si, co = M.sincos_kernel(y)
    n &= 3
    return n == 0 ? (si, co) : n == 1 ? (co, -si) : n == 2 ? (-si, -co) : (-co, si)
end
# Base's `rem_pio2_kernel(::Float64)` for |x| < 2²⁰·π/2 (`xhp` the high word of |x|): Cody–Waite with two constants,
# the precise scheme near multiples of π/2 and past 9π/4
@inline function _rem_pio2_medium(x::Float64, xhp)
    M = Base.Math
    if xhp <= 0x400f6a7a                                   # |x| ≲ 5π/4
        (xhp & 0xfffff) == 0x921fb && return M.cody_waite_ext_pio2(x, xhp)
        q = xhp <= 0x4002d97c ? 1 : 2                      # |x| ≲ 3π/4
        return x > 0 ? M.cody_waite_2c_pio2(x, Float64(q), q) : M.cody_waite_2c_pio2(x, -Float64(q), -q)
    elseif xhp <= 0x401c463b                               # |x| ≲ 9π/4
        xhp == (xhp <= 0x4015fdbc ? 0x4012d97c : 0x401921fb) && return M.cody_waite_ext_pio2(x, xhp)
        q = xhp <= 0x4015fdbc ? 3 : 4                      # |x| ≲ 7π/4
        return x > 0 ? M.cody_waite_2c_pio2(x, Float64(q), q) : M.cody_waite_2c_pio2(x, -Float64(q), -q)
    end
    return M.cody_waite_ext_pio2(x, xhp)
end

"""
    DeviceEvaluator(fmm, to=identity; fast=false)

The tree data the device evaluation needs, moved once with `to`: the colleagues,
source ranges, levels and centers of the nodes, the method's far-field data (the
large surface of every level for the kernel-independent methods, `DeviceSurface`;
the scale per level and the recurrence tables for the harmonic methods,
`DeviceHarmonic`), the leaf and the output slot of every source, and the kernel,
with the `FastMath` policy if `fast` (relaxed arithmetic, `fastmath(K)`; the
kernel's own policy otherwise). `to` maps a CPU array to the device's array type.
"""
struct DeviceEvaluator{D,K,AI,VI,VP,F}
    kernel::K
    colleagues::AI        # 3^D × nnodes, Int32
    level::VI
    centers::VP           # SVector{D,T} per node
    far::F                # DeviceSurface or DeviceHarmonic
    gplo::AI              # per group and node: its points' range in the group's numbering, Int32
    gphi::AI
    gpoint_node::Vector{VI}   # per group: the leaf of each group-local sorted point
    gperm::Vector{VI}         # per group: the original index within the group of each sorted point
end
ngroups(dev::DeviceEvaluator) = length(dev.gperm)

# the far-field data per method, passed to the kernels as one argument (adapted
# to device arrays field by field)
struct DeviceSurface{AR}
    ysoa::AR              # large surface per level, nlarge × D × nlevels
end
struct DeviceHarmonic{V,TB}
    p::Int
    nb::Int               # scalar expansions per box (1, or 4 for Stokes)
    scales::V             # 1/w per level
    tb::TB                # HarmonicTables on the device
end
Adapt.@adapt_structure DeviceSurface
Adapt.@adapt_structure DeviceHarmonic

function _device_far(ops::Vector, ::AbstractKernelIndependent, L::Int, to, ::Val{D}, R::Type=eltype(ops[1].extra.ysoa)) where {D}
    ys = ops[1].extra.ysoa
    ysoa = Array{R,3}(undef, size(ys, 1), D, L)
    for l in 1:L
        ysoa[:, :, l] = ops[l].extra.ysoa
    end
    return DeviceSurface(to(ysoa))
end
function _device_far(ops::Vector, m::HarmonicMethod, L::Int, to, ::Val{D}) where {D}
    tb = ops[1].extra.tb
    return DeviceHarmonic(m.p, _nblocks(m), to([ops[l].extra.scale for l in 1:L]),
                          HarmonicTables(tb.p, to(tb.a), to(tb.b), to(tb.e), to(tb.cz), to(tb.cm), to(tb.cp)))
end
_device_far(ops::Vector, m, L::Int, to, ::Val) = throw(ArgumentError("the device evaluation is written for the kernel-independent and harmonic methods"))
_device_far(ops::Vector, m::SphericalHarmonics{<:Yukawa3D}, L::Int, to, ::Val) = throw(ArgumentError("the Yukawa harmonic method is not on the device yet"))

# the centers of the nodes from their cells and levels, on the device
@kernel function _centers!(centers, @Const(cell), @Const(level), origin, W0)
    i = @index(Global, Linear)
    @inbounds centers[i] = _center(origin, SVector{length(origin),Int}(cell[i]), W0 * typeof(W0)(0.5)^(Int(level[i]) - 1))
end

"""
    device_state(state, to=identity)

The per-evaluation data: the locals, sorted sources and densities of a built state,
moved with `to`.
"""
device_state(state::FMMState, to=identity) =
    (locals=to(state.locals), sources=Tuple(map(to, state.sources)), τ=map(x -> x === nothing ? nothing : to(x), state.τ))
# the inputs of a device evaluation as tuples of per-group arrays (one group: plain arrays accepted)
_group_tuple(x::Tuple) = x
_group_tuple(x) = (x,)

@inline _load_col(L, k::Int, i::Int, n::Int, ::Val{1}) = @inbounds L[k, i]
@inline _load_col(L, k::Int, i::Int, n::Int, ::Val{nc}) where {nc} = SVector(ntuple(a -> (@inbounds L[(a - 1) * n + k, i]), Val(nc)))

# the near field of one colleague over the groups (tuples of per-group arrays,
# unrolled by recursion; `nothing` densities: no sources); the self term is excluded
# in the target's own group `sg` only
@inline function _device_near(K, sources::Tuple, τ::Tuple, gplo, gphi, node, x, sg, skip, acc, output, g::Int)
    τg = first(τ)
    if τg !== nothing
        xs = first(sources)
        @inbounds for j in Int(gplo[g, node]):Int(gphi[g, node])
            (g == sg && j == skip) && continue
            acc += target_field(K, xs[j], x, τg[j], output)
        end
    end
    return _device_near(K, Base.tail(sources), Base.tail(τ), gplo, gphi, node, x, sg, skip, acc, output, g + 1)
end
@inline _device_near(K, ::Tuple{}, ::Tuple{}, gplo, gphi, node, x, sg, skip, acc, output, g::Int) = acc

@kernel function _evaluate_kernel!(out, @Const(oidx), @Const(targets), @Const(tnode), @Const(tskip), @Const(locals),
                                   @Const(ysoa), @Const(level), @Const(centers), @Const(colleagues), @Const(gplo),
                                   @Const(gphi), sources, τ, sg::Int32, K, output, ::Val{D}, ::Val{nc}) where {D,nc}
    q = @index(Global, Linear)
    @inbounds begin
        x = targets[q]
        i = Int(tnode[q])
        l = Int(level[i])
        xrel = x - centers[i]
        acc = zero(eltype(out))
        N = size(ysoa, 1)
        for k in 1:N
            y = SVector(ntuple(d -> ysoa[k, d, l], Val(D)))
            acc += target_field(K, y, xrel, _load_col(locals, k, i, N, Val(nc)), output)
        end
        skip = Int(tskip[q])
        for c in 1:3^D
            node = Int(colleagues[c, i])
            node == 0 && continue
            acc = _device_near(K, sources, τ, gplo, gphi, node, x, Int(sg), skip, acc, output, 1)
        end
        out[oidx[q]] = acc
    end
end

"""
    evaluate!(out, dev::DeviceEvaluator, ds, targets, nodes; output=Potential(), workgroupsize=256)

Device evaluation at `targets` (a device vector of `SVector`s) located in the leaves
`nodes` (a device `Int32` vector, from `locate` on the CPU), from the device state
`ds`; the backend is that of `out`.
"""
function evaluate!(out::AbstractVector, dev::DeviceEvaluator{D}, ds, targets::AbstractVector, nodes::AbstractVector;
                   output=Potential(), workgroupsize=256) where {D}
    nt = length(targets)
    length(out) == nt == length(nodes) || throw(DimensionMismatch("out, targets and nodes differ in length"))
    backend = get_backend(out)
    ident = similar(nodes)
    copyto!(ident, Int32.(1:nt))
    skip = similar(nodes)
    fill!(skip, Int32(0))
    _launch!(backend, workgroupsize, out, ident, targets, nodes, skip, 0, dev, ds, output)
    return out
end

"""
    evaluate_at_sources!(out, dev::DeviceEvaluator, ds, g=1; output=Potential(), workgroupsize=256)

`out[i]` = `output` at point `i` of group `g` (the group's original order) from all
other sources of all groups, on the device.
"""
function evaluate_at_sources!(out::AbstractVector, dev::DeviceEvaluator{D}, ds, g::Int=1; output=Potential(), workgroupsize=256) where {D}
    1 <= g <= ngroups(dev) || throw(ArgumentError("group $g of $(ngroups(dev))"))
    sources = _group_tuple(ds.sources)
    n = length(sources[g])
    length(out) == n || throw(DimensionMismatch("expected $n outputs for group $g"))
    backend = get_backend(out)
    skip = similar(dev.gperm[g])
    copyto!(skip, Int32.(1:n))
    _launch!(backend, workgroupsize, out, dev.gperm[g], sources[g], dev.gpoint_node[g], skip, g, dev, ds, output)
    return out
end

function _launch!(backend, workgroupsize, out, oidx, targets, nodes, skip, sg::Int, dev::DeviceEvaluator{D}, ds, output) where {D}
    dsg = (locals=ds.locals, sources=_group_tuple(ds.sources), τ=_group_tuple(ds.τ))
    _launch_far!(dev.far, backend, workgroupsize, out, oidx, targets, nodes, skip, sg, dev, dsg, output)
    synchronize(backend)
    return out
end
function _launch_far!(far::DeviceSurface, backend, workgroupsize, out, oidx, targets, nodes, skip, sg, dev::DeviceEvaluator{D}, ds, output) where {D}
    nc = ncomp(dev.kernel, Val(D))
    kern = _evaluate_kernel!(backend, workgroupsize)
    kern(out, oidx, targets, nodes, skip, ds.locals, far.ysoa, dev.level, dev.centers, dev.colleagues, dev.gplo, dev.gphi,
         ds.sources, ds.τ, Int32(sg), dev.kernel, output, Val(D), Val(nc); ndrange=length(targets))
    return out
end
function _launch_far!(far::DeviceHarmonic, backend, workgroupsize, out, oidx, targets, nodes, skip, sg, dev::DeviceEvaluator{3}, ds, output)
    kern = _evaluate_harmonic_kernel!(backend, workgroupsize)
    kern(out, oidx, targets, nodes, skip, ds.locals, far, dev.level, dev.centers, dev.colleagues, dev.gplo, dev.gphi,
         ds.sources, ds.τ, Int32(sg), dev.kernel, output, Val(far.nb); ndrange=length(targets))
    return out
end

# The self evaluation of group `sg` by leaves, for groups whose sources and densities are arrays of one type
# each: a workgroup a pass of TPT·WG of a leaf's targets (the items `ileaf`, `iq0`: the leaf, its first
# target; `_eval_items`), TPT to a work-item; the far field of the leaf's local expansion at them; and the
# near field over the colleagues and the groups, in tiles of WG sources that the workgroup stages in local
# memory and every work-item reads for its TPT targets. The far field of the kernel-independent methods is
# a near field too, of the leaf's local densities on its level's large surface (1352 points for the cube
# at p = 8, a quarter of the work of a uniform tree of 10⁶ points at ppl 800), in the same tiles: read by
# each work-item from global memory it took 26 instructions an interaction against 12. Against a
# work-item per target that reads every source from global memory (`_evaluate_kernel!`): the targets of a
# workgroup share their colleagues, so no warp diverges, and a source read once from memory serves WG·TPT
# targets. The own point is skipped in the leaf's own tile only.
@kernel function _evaluate_leaves_kernel!(out, @Const(oidx), @Const(targets), @Const(ileaf), @Const(iq0), @Const(locals), far,
                                          @Const(level), @Const(centers), @Const(colleagues), @Const(gplo),
                                          @Const(gphi), sources, τ, sg::Int32, Kk, cK, output, ::Val{D}, ::Val{nc},
                                          ::Val{WG}, ::Val{TPT}) where {D,nc,WG,TPT}
    K = _kernel_value(Kk)
    b = @index(Group, Linear)
    t = @index(Local, Linear)
    # a staged source as one element, point and density (16 bytes for a scalar density in 3D in Float32: one
    # load of the local memory, which is 32-byte aligned, where separate arrays took four)
    st_t = @localmem Tuple{eltype(eltype(sources)),eltype(eltype(τ))} (WG,)
    ft_t = @localmem Tuple{_far_point_type(far, Val(D)),_far_density_type(locals, Val(nc))} (WG,)
    @inbounds begin
        i = Int(ileaf[b])
        s = Int(sg)
        hi = Int(gphi[s, i])
        let q0 = Int(iq0[b])
            qs = _leaf_slots(q0, t, Val(WG), Val(TPT))
            xs = _leaf_points(targets, qs, hi)                          # past the leaf: one of its points, not stored
            accs = _leaf_zeros(eltype(out), Val(TPT))
            if far isa DeviceSurface                                    # in tiles, relative to the center
                l = Int(level[i])
                xr = _leaf_relative(xs, centers[i])
                N = size(far.ysoa, 1)
                for k0 in 1:WG:N
                    k = k0 + t - 1
                    if k <= N
                        ft_t[t] = (_far_point(far.ysoa, k, l, Val(D)), _prescale(cK, _load_col(locals, k, i, N, Val(nc))))
                    end
                    @synchronize()
                    accs = _tile_near(accs, K, ft_t, xr, min(WG, N - k0 + 1), output, Val(WG))
                    @synchronize()
                end
            else
                accs = _leaf_far(far, locals, i, level, centers, xs, accs, K, output, Val(D), Val(nc))
            end
            for c in 1:3^D
                node = Int(colleagues[c, i])
                for g in 1:length(sources)
                    jlo = node == 0 ? 1 : Int(gplo[g, node])
                    jhi = node == 0 ? 0 : Int(gphi[g, node])
                    own = g == s && node == i
                    src = sources[g]
                    den = τ[g]
                    for j0 in jlo:WG:jhi
                        j = j0 + t - 1
                        if j <= jhi
                            st_t[t] = (src[j], _prescale(cK, den[j]))
                        end
                        @synchronize()
                        m = min(WG, jhi - j0 + 1)
                        if own
                            for jj in 1:m
                                p = st_t[jj]
                                accs = _near_own(accs, K, p[1], xs, p[2], output, j0 + jj - 1, qs)
                            end
                        else
                            accs = _tile_near(accs, K, st_t, xs, m, output, Val(WG))
                        end
                        @synchronize()
                    end
                end
            end
            for a in 1:TPT
                qs[a] <= hi && (out[oidx[qs[a]]] = accs[a])
            end
        end
    end
end
# (helpers, so that no closure in the kernel's body captures its locals: KernelAbstractions' transform of the
# body assigns them in several places, and a captured variable assigned twice is boxed, which a device rejects)
# the targets of work-item t in a pass from q0, their points (past the leaf's last, its last), zeros for them
@inline _leaf_slots(q0, t, ::Val{WG}, ::Val{TPT}) where {WG,TPT} = ntuple(@inline(a -> q0 + (a - 1) * WG + t - 1), Val(TPT))
@inline _leaf_points(targets, qs, hi) = map(@inline(q -> @inbounds(targets[min(q, hi)])), qs)
@inline _leaf_zeros(::Type{T}, ::Val{TPT}) where {T,TPT} = ntuple(@inline(_ -> zero(T)), Val(TPT))
# the far field's tiles: the targets relative to the leaf's center, point k of level l's large surface, and the
# types of the points and densities (placeholders for the harmonic methods, which take no tiles)
@inline _leaf_relative(xs, c0) = map(@inline(x -> x - c0), xs)
@inline _far_point(ysoa, k, l, ::Val{D}) where {D} = SVector(ntuple(@inline(d -> @inbounds(ysoa[k, d, l])), Val(D)))
_far_point_type(::DeviceSurface{AR}, ::Val{D}) where {AR,D} = SVector{D,eltype(AR)}
_far_point_type(far, ::Val{D}) where {D} = SVector{D,Float32}
_far_density_type(locals, ::Val{1}) = eltype(locals)
_far_density_type(locals, ::Val{nc}) where {nc} = SVector{nc,eltype(locals)}
# one source (y, w) at the targets xs, onto accs; in the target's own leaf, not at the target itself (jg == q)
@inline _near_one(accs, K, y, xs, w, output) = map(@inline((acc, x) -> acc + target_field(K, y, x, w, output)), accs, xs)
@inline _near_own(accs, K, y, xs, w, output, jg, qs) =
    map(@inline((acc, x, q) -> (v = target_field(K, y, x, w, output); acc + ifelse(jg == q, zero(v), v))), accs, xs, qs)
# A kernel whose fields are a constant c times those of the kernel with c = 1 (Laplace's in 3D, for scalar
# densities): the tiles stage c·τ and evaluate the unit kernel, a multiplication less an interaction (of 10).
# The unit kernel goes in a type parameter (`Val`), so that the compiler sees its c = 1.
_unit_kernel(K, ::Type) = (K, nothing)
_unit_kernel(K::Laplace3D{T,P}, ::Type{<:Number}) where {T,P} = (Val(Laplace3D{T,P}(one(T))), K.c)
@inline _kernel_value(::Val{K}) where {K} = K
@inline _kernel_value(K) = K
@inline _prescale(::Nothing, w) = w
@inline _prescale(c, w) = c * w
# the m staged sources of a tile at the targets xs, onto accs; a full tile in steps of four, unrolled (a loop of
# one source a step spent 6 of its 43 instructions on the loop at four targets a work-item)
@inline function _tile_near(accs, K, tile, xs, m, output, ::Val{WG}) where {WG}
    if WG % 4 == 0 && m == WG
        for j0 in 1:4:WG
            Base.Cartesian.@nexprs 4 u -> begin
                p = @inbounds tile[j0 + u - 1]
                accs = _near_one(accs, K, p[1], xs, p[2], output)
            end
        end
    else
        for jj in 1:m
            p = @inbounds tile[jj]
            accs = _near_one(accs, K, p[1], xs, p[2], output)
        end
    end
    return accs
end
# the far field of leaf i at the targets xs, onto accs, for the harmonic methods (`nb` in the place of the
# components, the scalar expansions per box; the kernel-independent ones' is the kernel's tiles)
@inline function _leaf_far(far::DeviceHarmonic, locals, i, level, centers, xs, accs, K, output, ::Val{D}, ::Val{nb}) where {D,nb}
    @inbounds begin
        s = far.scales[Int(level[i])]
        c0 = centers[i]
        L = view(locals, :, i)
        accs = map((acc, u) -> acc + convert(typeof(acc), u), accs,
                   _harmonic_far_at(L, map(x -> (x - c0) * s, xs), s, far.p, far.tb, output, Val(nb)))
    end
    return accs
end

# The self evaluation of a plan's group g: by leaves where its groups' sources and densities are arrays of one
# type each (`_evaluate_leaves_kernel!`, over the work items `items = (ileaf, iq0)` of `_eval_items`; on the CPU
# backend the same items on Julia threads, `_evaluate_leaves_threads!`), else by targets (`evaluate_at_sources!`)
# whether the groups' sources and densities are arrays of one type each, as the kernels by tiles take them
_homogeneous_groups(sources::Tuple, τ::Tuple) =
    all(x -> typeof(x) === typeof(sources[1]), sources) && all(x -> typeof(x) === typeof(τ[1]), τ) && τ[1] isa AbstractVector
# whether a backend runs the kernels by tiles in local memory (`_evaluate_leaves_kernel!`, `_s2m_tiles_kernel!`).
# KernelAbstractions 0.9 runs a kernel on the CPU split at its barriers, each part a loop over the work-items: a loop
# around a barrier runs once for the group, outside the work-items, where these kernels cannot read the group index
# their leaf's range of points comes from. There the kernels without local memory serve (`evaluate_at_sources!`,
# `_s2m_kernel!`); the CPU backend of 0.10 (POCL) compiles them as a GPU does.
const _KA_POCL = pkgversion(KernelAbstractions) >= v"0.10"
_local_tiles(backend) = true
_local_tiles(::CPU) = _KA_POCL
# a workgroup of one warp (its barriers are cheap) and 4 targets a work-item (a staged source serves 4): on the
# bench's trees of 10⁶ points (uniform, circle, clustered) the evaluation took 6.5, 6.9, 9.1 ms on an RTX A6000
# against 7.3, 8.0, 10.5 at 64 × 2, and 3.0, 3.1, 3.9 against 3.1, 3.2, 4.2 on an RTX PRO 6000 Blackwell
const _LEAF_WG = 32
const _LEAF_TPT = 4
function _evaluate_leaves!(out::AbstractVector, dev::DeviceEvaluator{D}, items, ds, g::Int; output=Potential()) where {D}
    sources = _group_tuple(ds.sources)
    τ = _group_tuple(ds.τ)
    backend = get_backend(out)
    backend isa CPU && _CPU_LEAVES[] && _homogeneous_groups(sources, τ) && !(dev.far isa DeviceHarmonic && D != 3) &&
        return _evaluate_leaves_threads!(out, dev, items, sources, τ, ds.locals, g, output)
    (_local_tiles(backend) && _homogeneous_groups(sources, τ) && !(dev.far isa DeviceHarmonic && D != 3)) ||
        return evaluate_at_sources!(out, dev, ds, g; output=output)
    n = length(sources[g])
    length(out) == n || throw(DimensionMismatch("expected $n outputs for group $g"))
    nc = dev.far isa DeviceHarmonic ? dev.far.nb : ncomp(dev.kernel, Val(D))
    ileaf, iq0 = items
    Ku, cK = _unit_kernel(dev.kernel, eltype(τ[1]))
    isempty(ileaf) || _evaluate_leaves_kernel!(backend, _LEAF_WG)(
        out, dev.gperm[g], sources[g], ileaf, iq0, ds.locals, dev.far, dev.level, dev.centers, dev.colleagues, dev.gplo,
        dev.gphi, sources, τ, Int32(g), Ku, cK, output, Val(D), Val(nc), Val(_LEAF_WG), Val(_LEAF_TPT);
        ndrange=_LEAF_WG * length(ileaf))
    return out
end

# On the CPU backend the same work items on Julia threads, with the host's loops: each thread takes an item at a time
# (the items come by cost, largest first, so contiguous chunks, `@threads :dynamic`, put the costliest together: 2 to
# 3 times slower on clustered points), four targets at a time, the near field by `_direct_range4` (sources in order,
# `@simd`, the sums reassociated). Through POCL the kernel by tiles compiles to loops over the work-items around its
# barriers, a source staged in memory for each tile; on 96 cores of a Genoa node and 64 of an Icelake one, 10⁶ points,
# the black box at p = 6, this took 0.41–0.48 of its time for the Stokeslet on the Genoa node and 0.62–0.80 elsewhere,
# and 0.62–0.92 of the host's `evaluate_at_sources` (`bench/method_comparison/ka_cpu_leaf_threads.jl`); the whole
# matvec, black box and cube, 0.69–0.93 (`ka_cpu_leaves_matvec.sh`). `_CPU_LEAVES[] = false` restores the kernel (or,
# on KernelAbstractions 0.9, the evaluation by targets).
const _CPU_LEAVES = Ref(true)
function _evaluate_leaves_threads!(out::AbstractVector, dev::DeviceEvaluator{D}, items, sources, τ, locals, g::Int,
                                   output) where {D}
    n = length(sources[g])
    length(out) == n || throw(DimensionMismatch("expected $n outputs for group $g"))
    ileaf, iq0 = items
    nc = dev.far isa DeviceHarmonic ? dev.far.nb : ncomp(dev.kernel, Val(D))
    W = _LEAF_WG * _LEAF_TPT
    m = length(ileaf)
    next = Threads.Atomic{Int}(1)
    @sync for _ in 1:min(Threads.nthreads(), m)
        Threads.@spawn while true
            b = Threads.atomic_add!(next, 1)
            b > m && break
            @inbounds _leaf_item_threads!(out, dev, locals, sources, τ, g, Int(ileaf[b]), Int(iq0[b]), W, output,
                                          Val(D), Val(nc))
        end
    end
    return out
end
# the targets q0 … q0 + W - 1 of leaf i (to its last); past the last, its last point with itself skipped, not stored
function _leaf_item_threads!(out::AbstractVector{Tz}, dev, locals, sources, τ, g, i, q0, W, output, ::Val{D},
                             ::Val{nc}) where {Tz,D,nc}
    tg = sources[g]
    oidx = dev.gperm[g]
    K = dev.kernel
    @inbounds begin
        hi = Int(dev.gphi[g, i])
        for qa in q0:4:min(q0 + W - 1, hi)
            qs = (qa, qa + 1, qa + 2, qa + 3)
            xs = _leaf_points(tg, qs, hi)
            own = map(q -> min(q, hi), qs)
            accs = _leaf_far_threads(dev.far, locals, i, dev.level, dev.centers, xs, _leaf_zeros(Tz, Val(4)), K, output,
                                     Val(D), Val(nc))
            for c in 1:3^D
                node = Int(dev.colleagues[c, i])
                node == 0 && continue
                for h in eachindex(sources)
                    r = Int(dev.gplo[h, node]):Int(dev.gphi[h, node])
                    accs = _direct_range4(K, sources[h], τ[h], xs, r, h == g && node == i ? own : (0, 0, 0, 0), accs, output)
                end
            end
            for a in 1:4
                qs[a] <= hi && (out[oidx[qs[a]]] = accs[a])
            end
        end
    end
    return nothing
end
# the far field: of the kernel-independent methods the leaf's local densities on its level's large surface, as a near
# field relative to the leaf's center; of the others as the kernel's (`_leaf_far`)
@inline function _leaf_far_threads(far::DeviceSurface, locals, i, level, centers, xs, accs, K, output, ::Val{D},
                                   ::Val{nc}) where {D,nc}
    @inbounds begin
        l = Int(level[i])
        xr = _leaf_relative(xs, centers[i])
        N = size(far.ysoa, 1)
        for k in 1:N
            accs = _near_one(accs, K, _far_point(far.ysoa, k, l, Val(D)), xr, _load_col(locals, k, i, N, Val(nc)), output)
        end
    end
    return accs
end
@inline _leaf_far_threads(far, locals, i, level, centers, xs, accs, K, output, ::Val{D}, ::Val{nc}) where {D,nc} =
    _leaf_far(far, locals, i, level, centers, xs, accs, K, output, Val(D), Val(nc))

# the harmonic methods: the local expansion through the folds of harmonics.jl
@inline _harmonic_far(L, x̂, s, p, tb, ::Potential, ::Val{1}) = _harmonic_potential(L, x̂, p, tb)
@inline _harmonic_far(L, x̂, s, p, tb, ::Gradient, ::Val{1}) = _harmonic_gradient(L, x̂, p, tb) * s
@inline _harmonic_far(L, x̂, s, p, tb, output, ::Val{4}) = _stokes_output(L, (p + 1)^2, x̂, s, p, tb, output)
# at a work-item's targets: the Laplace potentials by one fold at all of them (the coefficients read once:
# the leaf evaluation of the bench's 10⁶ points, p = 12, Float32, 5.0 → 4.7 and 7.2 → 6.6 ms on an RTX
# A6000, uniform and clustered), the other outputs target by target (the Stokes velocity's at all four
# was slower, 18 → 21 and 28 → 34 ms: its twelve coefficients a term, live for four targets, spill)
@inline _harmonic_far_at(L, x̂s::Tuple, s, p, tb, output, ::Val{nb}) where {nb} = map(x̂ -> _harmonic_far(L, x̂, s, p, tb, output, Val(nb)), x̂s)
@inline _harmonic_far_at(L, x̂s::Tuple, s, p, tb, ::Potential, ::Val{1}) = _harmonic_potential(L, x̂s, p, tb)
@kernel function _evaluate_harmonic_kernel!(out, @Const(oidx), @Const(targets), @Const(tnode), @Const(tskip), @Const(locals),
                                            far, @Const(level), @Const(centers), @Const(colleagues), @Const(gplo),
                                            @Const(gphi), sources, τ, sg::Int32, K, output, ::Val{nb}) where {nb}
    q = @index(Global, Linear)
    @inbounds begin
        x = targets[q]
        i = Int(tnode[q])
        s = far.scales[Int(level[i])]
        acc = convert(eltype(out), _harmonic_far(view(locals, :, i), (x - centers[i]) * s, s, far.p, far.tb, output, Val(nb)))
        skip = Int(tskip[q])
        for c in 1:27
            node = Int(colleagues[c, i])
            node == 0 && continue
            acc = _device_near(K, sources, τ, gplo, gphi, node, x, Int(sg), skip, acc, output, 1)
        end
        out[oidx[q]] = acc
    end
end
