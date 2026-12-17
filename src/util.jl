# Shared enumerations and small helpers.
#
# Everything that assigns a slot to a child, a colleague or an M2L offset goes through
# the functions in this file, so the tree builder, the point locator, the operator
# builders and the interaction-list builder can never disagree on an ordering.

"""
    @_threads for x in itr ... end
    @_threads blas for x in itr ... end

A parallel loop over `itr` (indexable: a range, `eachindex`, a vector of chunks), by default on
ThreadTeams.jl's pool (`_thread_schedule`): one persistent worker task a thread of the `:default`
pool, which spins for 100 µs after a loop and then sleeps, and which KernelAbstractions' CPU backend
(POCL, from KernelAbstractions 0.10) runs its kernels on too, so the package's loops and the kernels
share one set of workers. Each worker starts on its contiguous share of the iterations and then
takes what is left of the others' (`_team_range`); a worker that ran part of a loop spins until the
loop ends, so a loop of tasks that take work from a counter starts no more of them than there is
work for (the M2L's). A loop with little work took 4–9 µs there on 94 pinned threads of a 96-core
Genoa node, against 0.19–0.55 ms as `Threads.@threads :static` (which starts a task a thread at
every loop) and more after a kernel or a serial stretch; the box code's applications took 0.59–1.03
times as long there and 0.61–1.04 on a 64-core Icelake node against the earlier schedules, the
particle FMM's matvec 0.89–0.98 and 0.71–0.92 (medians; `docs/framework.md`, "Threading").
`FLEXIBLEFMM_THREADS=static` or `dynamic` selects `Threads.@threads` with tasks pinned to the threads
or free, `measure` the faster of the two as measured on the first loop (the earlier default: a loop
with little work took 12–18 ms with free tasks at 95–96 Julia threads of the Genoa node against
0.3–0.7 ms pinned, while on a 64-core Icelake node free tasks took 0.16 ms against 0.35–0.4 ms
pinned; `bench/method_comparison/threads_overhead.jl`). Inside another threaded loop: inside a loop
of the pool the loop runs serially on its chunk's thread (ThreadTeams), inside `Threads.@threads` on
free tasks, as before.

With `blas`, for a loop whose body calls BLAS, BLAS runs on one thread for the loop (outside
another threaded loop; the count is restored after it): every thread's work is its own share, and a
BLAS called from many threads at once with threads of its own either queues the calls (OpenBLAS,
one pool) or starts a team of threads for every calling thread (MKL and AOCL, OpenMP): the box
code's table build on 96 threads of a Genoa node under MKL ran 96 teams of 96 threads and did not
finish in 20 minutes (`bench/blas/compare.sh`). Only there: libblastrampoline looks the libraries'
threading functions up by name at every call of `BLAS.get_num_threads` and `set_num_threads`, 32 µs
a call on an M3 Max with OpenBLAS and 131 µs with Accelerate forwarded (about 7 µs a hold and
release on Linux), and a hold in every loop made the host box code there 1.1 to 5.3 times slower
under Accelerate (`paper` at tol 1e-3: 4.6 → 24 ms), most of it in the near field's per-piece
gathers and adds (two loops a class and piece), which call no BLAS. On one Julia thread no loop
holds (`_blas_hold`).
"""
macro _threads(args...)
    (length(args) == 1 || (length(args) == 2 && args[1] === :blas)) || error("usage: @_threads [blas] for … end")
    loop = args[end]
    (loop isa Expr && loop.head === :for && loop.args[1] isa Expr && loop.args[1].head === :(=)) ||
        error("usage: @_threads [blas] for x in itr … end")
    x, itr = loop.args[1].args
    body = loop.args[2]
    hold = length(args) == 2
    v, a, b = gensym("itr"), gensym("a"), gensym("b")     # the loop's body may use a variable of any name
    M = @__MODULE__
    return esc(quote
        let $v = $itr
            $M._threads_run($M._LoopBody(function ($a::Int, $b::Int)
                    for $x in view($v, ($a:$b) .+ (firstindex($v) - 1))
                        $body
                    end
                    return nothing
                end), length($v), $hold)
        end
    end)
end
# A loop's body, `f(first, last)` over a range of its iterations, untyped, so that the schedules (`_threads_run`: the
# pool's machinery, `Threads.@threads`) compile once a session, not once a loop. Specialized on each loop's closure,
# the first call of a new loop (a call site, or a type combination of the code around it) compiled for 440–460 ms on
# an M3 Max on the pool and 88 ms as `Threads.@threads` (each schedule's expansion of the loop), and the main suite
# took 986 s against 524; untyped 9 ms, at a dynamic call a range
struct _LoopBody
    f::Any
end
(l::_LoopBody)(a::Int, b::Int) = (l.f(a, b); nothing)
# `body` over `1:n` by the session's schedule (`_thread_schedule`)
function _threads_run(body::_LoopBody, n::Int, hold::Bool)
    if ccall(:jl_in_threaded_region, Cint, ()) != 0
        _chunks_dynamic(body, n)
    elseif _thread_schedule() === :teams
        # (nested in a loop of the pool it runs serially, and holds nothing)
        nb = hold && !_in_team_loop() ? _blas_hold() : 1
        try
            _team_range(body, n)
        finally
            _blas_release(nb)
        end
    else
        nb = hold ? _blas_hold() : 1
        try
            if _thread_schedule() === :static
                try
                    _chunks_static(body, n)
                catch err
                    err isa ErrorException && occursin("cannot be used concurrently", err.msg) || rethrow()
                    _chunks_dynamic(body, n)
                end
            else
                _chunks_dynamic(body, n)
            end
        finally
            _blas_release(nb)
        end
    end
    return nothing
end
# `body(first, last)` over contiguous ranges covering `1:n` on the pool, each worker starting on its own share as
# `Threads.@threads :static` places them, and taking what is left of the others' once done with it (`:steal`, in
# ranges of an eighth of a share). With one share a worker (`:static`), a share the caller took over ran late: at
# `-t 64` on the 64 cores of an Icelake node (65 threads with Julia 1.12's interactive one) the caller, not a worker
# of the pool, runs a share whose worker has not started within 2 µs, on a core a worker runs on too, and the
# particle FMM's self evaluation took 1.3–1.5 times as long as under `Threads.@threads`; with stealing 0.7–0.9
_team_range(body::_LoopBody, n::Int) = (ThreadTeams.foreach_range(body, n; schedule=:steal); nothing)
# `Threads.@threads` over `1:n`: a task a thread, the k-th on the k-th contiguous chunk, as it splits a range
@inline function _chunk(k::Int, nt::Int, n::Int)
    q, r = divrem(n, nt)
    lo = (k - 1) * q + min(k - 1, r) + 1
    return lo, lo + q - (k > r)
end
function _chunks_static(body::_LoopBody, n::Int)
    nt = Threads.nthreads()
    Threads.@threads :static for k in 1:nt
        lo, hi = _chunk(k, nt, n)
        lo <= hi && body(lo, hi)
    end
end
function _chunks_dynamic(body::_LoopBody, n::Int)
    nt = Threads.nthreads()
    Threads.@threads :dynamic for k in 1:nt
        lo, hi = _chunk(k, nt, n)
        lo <= hi && body(lo, hi)
    end
end
# Inside a loop of the pool (or, on one thread, anywhere), where a loop of the pool runs serially; and inside any
# threaded loop, the pool's or `Threads.@threads`' (`jl_in_threaded_region` does not see the pool's loops): a
# product there is not split over the threads
const _TEAM_SCHEDULE = ThreadTeams.StaticSchedule()
@inline _in_team_loop() = ThreadTeams.runs_serially(_TEAM_SCHEDULE)
@inline _in_threaded_loop() = ccall(:jl_in_threaded_region, Cint, ()) != 0 || (Threads.nthreads() > 1 && _in_team_loop())
# BLAS on one thread for a threaded loop: the count it had, restored by `_blas_release`. On one Julia thread none:
# nothing shares BLAS's threads there, and the holds a pass makes unconditionally (the black box's and the harmonic
# methods' M2L) kept their products on one: a particle FMM's application at -t 1 under OpenBLAS took 1.3 to 3.5
# times as long on an M3 Max (the black box uncompressed, 50 000 points: 1.33 s against 0.38), under Accelerate the same
_blas_hold() = Threads.nthreads() == 1 ? 1 : (n = _blas_threads(); n > 1 && _blas_set!(1); n)
_blas_release(n::Int) = (n > 1 && _blas_set!(n); nothing)
# `f()` with BLAS on one thread throughout, where products go over the Julia threads (`_host_by_threads`: not under
# Accelerate, nor with `FLEXIBLEFMM_PRODUCTS=blas`; `on` false: as it is): a particle FMM's passes, as the box code's
# application. Their products between the threaded loops (M2M, L2L, the compressed M2L's `Vt·M` and `U·Lt`, the
# pseudo-inverses) then split over the Julia threads (`_mul_blocks!`, `column_blocks`) where they went to BLAS's
# own, which start after a loop of the Julia threads with those threads still holding the cores: on 94 pinned
# threads of a 96-core Genoa node AOCL's L2L of the black box's Laplace at p = 6 (1728 × 216 × 2964 columns), 1.1
# ms alone on 94 BLAS threads, took up to 250 ms after an M2L loop, and the downward pass on 10⁶ clustered points
# 250–400 ms against 82–87 held (OpenBLAS on its 48 threads: 98–100, held 92–98).
function _passes_held(f::F, on::Bool=true) where {F}
    nb = on && Threads.nthreads() > 1 && !_in_threaded_loop() && _host_by_threads(:auto) ? _blas_hold() : 1
    try
        return f()
    finally
        _blas_release(nb)
    end
end

# BLAS's count of threads, asked once an operation: `@_blas_scope ex` runs `ex` with a cell for the count,
# which the first `_blas_threads()` in it fills and `_blas_set!` (the holds) keeps in step, shared by the tasks
# the operation starts and by the scopes inside it. libblastrampoline looks the libraries' threading functions
# up by name at every `BLAS.get_num_threads` (above): the decisions (`column_blocks`, `_mul_blocks!`, the
# pseudo-inverse's) and holds of an application of the host box code asked 6 to 23 times on `bench/volume`'s
# planned problems at tol 1e-3 and 1e-5 (on an M3 Max under Accelerate with the products by threads, `paper` at
# tol 1e-3 took 5.2 ms, against 3.1 asking once). Outside a scope, and on Julia 1.10 (no scoped values), every
# call asks BLAS. BLAS's count is global: an operation that holds while another runs on another task leaves the
# other's count stale, as without the cell it leaves the count the other restores wrong.
mutable struct _BlasCount
    @atomic n::Int                          # 0: not asked yet
end
@static if isdefined(Base, :ScopedValues)
    # outside a scope the sentinel (a lookup of a `Union{Nothing,_BlasCount}` allocates, one of a concrete type
    # outside a scope does not); a scope allocates, so none on one thread, where `_blas_threads`'s callers do not
    # ask (the holds ask as outside a scope), nor inside another, whose cell it shares
    const _NO_COUNT = _BlasCount(-1)
    const _BLAS_COUNT = Base.ScopedValues.ScopedValue{_BlasCount}(_NO_COUNT)
    @inline _blas_cell() = (c = _BLAS_COUNT[]; c === _NO_COUNT ? nothing : c)
    macro _blas_scope(ex)
        M = @__MODULE__
        return esc(quote
            if Threads.nthreads() == 1 || $M._blas_cell() !== nothing
                $ex
            else
                Base.ScopedValues.@with $M._BLAS_COUNT => $M._BlasCount(0) $ex
            end
        end)
    end
else
    _blas_cell() = nothing
    macro _blas_scope(ex)
        return esc(ex)
    end
end
function _blas_threads()
    c = _blas_cell()
    c === nothing && return BLAS.get_num_threads()
    n = @atomic c.n
    n > 0 && return n
    n = BLAS.get_num_threads()
    old, ok = @atomicreplace c.n 0 => n     # another task may have asked meanwhile
    return ok ? n : old
end
function _blas_set!(n::Int)
    BLAS.set_num_threads(n)
    c = _blas_cell()
    c === nothing || @atomic c.n = n
    return nothing
end

"""
    _thread_schedule() -> :teams, :static or :dynamic

The schedule of `@_threads` for the session: ThreadTeams' pool (`:teams`) unless
`ENV["FLEXIBLEFMM_THREADS"]` is `static` or `dynamic` (`Threads.@threads` with pinned or free
tasks) or `measure`: then measured on the first call (outside threaded loops), a loop of one
iteration a thread with pinned and with free tasks, the best of 7 each, pinned where it takes
less than half the time. A single thread: `:dynamic`. Read once (tests and benches set
`_THREAD_SCHEDULE`).
"""
function _thread_schedule()
    s = _THREAD_SCHEDULE[]
    s === :unset || return s
    e = get(ENV, "FLEXIBLEFMM_THREADS", "")
    s = Threads.nthreads() == 1 ? :dynamic : e == "static" ? :static : e == "dynamic" ? :dynamic : e != "measure" ? :teams :
        try
            _measure_schedule()
        catch err                           # another task's loop began meanwhile: measured later
            err isa ErrorException && occursin("cannot be used concurrently", err.msg) || rethrow()
            return :dynamic
        end
    _THREAD_SCHEDULE[] = s
    return s
end
const _THREAD_SCHEDULE = Ref(:unset)

# The cores the process may run on: on Linux the distinct cores (sets of hardware-thread
# siblings) among the CPUs of its affinity mask, so that a node with SMT or a job given part
# of one counts its own; elsewhere Sys.CPU_THREADS (Apple silicon has no SMT). The benches'
# per-core rates divide by it. Not a cap on the products' threads: on a 16-core Cascade Lake
# with SMT the box code took 1.27 to 1.37 times as long on 32 Julia threads as on 16, but 16
# product tasks on 32 unpinned threads were no faster (two tasks often share a core while
# another idles; the small stages took twice as long), so one Julia thread a core
# (`julia -t 16` there) is the remedy.
function _physical_cores()
    Sys.islinux() || return Sys.CPU_THREADS
    try
        allowed = Int[]
        for l in eachline("/proc/self/status")
            startswith(l, "Cpus_allowed_list:") || continue
            for part in split(strip(split(l, ':')[2]), ',')
                ab = parse.(Int, split(part, '-'))
                append!(allowed, ab[1]:ab[end])
            end
        end
        isempty(allowed) && return Sys.CPU_THREADS
        cores = Set{String}()
        for c in allowed
            push!(cores, strip(read("/sys/devices/system/cpu/cpu$c/topology/thread_siblings_list", String)))
        end
        return length(cores)
    catch
        return Sys.CPU_THREADS
    end
end
function _measure_schedule()
    n = Threads.nthreads()
    acc = zeros(n)
    pinned() = (Threads.@threads :static for i in 1:n; acc[i] += 1; end)
    free() = (Threads.@threads :dynamic for i in 1:n; acc[i] += 1; end)
    ts = fill(Inf, 2)
    for _ in 1:8, (k, f) in enumerate((pinned, free))
        t = time_ns(); f(); ts[k] = min(ts[k], (time_ns() - t) / 1e9)
    end
    return ts[1] < ts[2] / 2 ? :static : :dynamic
end

"""
    _offset_tuple(::Val{D}, ::Val{R}) -> NTuple{(2R+1)^D, SVector{D,Int}}

All lattice offsets in `(-R:R)^D`, coordinate 1 varying fastest.
"""
@inline function _offset_tuple(::Val{D}, ::Val{R}) where {D,R}
    B = 2R + 1
    return ntuple(i -> SVector{D,Int}(ntuple(d -> ((i - 1) ÷ B^(d - 1)) % B - R, Val(D))),
                  Val(B^D))
end

"""
    child_offsets(::Val{D}) -> NTuple{2^D, SVector{D,Int}}

Lattice offsets of the `2^D` children of a cell, in slot order. Slot `k` (1-based) has
bit pattern `k-1` with coordinate 1 as the least significant bit, so coordinate 1
varies fastest. (The Python code used coordinate 1 as the most significant bit.)
"""
@inline function child_offsets(::Val{D}) where {D}
    return ntuple(k -> SVector{D,Int}(ntuple(d -> ((k - 1) >> (d - 1)) & 1, Val(D))),
                  Val(1 << D))
end

"""
    child_slot(x, center) -> Int

Slot (1-based, consistent with `child_offsets`) of the child containing the point `x`
of a box with the given center. A coordinate strictly greater than the center's goes
to the upper child; equality goes to the lower child. The tree builder and the point
locator both use this function, so a point is always located in the box it was built
into.
"""
@inline function child_slot(x::SVector{D}, center::SVector{D}) where {D}
    k = 1
    @inbounds for d in 1:D
        k += (x[d] > center[d]) << (d - 1)
    end
    return k
end

"""
    colleague_offsets(::Val{D}) -> NTuple{3^D, SVector{D,Int}}

All lattice offsets in `(-1:1)^D`, coordinate 1 varying fastest. A node's colleague
list has one slot per offset; the self offset is slot `self_colleague_slot(Val(D))`.
"""
@inline colleague_offsets(::Val{D}) where {D} = _offset_tuple(Val(D), Val(1))
@inline self_colleague_slot(::Val{D}) where {D} = (3^D + 1) ÷ 2

"""
    m2l_table_offsets(::Val{D}) -> NTuple{7^D, SVector{D,Int}}
    m2l_table_index(off) -> Int

The full `(-3:3)^D` offset table (coordinate 1 fastest) and the linear index of an
offset in it. The far offsets (Chebyshev norm ≥ 2) are the relative positions, in
units of the box width, of the boxes in an interaction list.
"""
@inline m2l_table_offsets(::Val{D}) where {D} = _offset_tuple(Val(D), Val(3))
@inline function m2l_table_index(off::SVector{D,Int}) where {D}
    k = 1
    @inbounds for d in 1:D
        k += (off[d] + 3) * 7^(d - 1)
    end
    return k
end
@inline is_far_offset(off::SVector{D,Int}) where {D} = maximum(abs, off) >= 2

"""
    far_offsets(::Val{D}) -> Vector{SVector{D,Int}}

The `7^D - 3^D` far offsets, in table order. M2L operators are stored in this order.
"""
far_offsets(::Val{D}) where {D} = [o for o in m2l_table_offsets(Val(D)) if is_far_offset(o)]

"""
    far_index_table(::Val{D}) -> Vector{Int}

Length `7^D`; maps `m2l_table_index(off)` to the position of `off` in
`far_offsets(Val(D))`, or 0 for a near offset.
"""
function far_index_table(::Val{D}) where {D}
    table = zeros(Int, 7^D)
    n = 0
    for o in m2l_table_offsets(Val(D))
        if is_far_offset(o)
            n += 1
            table[m2l_table_index(o)] = n
        end
    end
    return table
end

"""
    level_width(W0, l)

Width of the boxes on level `l` (level 1 is the root box of width `W0`). Exact in
floating point, so equal keys always mean bitwise-equal widths.
"""
@inline level_width(W0::AbstractFloat, l::Integer) = ldexp(W0, 1 - l)

"""
    as_svectors(::Val{D}, X) -> AbstractVector{<:SVector{D}}

Accepts a vector of `SVector{D}` (returned as is) or a `D × N` matrix (copied).
"""
as_svectors(::Val{D}, X::AbstractVector{<:SVector{D}}) where {D} = X
function as_svectors(::Val{D}, X::AbstractMatrix{T}) where {D,T}
    size(X, 1) == D || throw(DimensionMismatch("expected a $D × N matrix, got $(size(X))"))
    return [SVector{D,T}(ntuple(d -> X[d, j], Val(D))) for j in axes(X, 2)]
end

"""
    point_dimension(X)

`D` for a vector of `SVector{D}` or a `D × N` matrix.
"""
point_dimension(::AbstractVector{<:SVector{D}}) where {D} = D
point_dimension(X::AbstractMatrix) = size(X, 1)

"""
    morton_key(cell, nbits) -> UInt64

Interleaved bits of the lattice coordinates (`nbits` each): sorting cells by it
puts spatial neighbours close together.
"""
function morton_key(cell::SVector{D,Int}, nbits::Int) where {D}
    key = UInt64(0)
    for b in 0:nbits-1, k in 1:D
        key |= UInt64((cell[k] >> b) & 1) << (D * b + k - 1)
    end
    return key
end
