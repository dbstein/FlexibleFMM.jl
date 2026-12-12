# An experiment: runs a script with every `Threads.@threads` loop's tasks pinned to the threads where the
# loop is not nested (SCHEDULE=static, as `:static`) or free (SCHEDULE=dynamic, as `:dynamic`), whatever
# the loop asks. Both split the iterations alike; free tasks cost 7–18 ms a loop at 95–96 threads on a Genoa
# node (bench/method_comparison/threads_overhead.jl).
# SCHEDULE=static julia -t 96 bench/method_comparison/threads_schedule.jl script.jl args...
const _SCHEDULE = Symbol(get(ENV, "SCHEDULE", "static"))
@eval Base.Threads function threading_run(fun, static)
    static = Main._SCHEDULE === :static && ccall(:jl_in_threaded_region, Cint, ()) == 0
    ccall(:jl_enter_threaded_region, Cvoid, ())
    n = threadpoolsize()
    tid_offset = threadpoolsize(:interactive)
    tasks = Vector{Task}(undef, n)
    try
        for i = 1:n
            t = Task(() -> fun(i))
            t.sticky = static
            if static
                ccall(:jl_set_task_tid, Cint, (Any, Cint), t, tid_offset + i-1)
            else
                _result = ccall(:jl_set_task_threadpoolid, Cint, (Any, Int8), t, _sym_to_tpid(:default))
                @assert _result == 1 "_result != 1"
            end
            tasks[i] = t
            schedule(t)
        end
        for i = 1:n
            Base._wait(tasks[i])
        end
    finally
        ccall(:jl_exit_threaded_region, Cvoid, ())
    end
    failed_tasks = filter!(istaskfailed, tasks)
    if !isempty(failed_tasks)
        throw(CompositeException(map(TaskFailedException, failed_tasks)))
    end
end
script = popfirst!(ARGS)
include(abspath(script))
