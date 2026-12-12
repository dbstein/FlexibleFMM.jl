# The cost of a threaded loop with little work, by schedule (Julia's `Threads.@threads`), and of a few spawned tasks.
using Printf
const acc = zeros(Threads.maxthreadid() * 8)
work(i) = (s = 0.0; for j in 1:2000; s += sin(i + j); end; acc[8 * Threads.threadid()] += s)
dyn(n) = (Threads.@threads :dynamic for i in 1:n; work(i); end)
sta(n) = (Threads.@threads :static for i in 1:n; work(i); end)
gre(n) = (Threads.@threads :greedy for i in 1:n; work(i); end)
function spawned(n)
    nt = min(n, Threads.nthreads())
    tasks = [Threads.@spawn(for i in c; work(i); end) for c in Iterators.partition(1:n, cld(n, nt))]
    foreach(wait, tasks)
end
best(fn, n) = (fn(n); minimum(@elapsed(fn(n)) for _ in 1:20))
@printf "Julia threads %d\n" Threads.nthreads()
for n in (4, 96, 1000)
    @printf "%5d iterations: dynamic %8.1f µs, static %8.1f µs, greedy %8.1f µs, spawned chunks %8.1f µs\n" n 1e6best(dyn, n) 1e6best(sta, n) 1e6best(gre, n) 1e6best(spawned, n)
end
