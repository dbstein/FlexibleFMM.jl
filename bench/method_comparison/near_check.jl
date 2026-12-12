# The near field by threads against the per-piece path (BLAS threads) and the serial one: agreement and time.
include(joinpath(@__DIR__, "boxcode_stages_common.jl"))
for (name, tol, bc) in stage_cases(split(get(ENV, "CASES", "paper,two,flow"), ","))
    ws = BoxWorkspace(bc)
    U = bc.degree === nothing ? similar(bc.density) : ws.U
    _set_densities!(ws, bc, bc.density)
    fill!(U, 0); FlexibleFMM._near!(U, bc, ws; path=:blas); Ub = copy(U)
    fill!(U, 0); FlexibleFMM._near!(U, bc, ws; path=:threads); Ut = copy(U)
    fill!(U, 0); FlexibleFMM._near!(U, bc, ws; threaded=false); Us = copy(U)
    tb = minimum(@elapsed(FlexibleFMM._near!(U, bc, ws; path=:blas)) for _ in 1:5)
    tt = minimum(@elapsed(FlexibleFMM._near!(U, bc, ws; path=:threads)) for _ in 1:5)
    @printf("%-6s threads %d (%d target ranges, %d columns each) | threads vs blas: max diff %.2e (rel %.2e), identical %s; vs serial identical %s | blas %7.2f ms threads %7.2f ms\n",
            name, Threads.nthreads(), length(ws.tcols) - 1, ws.nbt, maximum(abs, Ut - Ub), maximum(abs, Ut - Ub) / maximum(abs, Ub),
            Ut == Ub, Ut == Us, 1e3tb, 1e3tt)
end
