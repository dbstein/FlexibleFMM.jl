# Measured 12 s (4 threads, load 7, after testutils); the path is covered in the main suite by test_volume_tables.jl, the set named below.
# The Stokeslet's near tables at the higher orders (2D at 8, 3D at 4), every table on its own; the main
# suite checks them at 4 in 2D and 3 in 3D (test_volume_tables.jl: "Stokeslet tables, …").
include(joinpath(@__DIR__, "definitions.jl"))
include_definitions(joinpath(@__DIR__, "..", "test_volume_tables.jl"))

# every table on its own, every coarse table against its children's, the self and a corner table under enlarged rules
@testset "extended: Stokeslet tables, D = $D, order $q" for (D, q, own, coarse, enlarged) in
        ((2, 8, (1, 2, 5, 6, 9, 10, 12, 20, 45, 46, 51, 63, 65, 81), (46, 51, 63, 81), (5, 1)),
         (3, 4, (1, 5, 12, 14, 27 + 3, 27 + 27 * 5 + 22, 27 + 27 * 7 + 1, 243 + 1, 243 + 27 * 3 + 15, 243 + 27 * 7 + 27),
          (243 + 1, 243 + 27 * 3 + 15), (14, 1)))
    e = stokeslet_table_errors(D, q, own, coarse, enlarged)
    @test e.nt.ncomp == D && e.nt.class == e.ntL.class
    @test e.constant < 4e-14      # measured 3.4e-15 (D = 3), 7.5e-16 (D = 2)
    @test e.trace < 4e-15         # measured 4.0e-16, 1.9e-16
    @test e.children < 4e-16      # measured 1.0e-17, 3.2e-17
    @test e.own < 2e-15           # measured 1.8e-16, 6.4e-17
    @test e.coarse < 2e-15        # measured 2.4e-17, 1.5e-16
    @test e.enlarged < 2e-15      # measured 2.0e-16, 6.2e-17
end
