# Measured 25 s (4 threads, load 6, after testutils); the path is covered in the main suite by test_volume_tables.jl, the set named below.
# The Laplace near tables at the higher orders; the main suite checks the same code at the lowest
# orders (test_volume_tables.jl: "near tables, order …", "3D near tables, order 4"). The Stokeslet's are in
# boxcode_tables_stokes.jl.
include(joinpath(@__DIR__, "definitions.jl"))
include_definitions(joinpath(@__DIR__, "..", "test_volume_tables.jl"))

@testset "extended: near tables, order $q, $nodes nodes" for (q, nodes) in
        ((4, :legendre), (8, :chebyshev), (12, :legendre), (12, :chebyshev))
    e = table_errors_2d(q, nodes)
    @test length(e.nt.reps) == 13
    @test e.constant < 2e-14      # measured 1.8e-15
    @test e.green < 2e-14         # measured 1.3e-15
    @test e.children < 6e-16      # measured 5.2e-17
    @test e.coarse < 5e-15        # measured 5.0e-16
    @test e.enlarged < 2e-15      # measured 2.0e-16
    @test e.own < 7e-15           # measured 6.4e-16
end

# order 6: everything, a table of every coarse class against its children's; order 8 (0.9 GB in full): the closed form,
# Green's identity and the enlarged rules
let nt3 = near_tables(Laplace3D(), Val(3), 3)
    global BOXCODE_COARSE3 = Tuple(findfirst(==(cl), nt3.class) for cl in findall(nt3.coarse))
end
@testset "extended: 3D near tables, order $q" for q in (6, 8)
    own = (1, 5, 12, 14, 27 + 3, 27 + 27 * 5 + 22, 27 + 27 * 7 + 1, 243 + 1, 243 + 27 * 3 + 15, 243 + 27 * 7 + 27)
    e = q == 6 ? table_errors_3d(q, BOXCODE_COARSE3, own, (14, 15, 27 + 15, 243 + 27 * 3 + 15)) :
        table_errors_3d(q, (), (), (14, 15, 27 + 15, 243 + 27 * 3 + 15); children=false)
    @test length(e.nt.reps) == 22
    @test e.constant < 8e-14      # measured 7.4e-15
    @test e.green < 2e-15         # measured 1.7e-16
    @test e.children < 1e-16      # measured 8.1e-18
    @test e.coarse < 4e-16        # measured 3.7e-17
    @test e.own < 1e-15           # measured 1.0e-16
    @test e.enlarged < 2e-15      # measured 1.2e-16
end
