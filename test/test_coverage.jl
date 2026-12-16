# Coverage: every (source terminal, target leaf) pair covered exactly once (check_coverage, tree_checks.jl).
using FlexibleFMM: Tree

rng = MersenneTwister(4)
@testset "coverage on $name" for (name, gen) in pairs(DISTRIBUTIONS)
    pts = gen(rng, 400)
    check_coverage(Tree(pts; ppl=4))
end
@testset "coverage, small ppl and many ghosts" begin
    check_coverage(Tree(mixed_points(rng, 800); ppl=3))
    check_coverage(Tree(uniform_points(rng, 12); ppl=12))
end
