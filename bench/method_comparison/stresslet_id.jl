# The 3D stresslet and pressures as the black box could carry them, checked against the package's fields:
#   stresslet: u_i = −(ν_k f_l + f_k ν_l) ∂_{s_k} G_il + 2c (f·ν) ∂_{t_i}(1/r)
#   stokeslet pressure: p = 2c f·∇_s(1/r);  stresslet pressure: p = −4c ν_k f_l ∂_{s_k}∂_{s_l}(1/r)
using FlexibleFMM, StaticArrays, ForwardDiff, LinearAlgebra
K = Stokeslet3D(); c = K.c
s = SVector(0.1, -0.2, 0.3); t = SVector(0.7, 0.4, -0.5); f = SVector(0.3, -1.1, 0.8); ν = SVector(-0.6, 0.2, 0.9)
G(s) = K(s, t)                                       # 3×3, target index first
J = ForwardDiff.jacobian(x -> vec(G(x)), s)          # ∂_{s_k} G_il at row (i,l), column k
dG(i, l, k) = J[(l - 1) * 3 + i, k]
lap(s, t) = 1 / norm(t - s)
gt = ForwardDiff.gradient(x -> lap(s, x), t)
u1 = [-sum((ν[k] * f[l] + f[k] * ν[l]) * dG(i, l, k) for k in 1:3, l in 1:3) for i in 1:3] + 2c * dot(f, ν) * gt
u0 = FlexibleFMM.source_field(K, s, t, Stresslet(f, ν))
gs = ForwardDiff.gradient(x -> lap(x, t), s)
Hs = ForwardDiff.hessian(x -> lap(x, t), s)
p_f = 2c * dot(f, gs); p_f0 = FlexibleFMM.target_field(K, s, t, f, Pressure())
p_s = -4c * dot(ν, Hs * f); p_s0 = FlexibleFMM.target_field(K, s, t, Stresslet(f, ν), Pressure())
println("stresslet velocity: ", norm(u1 - u0) / norm(u0))
println("stokeslet pressure: ", abs(p_f - p_f0) / abs(p_f0))
println("stresslet pressure: ", abs(p_s - p_s0) / abs(p_s0))
