# One-dimensional rules for the box code's near-field tables (docs/boxcode.md),
# all on [0, 1] and in Float64: the tables are built once per order.

# Gauss–Legendre on [0, 1]
function _gauss_legendre01(n::Int)
    t, w = _gauss_legendre(n)
    return (t .+ 1) ./ 2, w ./ 2
end

"""
    gauss_log01(n) -> (t, λ)

The `n`-point Gauss rule of the weight `-log(u)` on `[0, 1]`: `Σ λᵢ g(tᵢ) =
∫₀¹ (-log u) g(u) du` for polynomials `g` of degree `≤ 2n - 1`. The recurrence
coefficients come from the moments `1/(k+1)²` by the Chebyshev algorithm in exact
rational arithmetic (in floating point it loses a digit per two points); the nodes
are the eigenvalues of the Jacobi matrix, polished by Newton steps on the
orthonormal recurrence, and the weights the reciprocals of `Σ_k p_k(tᵢ)²`.
"""
function gauss_log01(n::Int)
    n >= 1 || throw(ArgumentError("n must be positive"))
    m = [1 // big(k + 1)^2 for k in 0:2n-1]
    # monic recurrence π_{k+1} = (x - α_k) π_k - β_k π_{k-1}; σ_k[l+1] = ∫ π_k u^l (-log u) du
    α = Vector{Rational{BigInt}}(undef, n)
    β = Vector{Rational{BigInt}}(undef, n)
    σm = zeros(Rational{BigInt}, 2n)
    σ0 = copy(m)
    α[1] = m[2] / m[1]
    β[1] = m[1]
    for k in 1:n-1
        σ = zeros(Rational{BigInt}, 2n)
        for l in k:2n-k-1
            σ[l+1] = σ0[l+2] - α[k] * σ0[l+1] - β[k] * σm[l+1]
        end
        α[k+1] = σ[k+2] / σ[k+1] - σ0[k+1] / σ0[k]
        β[k+1] = σ[k+1] / σ0[k]
        σm, σ0 = σ0, σ
    end
    a = Float64.(α)
    b = sqrt.(Float64.(β))                 # b[1] = sqrt(μ₀), b[k+1] the off-diagonal between k and k+1
    t = n == 1 ? copy(a) : eigvals(SymTridiagonal(a, b[2:n]))
    λ = similar(t)
    # orthonormal p_0 = 1/b[1], b[k+1]·p_k = (x - a[k])·p_{k-1} - b[k]·p_{k-2}; the last step is left
    # unnormalised (same zeros): returns it, its derivative and Σ_{k<n} p_k²
    function pn(x)
        pm, p = 0.0, 1 / b[1]
        dm, d = 0.0, 0.0
        s = p^2
        for k in 1:n
            bk = k < n ? b[k+1] : 1.0
            bm = k > 1 ? b[k] : 0.0
            pk = ((x - a[k]) * p - bm * pm) / bk
            dk = (p + (x - a[k]) * d - bm * dm) / bk
            pm, p = p, pk
            dm, d = d, dk
            k < n && (s += p^2)
        end
        return p, d, s
    end
    for i in 1:n
        x = t[i]
        for _ in 1:3
            p, d, _ = pn(x)
            x -= p / d
        end
        t[i] = x
        λ[i] = 1 / pn(x)[3]
    end
    return t, λ
end

"""
    graded_panels(ratio) -> Vector{Tuple{Float64,Float64}}

Panels of `[0, 1]` for an integrand analytic except near `±i·ratio`: dyadic towards
0 down to a first panel no longer than `ratio`, so that every panel is at least its
own length away from the singularities (one panel if `ratio ≥ 1`).
"""
function graded_panels(ratio::Float64)
    ratio > 0 || throw(ArgumentError("ratio must be positive"))
    ratio >= 1 && return [(0.0, 1.0)]
    m = ceil(Int, log2(1 / ratio))
    ps = [(0.0, ldexp(1.0, -m))]
    for j in m:-1:1
        push!(ps, (ldexp(1.0, -j), ldexp(1.0, 1 - j)))
    end
    return ps
end
