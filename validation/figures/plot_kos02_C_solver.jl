# KOS02 model C (hydro, Q = 0.7, s0 = 25, q = 1, self-gravity) with different numerics, same
# input, noise and grid: PLM + HLLE (the tier-2 run), PLM + HLLC, PPMX + HLLE, WENO-Z + HLLE
# (whichever have reduced data).
# Top: log10(rho_max/rho00 - 1) against orbits (cf. KOS02 Fig. 4b, dotted curve). Bottom:
# log10(Sigma/Sigma0) at the times of KOS02 Fig. 10 (2.0, 2.9, 3.4 orbits), one row per run.
# Data: validation/run/kos02/tier2/reduced/{C,C_hllc,C_ppmx,C_wenoz}.npz (tier2_reduce.py).
# Run from validation/: julia figures/plot_kos02_C_solver.jl
using CairoMakie, NPZ, Printf
CairoMakie.activate!(type="png")
set_theme!(Theme(fontsize=13))

const HERE = @__DIR__
const DIR = joinpath(dirname(HERE), "run", "kos02", "tier2")
const SIG0 = 4.0
js = read(joinpath(DIR, "models.json"), String)
getnum(key) = parse(Float64, match(Regex("\"name\": \"C\"[^}]*\"$key\": ([0-9.]+)"), js)[1])
const TORB, RHO00, H = getnum("torb"), getnum("rho00"), getnum("H")

runs = [(r, l, c) for (r, l, c) in [("C", "PLM + HLLE", "#2a78d6"), ("C_hllc", "PLM + HLLC", "#eb6834"),
        ("C_ppmx", "PPMX + HLLE", "#2e9e5b"), ("C_wenoz", "WENO-Z + HLLE", "#8c4fb8")]
        if isfile(joinpath(DIR, "reduced", r * ".npz"))]
dat = Dict(r => npzread(joinpath(DIR, "reduced", r * ".npz")) for (r, _, _) in runs)

nr = length(runs)
fig = Figure(size=(1150, 300 + 330*nr))
ax = Axis(fig[1, 1:3], xlabel="orbits", ylabel=rich("log₁₀ (ρ", subscript("max"), " / ρ", subscript("00"), " − 1)"),
          title="KOS02 model C (hydro, Q = 0.7, s₀ = 25, q = 1, self-gravity): numerics, same input and noise")
for (r, lab, c) in runs
    d = dat[r]; t = d["t"] ./ TORB; y = log10.(max.(d["rhomax"] ./ RHO00 .- 1, 1e-3))
    lines!(ax, t, y, color=c, linewidth=2, label=lab)
end
vlines!(ax, [0.8, 3.0], color=(:gray40, 0.6), linestyle=:dash)
text!(ax, 0.82, 0.55, text="KOS02: first swing peak\n(≈ +0.1, 0.8 orbit)", fontsize=10, color=:gray30)
text!(ax, 3.02, 0.55, text="KOS02: runaway\nfrom ≈ 3 orbits", fontsize=10, color=:gray30)
xlims!(ax, 0, 4); ylims!(ax, -2, 1)
axislegend(ax, position=:lb, framevisible=false)
hm = nothing
for (row, (r, lab, _)) in enumerate(runs)
    d = dat[r]; t = d["t"] ./ TORB; ext = d["ext"] ./ H; S = d["sigma"]
    for (c, tt) in enumerate([2.0, 2.9, 3.4])
        i = argmin(abs.(t .- tt))
        img = log10.(max.(permutedims(S[i, :, :]) ./ SIG0, 1e-2))
        a = Axis(fig[row+1, c], aspect=DataAspect(), title=@sprintf("%s, t = %.2f orbits", lab, t[i]),
                 xlabel=row == nr ? "x / H" : "", ylabel=c == 1 ? "y / H" : "", titlesize=12)
        global hm = heatmap!(a, range(ext[1], ext[2], length=size(img, 1) + 1),
                             range(ext[3], ext[4], length=size(img, 2) + 1), img,
                             colormap=:cividis, colorrange=(-0.5, 1.5))
        text!(a, ext[1] + 0.4, ext[4] - 0.4, text=@sprintf("max %.3g Σ₀", maximum(S[i, :, :]) / SIG0),
              align=(:left, :top), color=:black, fontsize=11)
        c > 1 && hideydecorations!(a, grid=false, ticks=false)
        row < nr && hidexdecorations!(a, grid=false, ticks=false)
    end
end
Colorbar(fig[2:nr+1, 4], hm, label="log₁₀ Σ / Σ₀ (clipped at 1.5)")
rowsize!(fig.layout, 1, Relative(0.9/(nr + 2)))
out = joinpath(HERE, "kos02_C_solver.png")
save(out, fig, px_per_unit=2)
println("wrote ", out)
