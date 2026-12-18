# Trial merge of upstream/main (2026-12-18) into fargo-amr-mhd

Trigger: J. Stone / R. Li e-mail "Particle module PR" (12-17/18). Rixin named the upstream
performance PRs #757, #775, #821 and the upstream multigrid PRs #776, #791.

Branch `trial/merge-upstream-1218` (worktree `~/athenak-worktrees/merge-upstream`), from
`fargo-amr-mhd` 7bc50bd0, `git merge --no-commit upstream/main` (a5ca9c2f). NOT committed.
Run directories (git-ignored): `validation/run/upstream_merge_1218/`.

## What was already in fargo-amr-mhd

fargo-amr-mhd branched from upstream on 08-10 (#779), so it already has #757 (split
recon/rsolver), #775 (rank-packed boundary buffers) and #776 (the multigrid solver our shear,
slab and quadratic level-jump code is built on). Missing: 21 upstream commits, of which these
matter for MHD+GI:

| PR | what | relevance |
|---|---|---|
| #821 | cell-parallel RKUpdate; par_for loops over rows on CPUs | speed, CPU and GPU; bit-identical |
| #791 | MG: ProlongateFCMG thread per slot, buffer init, receive-buffer fence, refinement at non-periodic faces, volume-weighted defect norm, edge/corner ghosts next to a coarser face | AMR speed + correctness; the norm CHANGES THE THRESHOLD |
| #816 | FOFC array allocation restored | we had the same fix (32d422e3) |
| #784, #786, #793 | MPI-IO / vtk output fixes | harmless |

The rest is GR / z4c / zoom (not used).

## Conflicts (3 files)

* `src/hydro/hydro.cpp`: FOFC allocation, same fix on both sides; took upstream's (adds
  `deep_copy(fofc, false)`).
* `src/multigrid/multigrid_driver.cpp` (`ApplyPhysicalBoundariesOctet`): kept both
  exclusions on the x1 faces: `!= shear_periodic` (ours) and `!is_mp(...)` (upstream).
* `src/multigrid/multigrid_bvals.cpp` (`ProlongateFCMG`): upstream's new layout (one team per
  MeshBlock, one thread per neighbour slot, then the new edge/corner pass) with OUR slot body
  (quadratic ghosts `mg_fc_interp`, parity-aware one-sided slopes d86c16ac); our loop
  `continue`s became lambda `return`s. Helpers: both sides kept (`FCQuadCoarseAtGhosts`,
  `FCQuadStencilStart`, `FCNeighborSlot`).

Note: upstream's linear coarse-face ghost still uses the half-weight one-sided slope at block
edges that d86c16ac fixed in ours; ours is kept.

## Tests (Mac, CPU, MPI, Kokkos serial; ref = fargo-amr-mhd 7bc50bd0 build-fft)

1. Hydro+SG, production input `gi_h0box.athinput` at 4 cells per H0 (128x128x32, 8^3 blocks,
   8 ranks), 200 cycles, fixed 6 V-cycles: hst files and the final restart BYTE-IDENTICAL.
2. MHD + ambipolar (overlay_ad.athinput, Am = 1, STS) restarted from 1, 150 cycles:
   BYTE-IDENTICAL (mhd.hst, user.hst, final rst).
3. Threshold mode (threshold = 2e-5 as in production), 100 cycles:
   * merge with threshold 2e-5 x sqrt(dV) = 2.5e-6: BYTE-IDENTICAL to ref;
   * merge with threshold 2e-5 unchanged: differs; final defect (old-norm units) geometric
     mean 3.3e-5 vs 3.7e-6, max 7.9e-5 vs 2.0e-5 (solves stop ~9x looser).
4. Timing, sequential, ref/new alternating, 2 repeats, 8 ranks, 100 cycles, results identical:

   | setup | ref (s) | new (s) | speed-up |
   |---|---|---|---|
   | ideal MHD | 46.2, 46.8 | 41.6, 40.6 | 1.11, 1.15 |
   | Am = 100 | 93.8, 92.8 | 84.7, 85.2 | 1.11, 1.09 |

5. Refined-mesh MG (validation/run/mg_fc_quadratic, converged V-cycle counts):
   interface-wave ladder MB8 (linear + quadratic, N 32-256) agrees to 7-9 digits; 3-D cube
   (lin + quad, N 32-128), shearing-wave SMR ladder (lin + quad, N 32-128, time0 0 / 0.37)
   and slab sheet (lin + quad) identical to all printed digits.
6. V-cycle contraction, cube N = 64, MB 8 (`defsum.py`): ref 0.188 (lin) / 0.193 (quad),
   floor at cycle 13; merge 0.165 / 0.169, floor at cycle 11 (upstream's edge/corner fix).

## Threshold conversion (needed on every restart with the merged code)

New norm = old norm x sqrt(dV) on a uniform mesh. For threshold = 2e-5 in the old norm:

| cells per H0 | dx | new threshold |
|---|---|---|
| 4 | 1/4 | 2.5e-6 |
| 8 | 1/8 | 8.84e-7 |
| 16 | 1/16 | 3.125e-7 |
| 32 | 1/32 | 1.105e-7 |

Restarts read the old value from the rst: pass `gravity/threshold=<new>` on the command line.
On AMR meshes the conversion is not exact (the weighted norm counts coarse cells more);
upstream's SMR tests needed the same V-cycles or one more.

## Not done

* No NAS/Horizon test: CPU speed-up on NAS (AMD) and GPU speed-up on Horizon (GB200, 8^3
  blocks: upstream measured 1.33x for MHD 16^3) are unmeasured.
* AMR runs with FARGO/MHD (swing_amr, swing_mhd) not rerun.
