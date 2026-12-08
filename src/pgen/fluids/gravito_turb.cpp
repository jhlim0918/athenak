//========================================================================================
// AthenaK astrophysical fluid dynamics code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file gravito_turb.cpp
//! \brief 3D stratified, self-gravitating, cooling shearing box: the gravito-turbulence
//! setup of Shi & Chiang (2014), ApJ 789, 34 (SC14).
//!
//! Initial condition (SC14 sec. 2.3): vertical hydrostatic equilibrium of a polytrope
//! P = K*rho^gamma under linearized vertical tidal gravity and its own self-gravity,
//!     (1/rho) dP/dz = -Omega^2 z - 4 pi G int_0^z rho dz',
//! integrated from the midplane (rho0 = 1) with K = cs0^2/(gamma*rho0^(gamma-1)).
//! SC14's fiducial constants (code units rho0 = H = Omega = 1, Toomre Q0 = 1,
//! gamma = 5/3): cs0 = 2.126, K = 2.712, G = 0.3384 (four_pi_G = 4.2523).  Where the
//! profile falls below dfloor_ic the density is set to that floor (cold halo).
//! Random cell-to-cell velocity perturbations up to pert_amp*cs0 are seeded for
//! |z| < pert_zmax (deterministic integer-hash RNG: rank- and decomposition-
//! independent).
//!
//! Physics configuration expected from the input file:
//!   <shearing_box> qshear = 1.5, omega0 = 1, stratified = true
//!   <hydro_srcterms> self_gravity = true, beta_cooling = true (bcool_beta = beta)
//!   <gravity> solver = multigrid, mg_bc = slab  (or solver = fft, vert_bc = open)
//!   <mesh> ix3_bc/ox3_bc = outflow;  <hydro> dfloor for the evolution floor
//!
//! User history (volume integrals; ratios formed in post-processing):
//!   0: mass       total mass in box
//!   1: rho_cs     int rho*cs dV            (-> <cs>_rho = h1/h0; Q = h1/h0*Omega/
//!                                              (pi G h0/(Lx*Ly)), SC14 eq. 16)
//!   2: rho_wgrv   int rho*(gx*gy/4piG) dV   \  density-weighted stresses:
//!   3: rho_wrey   int rho*(rho*vx*dvy) dV   /  alpha = (h2+h3)/h4  (SC14 eq. 19)
//!   4: rho_prs    int rho*P dV
//!   5: wgrv       int gx*gy/4piG dV         \  volume-weighted stresses:
//!   6: wrey       int rho*vx*dvy dV         /  alpha' = (2/3)(h5+h6)/h7 (eq. 20;
//!                                              h7 = gamma*int P absorbs the 1/gamma)
//!   7: rho_cs2    int rho*cs^2 dV
//!   8: rho_dv2    int rho*dv^2 dV           (-> rms dv = sqrt(h8/h0), dv includes
//!                                              vx, dvy, vz;  SC14 eq. 18)
//!   9: eint       int P/(gamma-1) dV        (thermal energy; cooling balance checks)
//!
//! Adaptive refinement (<amr_criterionN> method = user): a Jeans-number criterion,
//!   nJ = lambda_J/dx = 2 pi cs/(dx sqrt(4 pi G rho)),  cs^2 = gamma P/rho (local),
//! minimized over the cells of a MeshBlock that pass a density gate rho > amr_rho_min.
//! The block refines when min nJ < amr_njeans and derefines when min nJ >
//! amr_njeans*amr_njeans_deref (or when no cell passes the gate).  Because dx halves
//! per level the criterion is graded: each level is entered at 4x the density of the
//! one below at fixed cs.  The gate is needed because halo cells on the pressure floor
//! have cs ~ 1e-3 and nJ < 1 at rho ~ 1e-4; amr_cs_min bounds cs from below inside the
//! gate for the same reason (isolated floored cells in dense gas).  <problem>
//! parameters: amr_njeans (16), amr_njeans_deref (2.5, must exceed 2), amr_rho_min
//! (Roche density 9 Omega^2/(4 pi G)), amr_cs_min (0), amr_tstart (0: no flags are
//! raised before this time, so one input serves a cold start and a saturated start).
//! Two additions for following a fragment (all off by default):
//!  * amr_rho_hold > 0: a block whose gas exceeds this density is refined until it is
//!    amr_hold_level levels above the root and is never derefined below that.  The Jeans
//!    criterion still decides any deeper levels.  A bound clump heats as it contracts
//!    (c_s ~ 3 -> 10 at 4 cells/H, beta = 3), which keeps its nJ near the derefinement
//!    threshold; the hold keeps it from flickering out of refinement.
//!  * amr_buffer = true: the criterion (and the hold) is evaluated over the block's
//!    ghost zones too, so refinement reaches nghost cells beyond the flagged gas
//!    (2 nghost cells at the new level).  The multigrid force error at a level jump
//!    moves a clump within ~8 cells of it (sg_clump interface test, 2026-10-08).
//!
//! Mass renormalization (<problem> mass_renorm = true; Booth & Clarke 2019, MNRAS 483,
//! 3718, sec. 2): the outflow z boundaries drain the box (the SC14 runs here lose 24% of
//! their mass by t = 300 at 4 cells/H, 40-48% by t ~ 180 at 8), so over long runs Sigma
//! falls and Q rises.  Once per step, after the LAST RK stage's update (as a user
//! source term), the conserved variables of every active cell are multiplied by one
//! global factor f = M_target/M, which restores the total mass while keeping the
//! per-unit-mass quantities (velocity, specific energy, so the temperature) unchanged.
//! A correction at an earlier stage is partly averaged away by the later stages'
//! weighting with the start-of-step state (at stage 1 of rk2 it has to be twice the
//! loss), so only the last stage gives corrections that sum to the net mass the box
//! lost or gained.  M_target is
//! <problem>/mass_renorm_target; if it is absent it is the mass at the start of the run
//! (t = 0 or the restart time) and is written back into the parameters, so the restart
//! files carry it.  An extra history column dm_renorm holds the mass injected since the
//! previous history row (the boundary loss, plus whatever the density floor adds).
//! Particles are not rescaled: with dust the dust-to-gas ratio drifts down as gas is
//! added.  With MHD the magnetic field is not rescaled either (the net flux is a
//! conserved parameter of the box): density, momenta, scalars and the non-magnetic part
//! of the total energy are.
//! <problem>/mass_renorm_mode chooses WHERE the mass goes back (2026-11-23):
//!   multiplicative (default)  the global factor above: drho proportional to rho, so the
//!                 corona and wind get their share
//!   gaussian      Tsung et al. 2025 (MNRAS 542, 790, sec. 2): drho = A exp(-z^2/h^2) in
//!                 every cell, A fixed so that the total mass is M_target again, with
//!                 h = <problem>/mass_renorm_h (default cs0/omega0, their H "defined by
//!                 the mid-plane cs0" = 2.126 in SC14 units).  The added mass carries the
//!                 cell's velocity and specific internal energy (the latter from the
//!                 primitives: E - KE - B^2/2 is inaccurate in the low-beta corona; scalars
//!                 keep their concentration), so only the placement differs from the
//!                 multiplicative mode.  If the box has GAINED mass (M > M_target, e.g.
//!                 floor mass early on), the excess is removed with the multiplicative
//!                 factor (a Gaussian removal could empty low-density midplane cells).
//! Dense gas in the multiplicative mode (2026-12-07): with <problem>/mass_renorm_rho_dense
//! = rho_d > 0 the mass in cells with rho > rho_d is measured each step, and history
//! column dm_renorm_dense (the last column) holds the mass the renormalization added to
//! those cells since the previous row.  With <problem>/mass_renorm_skip_dense = true they
//! are left out of the rescaling: only the cells with rho <= rho_d are multiplied, by
//! f = (M_target - M_dense)/(M - M_dense), so the total is restored without feeding
//! fragments (dm_renorm_dense is then 0).  The cell test uses the density at the moment
//! of the renormalization, for the sum and the rescaling alike.  Gaussian mode: refused.
//!
//! MHD (an <mhd> block instead of <hydro>; source terms in <mhd_srcterms>; 2026-10-22):
//! the same disc threaded by a field set by <problem>/b_config,
//!   none          B = 0
//!   vertical      Bz = B0 [1 + bz_sin_amp sin(2 pi x/Lx)]: net vertical flux B0 Lx Ly
//!                 (<problem>/bz_sin_amp, default 0 = uniform; Tsung et al. 2025,
//!                 MNRAS 542, 790, eq. 10, use 0.5 after Salvesen et al. 2016: the
//!                 x-dependence of the Alfven speed keeps a box-filling MRI channel from
//!                 forming)
//!   vertical_znf  Bz = B0 sin(2 pi x/Lx): zero net flux
//!   toroidal_znf  By = B0 sin(2 pi b_nz z/Lz): zero-net-flux toroidal seed, b_nz whole
//!                 wavelengths over the box height (<problem>/b_nz, default 1; the seed of
//!                 Riols & Latter 2018, MNRAS 474, 2212, added to saturated hydro GI)
//! with B0 from the midplane plasma beta <problem>/plasma_beta = 2 P0/B0^2 (P0 = K rho0^gamma,
//! Heaviside-Lorentz units, magnetic pressure B^2/2).  The field does not enter the
//! hydrostatic profile (it is uniform in z).  The tenuous halo makes the Alfven speed,
//! and so the time step, run away once field reaches it: <problem>/va_max > 0 is an
//! Alfven-speed ceiling, imposed as a density floor rho >= B^2/va_max^2 after every stage
//! (velocity and temperature kept, so momentum and internal energy scale with the added
//! mass; the field is untouched).  The mass it adds is history column dm_vafloor (per
//! interval, summed over ranks).  MHD history columns: rho_wmax = int rho*(-Bx*By) dV,
//! Temperature ceiling (<problem>/temp_ceil > 0, hydro or MHD): after every stage the
//! internal energy of each active cell is capped at P/rho <= temp_ceil * P0/rho0 (the
//! initial midplane value, cs0^2/gamma), removing the excess (history column de_tceil,
//! per interval, summed over ranks).  Tsung et al. (2025) use 100 T0.  A cell emptied to
//! the Alfven floor otherwise keeps its temperature and can reach cs ~ 300 (the net-flux
//! run that died at t ~ 108, 2026-11-09).  The cap acts in the user source term, before
//! the stage's orbital-advection remap and CT update, so dumps can sit slightly above it
//! (1.52 for a 1.5 T0 ceiling in a 16H test; 2.0 during the cold-start transient).
//! wmax = int -Bx*By dV (Maxwell stress, add to wgrv + wrey for alpha'), emag = int B^2/2 dV,
//! babs = int |B| dV and divb = int |div B| dx dV (div B from the face fields, dx = the
//! cell's smallest width): divb/babs is the mean relative divergence, round-off under CT.
//! Hydro -> MHD restart (2026-11-09): restart a saturated HYDRO run with an overlay that
//! has an <mhd> block with restart_from_hydro = true (rsolver = hlld etc.; unset <mhd> and
//! <mhd_srcterms> keys are taken from the restart's <hydro> and <hydro_srcterms>, which
//! are then dropped, main.cpp), and output variables mhd_*: the hydro conserved
//! variables become the MHD ones, and the b_config field is added with its energy here.
//! The flag is cleared after the conversion, so later restarts are plain MHD restarts.
//! Net-flux ramp (MHD, <problem>/bz_ramp_beta > 0; 2026-11-20): a uniform vertical field
//! that grows linearly from 0 at t = bz_ramp_t0 to B_r = sqrt(2 P0/bz_ramp_beta) at
//! t = bz_ramp_t1, on top of the b_config field (Bai & Stone 2013, ApJ 767, 30: zero-net-
//! flux turbulence first, then the net flux added in proportion to dt, which avoids the
//! box-filling channel flow of a net flux switched on at once).  Once per cycle (last
//! stage) every face Bz gets B_r [f(t+dt) - f(t)], f = clip((t-t0)/(t1-t0), 0, 1); a
//! uniform increment is divergence-free and the increments telescope, so the net flux is
//! B_r Lx Ly after t1 to round-off (restarts included).  It is added to both registers
//! b0 and b1 before this stage's CT, whose b = gam0*b + gam1*b1 + curl E then carries it
//! whole (gam0 + gam1 = 1; rk4 is refused).  The gas keeps its pressure: the total energy
//! gets Bz*dB + dB^2/2, Bz the cell-centred field of the last primitive recovery (exact in
//! a laminar disc, lagged by one stage otherwise).  History column bz_ramp = B_r f(t).

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "coordinates/cell_locations.hpp"
#include "mesh/mesh.hpp"
#include "mesh/mesh_refinement.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "gravity/gravity.hpp"
#include "gravity/mg_gravity.hpp"
#include "shearing_box/shearing_box.hpp"
#include "srcterms/srcterms.hpp"
#include "particles/particles.hpp"
#include "dust/dust.hpp"
#include "pgen/pgen.hpp"

// User-defined history function
void GravitoTurbHistory(HistoryData *pdata, Mesh *pm);
// User-defined refinement criterion (Jeans number with a density gate)
void GravitoTurbRefinement(MeshBlockPack *pmbp);
// User source terms: Alfven-speed floor (va_max) and mass renormalization (mass_renorm)
void GravitoTurbUserSrcs(Mesh *pm, const Real bdt);
void GravitoTurbAlfvenFloor(Mesh *pm);
void GravitoTurbTempCeiling(Mesh *pm);
void GravitoTurbRenormalizeMass(Mesh *pm);
void GravitoTurbRampNetFlux(Mesh *pm);
// MHD: the <problem>/b_config field and its energy (t = 0, or a hydro -> MHD restart)
void GravitoTurbSetField(ParameterInput *pin, MeshBlockPack *pmbp);

namespace {
struct GravitoTurbVariables {
  Real qshear, omega0, four_pi_G, gamma;
  Real lx, ly;
  bool orbital_advection;
  Real amr_njeans, amr_njeans_deref, amr_rho_min, amr_cs_min, amr_tstart;
  Real amr_rho_hold;  // hold blocks above this density at >= amr_hold_level (0: off)
  int amr_hold_level;
  bool amr_buffer;    // evaluate the criterion over the ghost zones as well
  bool mass_renorm;
  Real mass_target;   // total gas mass the renormalization restores
  Real dm_renorm;     // mass injected since the last history row (same on every rank)
  int renorm_cycle;   // cycle of the current renormalization count
  int renorm_calls;   // source-term calls so far in that cycle (one per stage)
  bool renorm_gauss;  // mass_renorm_mode = gaussian: drho ~ exp(-z^2/renorm_h^2)
  Real renorm_h;      // width of the Gaussian injection profile
  Real renorm_rho_dense;   // density above which gas counts as dense (0: no split)
  bool renorm_skip_dense;  // leave the dense gas out of the rescaling
  Real dm_renorm_dense;    // mass added to dense gas since the last history row (global)
  int nstages;       // explicit stages of <time>/integrator (as in driver.cpp)
  bool mhd;           // the gas is an <mhd> fluid
  Real va_max;        // Alfven-speed ceiling (MHD; 0: off)
  Real dm_vafloor;    // mass the Alfven floor added since the last history row (this rank)
  Real temp_ceil;     // temperature ceiling in units of the initial midplane T (0: off)
  Real prho_max;      // the ceiling as P/rho = temp_ceil*cs0^2/gamma
  Real de_tceil;      // internal energy removed by the ceiling since the last row (rank)
  bool bz_ramp;       // net-flux ramp on (MHD, bz_ramp_beta > 0)
  Real bz_ramp_b;     // the field the ramp reaches, sqrt(2 P0/bz_ramp_beta)
  Real bz_ramp_t0, bz_ramp_t1;
};
GravitoTurbVariables gt_var;

// deterministic integer hash -> uniform Real in [-1, 1): splitmix64 finalizer
KOKKOS_INLINE_FUNCTION
Real HashNoise(int64_t gk, int64_t gj, int64_t gi, int64_t c, int64_t seed) {
  uint64_t x = static_cast<uint64_t>(seed);
  x += 0x9e3779b97f4a7c15ULL*static_cast<uint64_t>(gk + 1);
  x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
  x += 0x9e3779b97f4a7c15ULL*static_cast<uint64_t>(gj + 1);
  x ^= x >> 27; x *= 0x94d049bb133111ebULL;
  x += 0x9e3779b97f4a7c15ULL*static_cast<uint64_t>(gi + 1);
  x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
  x += 0x9e3779b97f4a7c15ULL*static_cast<uint64_t>(c + 1);
  x ^= x >> 27; x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return 2.0*(static_cast<Real>(x >> 11)/9007199254740992.0) - 1.0;  // 53-bit mantissa
}

// the gas arrays, of whichever fluid exists (<hydro> or <mhd>)
DvceArray5D<Real> &GasU0(MeshBlockPack *pmbp) {
  return (pmbp->pmhd != nullptr) ? pmbp->pmhd->u0 : pmbp->phydro->u0;
}
DvceArray5D<Real> &GasW0(MeshBlockPack *pmbp) {
  return (pmbp->pmhd != nullptr) ? pmbp->pmhd->w0 : pmbp->phydro->w0;
}

// total gas mass in the active cells of all MeshBlocks on all ranks; with rho_above > 0
// only the cells denser than rho_above are counted
Real TotalGasMass(MeshBlockPack *pmbp, const Real rho_above = 0.0) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  int is = indcs.is, js = indcs.js, ks = indcs.ks;
  int ni = indcs.nx1, nj = indcs.nx2, nk = indcs.nx3;
  int nmkji = pmbp->nmb_thispack*nk*nj*ni;
  auto &size = pmbp->pmb->mb_size;
  auto &u0 = GasU0(pmbp);
  Real mgas = 0.0;
  Kokkos::parallel_reduce("gt_mgas", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(int idx, Real &lsum) {
    int i = is + (idx % ni);
    int j = js + ((idx/ni) % nj);
    int k = ks + ((idx/(ni*nj)) % nk);
    int m = idx/(ni*nj*nk);
    Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
    Real den = u0(m,IDN,k,j,i);
    if (rho_above <= 0.0 || den > rho_above) lsum += den*vol;
  }, Kokkos::Sum<Real>(mgas));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &mgas, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
  return mgas;
}
} // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::GravitoTurb()
//! \brief sets up the SC14 stratified self-gravitating cooling shearing box

void ProblemGenerator::GravitoTurb(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  const bool is_mhd = (pmbp->pmhd != nullptr);
  if (!is_mhd && pmbp->phydro == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "gravito_turb requires a <hydro> or an <mhd> block" << std::endl;
    exit(EXIT_FAILURE);
  }
  if (is_mhd && pmbp->ppart != nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "gravito_turb: dust particles are hydro-only" << std::endl;
    exit(EXIT_FAILURE);
  }
  auto *psbox = is_mhd ? pmbp->pmhd->psbox_u : pmbp->phydro->psbox_u;
  EOS_Data &eos = is_mhd ? pmbp->pmhd->peos->eos_data : pmbp->phydro->peos->eos_data;
  if (psbox == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "gravito_turb requires a <shearing_box> block in the input file"
              << std::endl;
    exit(EXIT_FAILURE);
  }
  if (!psbox->is_stratified) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "gravito_turb requires <shearing_box> stratified = true" << std::endl;
    exit(EXIT_FAILURE);
  }
  if (pmbp->pgrav == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "gravito_turb requires a <gravity> block in the input file" << std::endl;
    exit(EXIT_FAILURE);
  }

  // gravitational constant (same duplicated-setter pattern as the other gravity pgens)
  Real four_pi_G = pin->GetOrAddReal("gravity", "four_pi_G", 4.25231);
  pmbp->pgrav->four_pi_G = four_pi_G;
  if (pmbp->pgrav->pmgd != nullptr) {
    pmbp->pgrav->pmgd->SetFourPiG(four_pi_G);
  }

  auto &msize = pmy_mesh_->mesh_size;
  gt_var.qshear = psbox->qshear;
  gt_var.omega0 = psbox->omega0;
  gt_var.four_pi_G = four_pi_G;
  gt_var.gamma = eos.gamma;
  gt_var.lx = msize.x1max - msize.x1min;
  gt_var.ly = msize.x2max - msize.x2min;
  gt_var.orbital_advection = psbox->orbital_advection;
  gt_var.mhd = is_mhd;
  gt_var.va_max = pin->GetOrAddReal("problem", "va_max", 0.0);
  gt_var.dm_vafloor = 0.0;
  gt_var.temp_ceil = pin->GetOrAddReal("problem", "temp_ceil", 0.0);
  Real cs0_ceil = pin->GetOrAddReal("problem", "cs0", 2.12625);
  gt_var.prho_max = gt_var.temp_ceil*SQR(cs0_ceil)/eos.gamma;   // P0/rho0 = cs0^2/gamma
  gt_var.de_tceil = 0.0;
  if (gt_var.temp_ceil > 0.0 && !eos.is_ideal) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "gravito_turb: <problem>/temp_ceil needs an ideal-gas EOS" << std::endl;
    exit(EXIT_FAILURE);
  }
  user_hist_func = GravitoTurbHistory;

  // Jeans-number refinement criterion (used by <amr_criterionN> method = user)
  gt_var.amr_njeans = pin->GetOrAddReal("problem", "amr_njeans", 16.0);
  gt_var.amr_njeans_deref = pin->GetOrAddReal("problem", "amr_njeans_deref", 2.5);
  gt_var.amr_rho_min = pin->GetOrAddReal("problem", "amr_rho_min",
      9.0*SQR(gt_var.omega0)/four_pi_G);
  gt_var.amr_cs_min = pin->GetOrAddReal("problem", "amr_cs_min", 0.0);
  gt_var.amr_tstart = pin->GetOrAddReal("problem", "amr_tstart", 0.0);
  gt_var.amr_rho_hold = pin->GetOrAddReal("problem", "amr_rho_hold", 0.0);
  gt_var.amr_hold_level = pin->GetOrAddInteger("problem", "amr_hold_level", 3);
  gt_var.amr_buffer = pin->GetOrAddBoolean("problem", "amr_buffer", false);
  if (gt_var.amr_njeans_deref <= 2.0) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<problem>/amr_njeans_deref must exceed 2: derefining halves the Jeans "
              << "number, so a smaller factor makes blocks flip every interval"
              << std::endl;
    exit(EXIT_FAILURE);
  }
  user_ref_func = GravitoTurbRefinement;

  // mass renormalization (see the file header); the target is set below, once u0 holds
  // the initial condition or the restart data
  gt_var.mass_renorm = pin->GetOrAddBoolean("problem", "mass_renorm", false);
  gt_var.dm_renorm = 0.0;
  gt_var.renorm_cycle = -1;
  gt_var.renorm_calls = 0;
  {
    std::string mode = pin->GetOrAddString("problem", "mass_renorm_mode",
                                           "multiplicative");
    if (mode != "multiplicative" && mode != "gaussian") {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl
                << "<problem>/mass_renorm_mode = " << mode << " (use multiplicative or "
                << "gaussian)" << std::endl;
      exit(EXIT_FAILURE);
    }
    gt_var.renorm_gauss = (mode == "gaussian");
    Real cs0_h = pin->GetOrAddReal("problem", "cs0", 2.12625);
    gt_var.renorm_h = pin->GetOrAddReal("problem", "mass_renorm_h",
                                        cs0_h/gt_var.omega0);
    if (gt_var.mass_renorm && gt_var.renorm_gauss && global_variable::my_rank == 0) {
      std::cout << "gravito_turb: mass renormalization adds drho ~ exp(-z^2/h^2), h = "
                << gt_var.renorm_h << std::endl;
    }
    // dense gas in the multiplicative mode (see the file header)
    gt_var.renorm_rho_dense = pin->GetOrAddReal("problem", "mass_renorm_rho_dense", 0.0);
    gt_var.renorm_skip_dense = pin->GetOrAddBoolean("problem", "mass_renorm_skip_dense",
                                                    false);
    gt_var.dm_renorm_dense = 0.0;
    if (gt_var.mass_renorm &&
        ((gt_var.renorm_skip_dense && gt_var.renorm_rho_dense <= 0.0) ||
         (gt_var.renorm_rho_dense > 0.0 && gt_var.renorm_gauss))) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<problem>/mass_renorm_skip_dense needs "
                << "mass_renorm_rho_dense > 0, and both need mass_renorm_mode = "
                << "multiplicative" << std::endl;
      exit(EXIT_FAILURE);
    }
    if (gt_var.mass_renorm && gt_var.renorm_rho_dense > 0.0 &&
        global_variable::my_rank == 0) {
      std::cout << "gravito_turb: mass renormalization "
                << (gt_var.renorm_skip_dense ? "leaves out" : "measures what it adds to")
                << " gas at rho > " << gt_var.renorm_rho_dense << std::endl;
    }
  }
  // net-flux ramp (see the file header); B_r from P0 = K rho0^gamma as in SetField
  Real ramp_beta = pin->GetOrAddReal("problem", "bz_ramp_beta", 0.0);
  gt_var.bz_ramp = (ramp_beta > 0.0);
  gt_var.bz_ramp_t0 = pin->GetOrAddReal("problem", "bz_ramp_t0", 0.0);
  gt_var.bz_ramp_t1 = pin->GetOrAddReal("problem", "bz_ramp_t1", 0.0);
  gt_var.bz_ramp_b = 0.0;
  if (gt_var.bz_ramp) {
    if (!is_mhd || gt_var.bz_ramp_t1 <= gt_var.bz_ramp_t0) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
                << "gravito_turb: <problem>/bz_ramp_beta needs an <mhd> block and "
                << "bz_ramp_t1 > bz_ramp_t0" << std::endl;
      exit(EXIT_FAILURE);
    }
    Real rho0_r = pin->GetOrAddReal("problem", "rho0", 1.0);
    Real cs0_r = pin->GetOrAddReal("problem", "cs0", 2.12625);
    Real p0_r = SQR(cs0_r)*rho0_r/eos.gamma;   // K rho0^gamma with K = cs0^2/(gamma rho0^(gamma-1))
    gt_var.bz_ramp_b = std::sqrt(2.0*p0_r/ramp_beta);
    if (global_variable::my_rank == 0) {
      std::cout << "gravito_turb MHD: net-flux ramp Bz 0 -> " << gt_var.bz_ramp_b
                << " (plasma beta " << ramp_beta << ") over t = " << gt_var.bz_ramp_t0
                << " -> " << gt_var.bz_ramp_t1 << std::endl;
    }
  }

  if (gt_var.mass_renorm || (is_mhd && gt_var.va_max > 0.0) || gt_var.temp_ceil > 0.0 ||
      gt_var.bz_ramp) {
    user_srcs = true;
    user_srcs_func = GravitoTurbUserSrcs;
  }
  if (gt_var.mass_renorm || gt_var.bz_ramp) {
    // the source term is called once per stage; renormalize / ramp on the last one
    std::string integ = pin->GetString("time", "integrator");
    if (gt_var.bz_ramp && integ == "rk4") {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "bz_ramp: rk4's last stage has gam0 + gam1 != 1 (third "
                << "register); use rk2/rk3/imex" << std::endl;
      exit(EXIT_FAILURE);
    }
    if (integ == "rk1") {
      gt_var.nstages = 1;
    } else if (integ == "rk2" || integ == "imex2") {
      gt_var.nstages = 2;
    } else if (integ == "rk3" || integ == "imex2+" || integ == "imex3") {
      gt_var.nstages = 3;
    } else if (integ == "rk4") {
      gt_var.nstages = 4;
    } else {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "mass_renorm: unknown number of stages for <time>/"
                << "integrator = " << integ << std::endl;
      exit(EXIT_FAILURE);
    }
  }
  auto set_mass_target = [&]() {
    if (!gt_var.mass_renorm) return;
    Real target = pin->GetOrAddReal("problem", "mass_renorm_target", 0.0);
    if (target <= 0.0) {
      target = TotalGasMass(pmbp);
      pin->SetReal("problem", "mass_renorm_target", target);
    }
    gt_var.mass_target = target;
    if (global_variable::my_rank == 0) {
      std::cout << "gravito_turb: mass renormalization to M = " << target << std::endl;
    }
  };

  // two-stage dust runs (Baehr, Zhu & Yang 2022 style): a gas-only run to saturation,
  // then a restart with <particles>/<dust> blocks and restart_insert = true, which
  // inserts the particles into the saturated state here
  if (restart) {
    // a saturated hydro run restarted as MHD (<mhd>/restart_from_hydro, see main.cpp):
    // the restart data carry no field, so thread the gas with the <problem>/b_config one
    if (is_mhd && pin->GetOrAddBoolean("mhd", "restart_from_hydro", false)) {
      GravitoTurbSetField(pin, pmbp);
    }
    set_mass_target();
    if (pmbp->ppart != nullptr &&
        pin->GetOrAddBoolean("particles", "restart_insert", false)) {
      GravitoTurbInsertDust(pin, true);
    }
    return;
  }
  // ... or, for a pilot, <particles>/insert_at_t0 puts them into the LAMINAR initial
  // state instead.  That is not the two-stage experiment: the grains settle on
  // 1/(Omega*St) while gravito-turbulence takes tens of orbits to appear, so the layer
  // collapses to a thickness the turbulence never set, and then rides out the first
  // gravitational-instability burst, which overshoots the saturated state.  Read such a
  // run as a shakedown of the coupled stack, not as a measurement of H_d or of the
  // clumping.  The insertion itself happens at the END of this function, once the gas
  // initial condition it reads has been built.

  // problem parameters (defaults = SC14 fiducial constants)
  Real rho0 = pin->GetOrAddReal("problem", "rho0", 1.0);
  Real cs0 = pin->GetOrAddReal("problem", "cs0", 2.12625);
  Real dfloor_ic = pin->GetOrAddReal("problem", "dfloor_ic", 1.0e-4);
  Real pert_amp = pin->GetOrAddReal("problem", "pert_amp", 0.1);
  Real pert_zmax = pin->GetOrAddReal("problem", "pert_zmax", 2.0);
  int pert_seed = pin->GetOrAddInteger("problem", "pert_seed", 1);

  Real gamma = eos.gamma;
  Real gm1 = gamma - 1.0;
  if (!eos.is_ideal) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "gravito_turb requires an ideal-gas EOS" << std::endl;
    exit(EXIT_FAILURE);
  }
  Real omega0 = gt_var.omega0;
  Real kpoly = cs0*cs0/(gamma*std::pow(rho0, gm1));

  // ---- integrate the vertical hydrostatic equilibrium (SC14 eq. 9) -------------------
  // d(rho)/dz = -rho*(Omega^2 z + 4 pi G mcol) / (gamma*K*rho^(gamma-1)),
  // d(mcol)/dz = rho, from rho(0) = rho0 on a fine table; RK2 (midpoint) is ample.
  Real zmax = std::max(std::abs(msize.x3min), std::abs(msize.x3max));
  const int nfine = 1 << 15;
  Real hfine = zmax/static_cast<Real>(nfine);
  std::vector<Real> rho_tab(nfine + 1);
  {
    Real rho = rho0, mcol = 0.0;
    Real rfloor = dfloor_ic*rho0;
    rho_tab[0] = rho;
    auto drho = [&](Real z, Real r, Real mc) {
      return -r*(SQR(omega0)*z + four_pi_G*mc)/(gamma*kpoly*std::pow(r, gm1));
    };
    for (int l = 0; l < nfine; ++l) {
      Real z = l*hfine;
      if (rho <= rfloor) {
        rho_tab[l+1] = rfloor;
        continue;
      }
      // midpoint step
      Real k1r = drho(z, rho, mcol);
      Real k1m = rho;
      Real rmid = std::max(rho + 0.5*hfine*k1r, rfloor);
      Real mmid = mcol + 0.5*hfine*k1m;
      Real k2r = drho(z + 0.5*hfine, rmid, mmid);
      Real k2m = rmid;
      rho = std::max(rho + hfine*k2r, rfloor);
      mcol = mcol + hfine*k2m;
      rho_tab[l+1] = rho;
    }
  }
  DvceArray1D<Real> d_rho_tab("gt_rhotab", nfine + 1);
  {
    auto h_tab = Kokkos::create_mirror_view(d_rho_tab);
    for (int l = 0; l <= nfine; ++l) h_tab(l) = rho_tab[l];
    Kokkos::deep_copy(d_rho_tab, h_tab);
  }
  if (global_variable::my_rank == 0) {
    // effective half-thickness h_eff = (1/2) int rho/rho0 dz (SC14 eq. 11 analogue in
    // code units; SC14's H = h*H_sg = 1 by construction for the fiducial constants)
    Real halfint = 0.0;
    for (int l = 0; l < nfine; ++l) {
      halfint += 0.5*(rho_tab[l] + rho_tab[l+1])*hfine;
    }
    std::cout << "gravito_turb IC: cs0 = " << cs0 << ", K = " << kpoly
              << ", four_pi_G = " << four_pi_G << std::endl
              << "gravito_turb IC: half-thickness (1/rho0) int_0^zmax rho dz = "
              << halfint/rho0 << " (SC14 fiducial: ~1)" << std::endl;
  }

  // ---- fill the grid -----------------------------------------------------------------
  bool orb_adv = gt_var.orbital_advection;
  Real qsh = gt_var.qshear;
  auto &indcs = pmy_mesh_->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  auto &size = pmbp->pmb->mb_size;
  auto &u0 = GasU0(pmbp);
  Real dx1m = gt_var.lx/static_cast<Real>(pmy_mesh_->mesh_indcs.nx1);
  Real dx2m = gt_var.ly/static_cast<Real>(pmy_mesh_->mesh_indcs.nx2);
  Real dx3m = (msize.x3max - msize.x3min)/static_cast<Real>(pmy_mesh_->mesh_indcs.nx3);
  Real x1min_m = msize.x1min, x2min_m = msize.x2min, x3min_m = msize.x3min;
  Real vpert = pert_amp*cs0;
  int64_t seed = pert_seed;

  par_for("gt_init", DevExeSpace(), 0, (pmbp->nmb_thispack-1), ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real &x1min = size.d_view(m).x1min, &x1max = size.d_view(m).x1max;
    Real &x2min = size.d_view(m).x2min, &x2max = size.d_view(m).x2max;
    Real &x3min = size.d_view(m).x3min, &x3max = size.d_view(m).x3max;
    Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);
    Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);
    Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

    // interpolate the equilibrium table at |z|
    Real az = fabs(x3v);
    Real rl = az/hfine;
    int l = static_cast<int>(rl);
    l = (l > nfine-1) ? nfine-1 : l;
    Real wgt = rl - static_cast<Real>(l);
    Real den = (1.0-wgt)*d_rho_tab(l) + wgt*d_rho_tab(l+1);
    Real prs = kpoly*pow(den, gamma);

    // deterministic random velocity perturbations for |z| < pert_zmax (global
    // root-grid cell indices make this decomposition-independent)
    Real vx = 0.0, vy = 0.0, vz = 0.0;
    if (az < pert_zmax) {
      int64_t gi = static_cast<int64_t>((x1v - x1min_m)/dx1m);
      int64_t gj = static_cast<int64_t>((x2v - x2min_m)/dx2m);
      int64_t gk = static_cast<int64_t>((x3v - x3min_m)/dx3m);
      vx = vpert*HashNoise(gk, gj, gi, 0, seed);
      vy = vpert*HashNoise(gk, gj, gi, 1, seed);
      vz = vpert*HashNoise(gk, gj, gi, 2, seed);
    }
    // non-FARGO frame carries the background shear flow
    if (!orb_adv) vy += -qsh*omega0*x1v;

    u0(m,IDN,k,j,i) = den;
    u0(m,IM1,k,j,i) = den*vx;
    u0(m,IM2,k,j,i) = den*vy;
    u0(m,IM3,k,j,i) = den*vz;
    u0(m,IEN,k,j,i) = prs/gm1 + 0.5*den*(SQR(vx) + SQR(vy) + SQR(vz));
  });

  // ---- magnetic field (MHD) ------------------------------------------------------------
  if (is_mhd) GravitoTurbSetField(pin, pmbp);
  set_mass_target();

  // pilot runs: the particles go into the laminar state just built (see above)
  if (pmbp->ppart != nullptr &&
      pin->GetOrAddBoolean("particles", "insert_at_t0", false)) {
    GravitoTurbInsertDust(pin, false);
  }

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void ProblemGenerator::GravitoTurbInsertDust()
//! \brief Inserts the dust particles into a restarted (saturated) gravito-turbulent gas
//! state: <particles>/ppc particles per cell in total, spread uniformly in (x,y) and as
//! a Gaussian of width <problem>/dust_hz in z (Baehr et al. 2022: the initial gas
//! width), at rest in the shearing frame.  The <dust>/nspecies species (stopping times
//! <dust>/taus_s) are interleaved round-robin within every block, so each gets the same
//! number of particles and the same spatial distribution; species s carries the dust-to-
//! gas ratio <problem>/dust_Z_s (default: <problem>/dust_Z split evenly), its particles
//! having equal masses summing to dust_Z_s times the gas mass in the box.  Per-block
//! counts (rounded to a multiple of nspecies) follow the Gaussian mass in each block's
//! z range, so the placement is deterministic and decomposition-independent (hash of the
//! global block id and the particle's index in the block, <problem>/dust_seed).

void ProblemGenerator::GravitoTurbInsertDust(ParameterInput *pin, bool from_restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->pdust == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "inserting dust needs a <dust> block" << std::endl;
    exit(EXIT_FAILURE);
  }
  // On a restart a non-zero count means the dump already carries its particles and this
  // would double them.  On a fresh start it means nothing: the particles are allocated
  // from <particles>/ppc before the generator runs, and this function replaces that
  // placeholder state wholesale -- it reallocates prtcl_rdata/idata and sets every
  // count below.
  if (from_restart && pmy_mesh_->nprtcl_total != 0) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "inserting dust into a restart that already carries particles; set "
              << "particles/restart_insert = false to continue such a run" << std::endl;
    exit(EXIT_FAILURE);
  }
  particles::Particles *ppar = pmbp->ppart;
  auto &msize = pmy_mesh_->mesh_size;
  auto &indcs = pmy_mesh_->mb_indcs;
  int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nmb = pmbp->nmb_thispack;
  auto &size = pmbp->pmb->mb_size;

  Real ppc = pin->GetOrAddReal("particles", "ppc", 1.0);
  int nsp = pmbp->pdust->nspecies;
  Real dust_Z = pin->GetOrAddReal("problem", "dust_Z", 0.01);
  std::vector<Real> zs(nsp);
  for (int s=0; s<nsp; ++s) {
    zs[s] = pin->GetOrAddReal("problem", "dust_Z_" + std::to_string(s+1), dust_Z/nsp);
  }
  Real cs0 = pin->GetOrAddReal("problem", "cs0", 2.12625);
  Real dust_hz = pin->GetOrAddReal("problem", "dust_hz", cs0/gt_var.omega0);
  int64_t dust_seed = pin->GetOrAddInteger("problem", "dust_seed", 7);
  Real ncells_tot = static_cast<Real>(pmy_mesh_->mesh_indcs.nx1)
                   *static_cast<Real>(pmy_mesh_->mesh_indcs.nx2)
                   *static_cast<Real>(pmy_mesh_->mesh_indcs.nx3);
  Real n_target = ppc*ncells_tot;

  // gas mass in the box (active cells)
  auto &u0 = pmbp->phydro->u0;
  int ni = ie-is+1, nj = je-js+1, nk = ke-ks+1;
  int nmkji = nmb*nk*nj*ni;
  Real mgas = 0.0;
  Kokkos::parallel_reduce("gt_dust_mgas", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(int idx, Real &lsum) {
    int i = is + (idx % ni);
    int j = js + ((idx/ni) % nj);
    int k = ks + ((idx/(ni*nj)) % nk);
    int m = idx/(ni*nj*nk);
    Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
    lsum += u0(m,IDN,k,j,i)*vol;
  }, Kokkos::Sum<Real>(mgas));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &mgas, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif

  // radial pressure-gradient mimic: a constant a_x on the gas (<hydro_srcterms>/
  // const_accel, dir 1) is balanced by the uniform azimuthal offset v_y = -a_x/(2 Omega)
  // (the NSH gas velocity).  Apply it to the restarted gas here, so switching the force
  // on at stage 2 does not launch the undamped box-wide epicycle of amplitude eta v_K.
  // <problem>/gas_vy_shift = auto (default) or a number (0 = no shift).
  Real vy_auto = 0.0;
  auto *psrc = pmbp->phydro->psrc;
  if (psrc != nullptr && psrc->const_accel && psrc->const_accel_dir == 1) {
    vy_auto = -psrc->const_accel_val/(2.0*gt_var.omega0);
  }
  std::string vy_str = pin->GetOrAddString("problem", "gas_vy_shift", "auto");
  Real vy_shift = (vy_str.compare("auto") == 0) ? vy_auto : std::stod(vy_str);
  if (vy_shift != 0.0) {
    int ng = indcs.ng;
    bool is_ideal = pmbp->phydro->peos->eos_data.is_ideal;
    par_for("gt_dust_vyshift", DevExeSpace(), 0, nmb-1, 0, indcs.nx3+2*ng-1,
            0, indcs.nx2+2*ng-1, 0, indcs.nx1+2*ng-1,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      Real den = u0(m,IDN,k,j,i);
      Real my = u0(m,IM2,k,j,i);
      u0(m,IM2,k,j,i) = my + den*vy_shift;
      if (is_ideal) u0(m,IEN,k,j,i) += my*vy_shift + 0.5*den*vy_shift*vy_shift;
    });
    if (global_variable::my_rank == 0) {
      std::cout << "gravito_turb: gas azimuthal velocity shifted by " << vy_shift
                << " (pressure-gradient equilibrium)" << std::endl;
    }
  }

  // per-block counts: (x,y) area fraction times the Gaussian mass in the block's z range
  Real area_box = gt_var.lx*gt_var.ly;
  Real s2 = dust_hz*std::sqrt(2.0);
  Real znorm = 0.5*(std::erf(msize.x3max/s2) - std::erf(msize.x3min/s2));
  std::vector<int> off(nmb + 1, 0);
  for (int m=0; m<nmb; ++m) {
    Real area = (size.h_view(m).x1max - size.h_view(m).x1min)
               *(size.h_view(m).x2max - size.h_view(m).x2min);
    Real zfrac = 0.5*(std::erf(size.h_view(m).x3max/s2)
                      - std::erf(size.h_view(m).x3min/s2))/znorm;
    int n_m = nsp*static_cast<int>(std::floor(n_target*(area/area_box)*zfrac/nsp + 0.5));
    off[m+1] = off[m] + n_m;
  }
  int npart = off[nmb];
  int64_t ntot = npart;
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &ntot, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
  // ntot/nsp particles per species; species s has mass zs[s]*mgas in total
  DualArray1D<Real> mps("gt_dust_mp", nsp);
  for (int s=0; s<nsp; ++s) {
    mps.h_view(s) = zs[s]*mgas*static_cast<Real>(nsp)
                    /static_cast<Real>(std::max<int64_t>(ntot, 1));
  }
  mps.modify_host();
  mps.sync_device();

  ppar->nprtcl_thispack = npart;
  Kokkos::realloc(ppar->prtcl_rdata, ppar->nrdata, std::max(npart, 1));
  Kokkos::realloc(ppar->prtcl_idata, ppar->nidata, std::max(npart, 1));
  DvceArray1D<int> d_off("gt_dust_off", nmb + 1);
  {
    auto h_off = Kokkos::create_mirror_view(d_off);
    for (int m=0; m<=nmb; ++m) h_off(m) = off[m];
    Kokkos::deep_copy(d_off, h_off);
  }
  auto &pr = ppar->prtcl_rdata;
  auto &pi = ppar->prtcl_idata;
  auto gids = pmbp->gids;
  auto &taus_ = pmbp->pdust->taus;
  Real hz = dust_hz;
  int64_t seed = dust_seed;
  par_for("gt_dust_insert", DevExeSpace(), 0, (npart-1), KOKKOS_LAMBDA(const int p) {
    // owning block by binary search over the offsets
    int lo = 0, hi = nmb - 1;
    while (lo < hi) {
      int mid = (lo + hi + 1)/2;
      if (d_off(mid) <= p) {lo = mid;} else {hi = mid - 1;}
    }
    int m = lo;
    int64_t q = p - d_off(m);
    int64_t gid = gids + m;
    Real ux = 0.5*(HashNoise(gid, q, 0, 0, seed) + 1.0);
    Real uy = 0.5*(HashNoise(gid, q, 1, 0, seed) + 1.0);
    Real x1min = size.d_view(m).x1min, x1max = size.d_view(m).x1max;
    Real x2min = size.d_view(m).x2min, x2max = size.d_view(m).x2max;
    Real x3min = size.d_view(m).x3min, x3max = size.d_view(m).x3max;
    pr(IPX,p) = x1min + ux*(x1max - x1min);
    pr(IPY,p) = x2min + uy*(x2max - x2min);
    // Gaussian z truncated to the block: Box-Muller from hashed uniforms, rejection
    Real z = 0.5*(x3min + x3max);
    for (int trial=0; trial<64; ++trial) {
      Real u1 = 0.5*(HashNoise(gid, q, 2, trial, seed) + 1.0);
      Real u2 = 0.5*(HashNoise(gid, q, 3, trial, seed) + 1.0);
      u1 = fmax(u1, 1.0e-300);
      Real zt = hz*sqrt(-2.0*log(u1))*cos(6.283185307179586*u2);
      if (zt >= x3min && zt < x3max) {z = zt; break;}
    }
    pr(IPZ,p) = z;
    int sp = static_cast<int>(q % nsp);
    pi(PGID,p) = static_cast<int>(gid);
    pi(PSP,p) = sp;
    pr(IPTS,p) = taus_.d_view(sp);
    pr(IPM,p) = mps.d_view(sp);
    pr(IPVX,p) = 0.0; pr(IPVY,p) = 0.0; pr(IPVZ,p) = 0.0;
    pr(IPRX,p) = 0.0; pr(IPRY,p) = 0.0; pr(IPRZ,p) = 0.0;
  });

  // Mesh bookkeeping and tags
  Mesh *pm = pmy_mesh_;
  pm->nprtcl_thisrank = npart;
#if MPI_PARALLEL_ENABLED
  MPI_Allgather(&(pm->nprtcl_thisrank), 1, MPI_INT, pm->nprtcl_eachrank, 1, MPI_INT,
                MPI_COMM_WORLD);
#else
  pm->nprtcl_eachrank[0] = npart;
#endif
  pm->nprtcl_total = 0;
  for (int r=0; r<global_variable::nranks; ++r) {
    pm->nprtcl_total += pm->nprtcl_eachrank[r];
  }
  ppar->CreateParticleTags(pin);
  if (global_variable::my_rank == 0) {
    std::cout << "gravito_turb: inserted " << pm->nprtcl_total << " dust particles "
              << "(target " << static_cast<int64_t>(n_target) << ") in " << nsp
              << " species, gas mass " << mgas << ", Gaussian h_z = " << dust_hz
              << std::endl;
    for (int s=0; s<nsp; ++s) {
      std::cout << "gravito_turb:   species " << s+1 << ": stopping time "
                << taus_.h_view(s) << ", Z = " << zs[s] << ", "
                << pm->nprtcl_total/nsp << " particles of mass " << mps.h_view(s)
                << std::endl;
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn void GravitoTurbSetField()
//! \brief MHD: sets the face fields to the <problem>/b_config field (B0 from the midplane
//! plasma beta, P0 = K rho0^gamma) and adds its energy B^2/2 to u0.  Called on the initial
//! condition and when a saturated hydro run is restarted as MHD (<mhd>/restart_from_hydro,
//! where u0 holds the hydro state and the fields start at zero).  Active cells only; the
//! ghost zones are filled by the first boundary exchange.

void GravitoTurbSetField(ParameterInput *pin, MeshBlockPack *pmbp) {
  std::string b_config = pin->GetOrAddString("problem", "b_config", "vertical");
  Real plasma_beta = pin->GetOrAddReal("problem", "plasma_beta", 1.0e3);
  int bcfg;
  if (b_config == "none") {
    bcfg = 0;
  } else if (b_config == "vertical") {
    bcfg = 1;
  } else if (b_config == "vertical_znf") {
    bcfg = 2;
  } else if (b_config == "toroidal_znf") {
    bcfg = 3;
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "gravito_turb: unknown <problem>/b_config = " << b_config
              << " (none | vertical | vertical_znf | toroidal_znf)" << std::endl;
    exit(EXIT_FAILURE);
  }
  Real rho0 = pin->GetOrAddReal("problem", "rho0", 1.0);
  Real cs0 = pin->GetOrAddReal("problem", "cs0", 2.12625);
  Real gamma = gt_var.gamma;
  Real kpoly = cs0*cs0/(gamma*std::pow(rho0, gamma - 1.0));
  Real p0 = kpoly*std::pow(rho0, gamma);
  Real b0amp = (bcfg == 0) ? 0.0 : std::sqrt(2.0*p0/plasma_beta);
  Real kx = 2.0*M_PI/gt_var.lx;
  // vertical: optional sinusoidal part of the net-flux field (Tsung et al. 2025, eq. 10)
  Real bz_sin = (bcfg == 1) ? pin->GetOrAddReal("problem", "bz_sin_amp", 0.0) : 0.0;
  // toroidal_znf: b_nz whole wavelengths over the box height (zero net flux)
  auto &msize = pmbp->pmesh->mesh_size;
  int b_nz = (bcfg == 3) ? pin->GetOrAddInteger("problem", "b_nz", 1) : 1;
  Real kz = 2.0*M_PI*b_nz/(msize.x3max - msize.x3min);
  if (global_variable::my_rank == 0) {
    std::cout << "gravito_turb MHD: b_config = " << b_config << ", plasma_beta = "
              << plasma_beta << ", B0 = " << b0amp << ", midplane v_A = "
              << b0amp/std::sqrt(rho0) << ", va_max = " << gt_var.va_max;
    if (bcfg == 3) std::cout << ", b_nz = " << b_nz;
    if (bcfg == 1 && bz_sin != 0.0) std::cout << ", bz_sin_amp = " << bz_sin;
    std::cout << std::endl;
  }
  auto &indcs = pmbp->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nx1 = indcs.nx1, nx3 = indcs.nx3;
  auto &size = pmbp->pmb->mb_size;
  auto &u0 = pmbp->pmhd->u0;
  auto &b0 = pmbp->pmhd->b0;
  par_for("gt_binit", DevExeSpace(), 0, (pmbp->nmb_thispack-1), ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real &x1min = size.d_view(m).x1min, &x1max = size.d_view(m).x1max;
    Real x1v = CellCenterX(i-is, nx1, x1min, x1max);
    Real bz = (bcfg == 2) ? b0amp*sin(kx*x1v) : b0amp*(1.0 + bz_sin*sin(kx*x1v));
    Real by = 0.0;
    if (bcfg == 3) {  // By(z) only: divergence-free on the y faces
      Real &x3min = size.d_view(m).x3min, &x3max = size.d_view(m).x3max;
      by = b0amp*sin(kz*CellCenterX(k-ks, nx3, x3min, x3max));
      bz = 0.0;
    }
    b0.x1f(m,k,j,i) = 0.0;
    b0.x2f(m,k,j,i) = by;
    b0.x3f(m,k,j,i) = bz;
    if (i == ie) b0.x1f(m,k,j,ie+1) = 0.0;
    if (j == je) b0.x2f(m,k,je+1,i) = by;
    if (k == ke) b0.x3f(m,ke+1,j,i) = bz;
    u0(m,IEN,k,j,i) += 0.5*(SQR(by) + SQR(bz));
  });
}

//----------------------------------------------------------------------------------------
//! \fn GravitoTurbHistory()
//! \brief SC14 diagnostics: mass, Toomre-Q ingredients, density- and volume-weighted
//! stresses (eqs. 19-20), rms velocity fluctuations, thermal energy

void GravitoTurbHistory(HistoryData *pdata, Mesh *pm) {
  auto &size = pm->pmb_pack->pmb->mb_size;
  int &nhist_ = pdata->nhist;
  auto gv = gt_var;

  pdata->nhist = 10;
  pdata->label[0] = "mass";
  pdata->label[1] = "rho_cs";
  pdata->label[2] = "rho_wgrv";
  pdata->label[3] = "rho_wrey";
  pdata->label[4] = "rho_prs";
  pdata->label[5] = "wgrv";
  pdata->label[6] = "wrey";
  pdata->label[7] = "rho_cs2";
  pdata->label[8] = "rho_dv2";
  pdata->label[9] = "eint";
  // dust track (Phase 4d): the particles' mass, momenta (shear-relative), kinetic energy,
  // Reynolds stress and the mass removed through the vertical faces
  dust::DustGasDrag *pdust = pm->pmb_pack->pdust;
  const bool has_dust = (pdust != nullptr);
  if (has_dust) {
    pdata->nhist = 17;
    pdata->label[10] = "d_mass";
    pdata->label[11] = "d_px";
    pdata->label[12] = "d_py";
    pdata->label[13] = "d_pz";
    pdata->label[14] = "d_ke";
    pdata->label[15] = "d_wrey";
    pdata->label[16] = "d_escaped";
  }
  const bool mhd = gv.mhd;
  const int nmag = pdata->nhist;    // MHD columns, after the dust columns
  if (mhd) {
    pdata->label[nmag] = "rho_wmax";
    pdata->label[nmag+1] = "wmax";
    pdata->label[nmag+2] = "emag";
    pdata->label[nmag+3] = "babs";
    pdata->label[nmag+4] = "divb";
    pdata->nhist += 5;
  }
  const int ndm = pdata->nhist;     // dm_renorm column
  if (gv.mass_renorm) {
    pdata->label[ndm] = "dm_renorm";
    pdata->nhist += 1;
  }
  const int nvf = pdata->nhist;     // dm_vafloor column
  const bool vafloor = mhd && (gv.va_max > 0.0);
  if (vafloor) {
    pdata->label[nvf] = "dm_vafloor";
    pdata->nhist += 1;
  }
  const int ntc = pdata->nhist;     // de_tceil column
  const bool tceil = (gv.temp_ceil > 0.0);
  if (tceil) {
    pdata->label[ntc] = "de_tceil";
    pdata->nhist += 1;
  }
  const int nbr = pdata->nhist;     // bz_ramp column
  if (gv.bz_ramp) {
    pdata->label[nbr] = "bz_ramp";
    pdata->nhist += 1;
  }
  const int ndd = pdata->nhist;     // dm_renorm_dense column (last, so the others keep
  const bool rdense = gv.mass_renorm && (gv.renorm_rho_dense > 0.0);   // their places)
  if (rdense) {
    pdata->label[ndd] = "dm_renorm_dense";
    pdata->nhist += 1;
  }

  auto &indcs = pm->pmb_pack->pmesh->mb_indcs;
  int is = indcs.is, nx1 = indcs.nx1;
  int js = indcs.js, nx2 = indcs.nx2;
  int ks = indcs.ks, nx3 = indcs.nx3;
  const int nmkji = (pm->pmb_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji = nx2*nx1;
  auto &w0_ = GasW0(pm->pmb_pack);
  DvceArray5D<Real> bcc_;
  DvceArray4D<Real> bx1f_, bx2f_, bx3f_;
  if (mhd) {
    bcc_ = pm->pmb_pack->pmhd->bcc0;
    bx1f_ = pm->pmb_pack->pmhd->b0.x1f;
    bx2f_ = pm->pmb_pack->pmhd->b0.x2f;
    bx3f_ = pm->pmb_pack->pmhd->b0.x3f;
  }
  auto &phi_ = pm->pmb_pack->pgrav->phi;
  Real gamma = gv.gamma;
  Real gm1 = gamma - 1.0;
  Real ifpg = 1.0/gv.four_pi_G;
  Real qom = gv.qshear*gv.omega0;
  bool orb_adv = gv.orbital_advection;
  array_sum::GlobalSum sum_this_mb;

  Kokkos::parallel_reduce("GTurbHist", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, array_sum::GlobalSum &mb_sum) {
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;
    Real dx1 = size.d_view(m).dx1;
    Real dx2 = size.d_view(m).dx2;
    Real dx3 = size.d_view(m).dx3;
    Real vol = dx1*dx2*dx3;
    Real &x1min = size.d_view(m).x1min, &x1max = size.d_view(m).x1max;
    Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);

    Real den = w0_(m,IDN,k,j,i);
    Real prs = gm1*w0_(m,IEN,k,j,i);
    Real cs = sqrt(gamma*prs/den);
    Real vx = w0_(m,IVX,k,j,i);
    Real vz = w0_(m,IVZ,k,j,i);
    // non-Keplerian azimuthal velocity: the FARGO frame carries it directly
    Real dvy = orb_adv ? w0_(m,IVY,k,j,i) : w0_(m,IVY,k,j,i) + qom*x1v;

    // local self-gravitational acceleration from the potential
    Real gx = -(phi_(m,0,k,j,i+1) - phi_(m,0,k,j,i-1))/(2.0*dx1);
    Real gy = -(phi_(m,0,k,j+1,i) - phi_(m,0,k,j-1,i))/(2.0*dx2);

    Real wgrv = gx*gy*ifpg;
    Real wrey = den*vx*dvy;
    Real dv2 = SQR(vx) + SQR(dvy) + SQR(vz);

    array_sum::GlobalSum hvars;
    hvars.the_array[0] = vol*den;
    hvars.the_array[1] = vol*den*cs;
    hvars.the_array[2] = vol*den*wgrv;
    hvars.the_array[3] = vol*den*wrey;
    hvars.the_array[4] = vol*den*prs;
    hvars.the_array[5] = vol*wgrv;
    hvars.the_array[6] = vol*wrey;
    hvars.the_array[7] = vol*den*cs*cs;
    hvars.the_array[8] = vol*den*dv2;
    hvars.the_array[9] = vol*prs/gm1;
    for (int n=10; n<NHISTORY_VARIABLES; ++n) {
      hvars.the_array[n] = 0.0;
    }
    if (mhd) {
      Real bx = bcc_(m,IBX,k,j,i), by = bcc_(m,IBY,k,j,i), bz = bcc_(m,IBZ,k,j,i);
      hvars.the_array[nmag] = -vol*den*bx*by;
      hvars.the_array[nmag+1] = -vol*bx*by;
      hvars.the_array[nmag+2] = 0.5*vol*(bx*bx + by*by + bz*bz);
      hvars.the_array[nmag+3] = vol*sqrt(bx*bx + by*by + bz*bz);
      Real divb = (bx1f_(m,k,j,i+1) - bx1f_(m,k,j,i))/dx1 +
                  (bx2f_(m,k,j+1,i) - bx2f_(m,k,j,i))/dx2 +
                  (bx3f_(m,k+1,j,i) - bx3f_(m,k,j,i))/dx3;
      hvars.the_array[nmag+4] = vol*fabs(divb)*fmin(dx1, fmin(dx2, dx3));
    }
    mb_sum += hvars;
  }, Kokkos::Sum<array_sum::GlobalSum>(sum_this_mb));
  Kokkos::fence();

  for (int n=0; n<pdata->nhist; ++n) {
    pdata->hdata[n] = sum_this_mb.the_array[n];
  }
  for (int n=pdata->nhist; n<NHISTORY_VARIABLES; ++n) {
    pdata->hdata[n] = 0.0;
  }
  if (has_dust) {
    particles::Particles *ppar = pm->pmb_pack->ppart;
    auto &pr = ppar->prtcl_rdata;
    int npart = ppar->nprtcl_thispack;
    Real dm = 0.0, dpx = 0.0, dpy = 0.0, dpz = 0.0, dke = 0.0, dwr = 0.0;
    Kokkos::parallel_reduce("GTurbDustHist",
        Kokkos::RangePolicy<>(DevExeSpace(), 0, npart),
    KOKKOS_LAMBDA(const int &p, Real &m_, Real &px_, Real &py_, Real &pz_, Real &ke_,
                  Real &wr_) {
      Real mp = pr(IPM,p);
      Real vx = pr(IPVX,p), vy = pr(IPVY,p), vz = pr(IPVZ,p);
      m_ += mp;
      px_ += mp*vx;
      py_ += mp*vy;
      pz_ += mp*vz;
      ke_ += 0.5*mp*(vx*vx + vy*vy + vz*vz);
      wr_ += mp*vx*vy;
    }, Kokkos::Sum<Real>(dm), Kokkos::Sum<Real>(dpx), Kokkos::Sum<Real>(dpy),
       Kokkos::Sum<Real>(dpz), Kokkos::Sum<Real>(dke), Kokkos::Sum<Real>(dwr));
    pdata->hdata[10] = dm;
    pdata->hdata[11] = dpx;
    pdata->hdata[12] = dpy;
    pdata->hdata[13] = dpz;
    pdata->hdata[14] = dke;
    pdata->hdata[15] = dwr;
    pdata->hdata[16] = pdust->escaped_mass;
  }
  if (gv.mass_renorm) {
    // the history output sums hdata over ranks; dm_renorm is already global
    pdata->hdata[ndm] = (global_variable::my_rank == 0) ? gt_var.dm_renorm : 0.0;
    gt_var.dm_renorm = 0.0;
  }
  if (vafloor) {
    // per rank: the history output sums the ranks
    pdata->hdata[nvf] = gt_var.dm_vafloor;
    gt_var.dm_vafloor = 0.0;
  }
  if (tceil) {
    pdata->hdata[ntc] = gt_var.de_tceil;   // per rank, summed by the output
    gt_var.de_tceil = 0.0;
  }
  if (gv.bz_ramp) {
    // the same on every rank, and the output sums the ranks: rank 0 only
    Real f = (pm->time - gv.bz_ramp_t0)/(gv.bz_ramp_t1 - gv.bz_ramp_t0);
    f = std::min(std::max(f, static_cast<Real>(0.0)), static_cast<Real>(1.0));
    pdata->hdata[nbr] = (global_variable::my_rank == 0) ? gv.bz_ramp_b*f : 0.0;
  }
  if (rdense) {
    // global, like dm_renorm: rank 0 only
    pdata->hdata[ndd] = (global_variable::my_rank == 0) ? gt_var.dm_renorm_dense : 0.0;
    gt_var.dm_renorm_dense = 0.0;
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void GravitoTurbUserSrcs()
//! \brief The user source term, called after each RK stage's update: the Alfven floor
//! (every stage, MHD with va_max > 0), the temperature ceiling (every stage,
//! temp_ceil > 0), then the mass renormalization and the net-flux ramp (last stage; the
//! ramp after the renormalization, which separates the field energy by the same bcc0).
//! Ghost and coarse cells are refreshed by the boundary exchange and restriction that
//! follow in the task list.

void GravitoTurbUserSrcs(Mesh *pm, const Real bdt) {
  if (gt_var.mhd && gt_var.va_max > 0.0) GravitoTurbAlfvenFloor(pm);
  if (gt_var.temp_ceil > 0.0) GravitoTurbTempCeiling(pm);
  if (!gt_var.mass_renorm && !gt_var.bz_ramp) return;
  if (pm->ncycle != gt_var.renorm_cycle) {
    gt_var.renorm_cycle = pm->ncycle;
    gt_var.renorm_calls = 0;
  }
  gt_var.renorm_calls += 1;
  if (gt_var.renorm_calls != gt_var.nstages) return;
  if (gt_var.mass_renorm) GravitoTurbRenormalizeMass(pm);
  if (gt_var.bz_ramp) GravitoTurbRampNetFlux(pm);
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void GravitoTurbRampNetFlux()
//! \brief Adds this cycle's share of the net-flux ramp (see the file header): dB on every
//! active x3 face of both field registers, and Bz*dB + dB^2/2 to the total energy of
//! every active cell.  Called on the last stage, after that stage's RK update of u0 and
//! before its CT update; pm->time and pm->dt are the cycle's start time and step.

void GravitoTurbRampNetFlux(Mesh *pm) {
  const Real t0 = gt_var.bz_ramp_t0, t1 = gt_var.bz_ramp_t1;
  auto frac = [=](Real t) {
    Real f = (t - t0)/(t1 - t0);
    return std::min(std::max(f, static_cast<Real>(0.0)), static_cast<Real>(1.0));
  };
  const Real db = gt_var.bz_ramp_b*(frac(pm->time + pm->dt) - frac(pm->time));
  if (db == 0.0) return;
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  auto &u0 = pmbp->pmhd->u0;
  auto &bcc = pmbp->pmhd->bcc0;
  auto &b0 = pmbp->pmhd->b0;
  auto &b1 = pmbp->pmhd->b1;
  par_for("gt_bzramp", DevExeSpace(), 0, (pmbp->nmb_thispack-1), ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    b0.x3f(m,k,j,i) += db;
    b1.x3f(m,k,j,i) += db;
    if (k == ke) {
      b0.x3f(m,ke+1,j,i) += db;
      b1.x3f(m,ke+1,j,i) += db;
    }
    u0(m,IEN,k,j,i) += bcc(m,IBZ,k,j,i)*db + 0.5*db*db;
  });
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void GravitoTurbAlfvenFloor()
//! \brief Raises the density of every active cell to at least B^2/va_max^2 (see the file
//! header), keeping the velocity and the temperature.  The field is the cell-centred one
//! of the last primitive recovery: the CT update of this stage comes after the source
//! terms in the task list, so the ceiling lags the field by one stage.

void GravitoTurbAlfvenFloor(Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  int is = indcs.is, js = indcs.js, ks = indcs.ks;
  int ni = indcs.nx1, nj = indcs.nx2, nk = indcs.nx3;
  int nmkji = pmbp->nmb_thispack*nk*nj*ni;
  int nvar = pmbp->pmhd->nmhd + pmbp->pmhd->nscalars;
  auto &size = pmbp->pmb->mb_size;
  auto &u0 = pmbp->pmhd->u0;
  auto &bcc = pmbp->pmhd->bcc0;
  Real iva2 = 1.0/SQR(gt_var.va_max);
  Real dm = 0.0;
  Kokkos::parallel_reduce("gt_vafloor", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(int idx, Real &lsum) {
    int i = is + (idx % ni);
    int j = js + ((idx/ni) % nj);
    int k = ks + ((idx/(ni*nj)) % nk);
    int m = idx/(ni*nj*nk);
    Real b2 = SQR(bcc(m,IBX,k,j,i)) + SQR(bcc(m,IBY,k,j,i)) + SQR(bcc(m,IBZ,k,j,i));
    Real dmin = b2*iva2;
    Real den = u0(m,IDN,k,j,i);
    if (den < dmin && den > 0.0) {
      Real f = dmin/den;
      Real emag = 0.5*b2;
      for (int n=0; n<nvar; ++n) {
        if (n == IEN) {
          u0(m,IEN,k,j,i) = (u0(m,IEN,k,j,i) - emag)*f + emag;
        } else {
          u0(m,n,k,j,i) *= f;
        }
      }
      lsum += (dmin - den)*size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
    }
  }, Kokkos::Sum<Real>(dm));
  gt_var.dm_vafloor += dm;
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void GravitoTurbTempCeiling()
//! \brief Caps the temperature of every active cell at P/rho = temp_ceil*cs0^2/gamma
//! (see the file header) by removing internal energy; density, momenta and field are
//! untouched.
//! Kinetic energy from the stored momenta (the orbital-advection frame, as everywhere in
//! u0); with MHD the magnetic energy is the cell-centred field of the last primitive
//! recovery, as in the Alfven floor.

void GravitoTurbTempCeiling(Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  int is = indcs.is, js = indcs.js, ks = indcs.ks;
  int ni = indcs.nx1, nj = indcs.nx2, nk = indcs.nx3;
  int nmkji = pmbp->nmb_thispack*nk*nj*ni;
  auto &size = pmbp->pmb->mb_size;
  auto &u0 = GasU0(pmbp);
  const bool mhd = gt_var.mhd;
  DvceArray5D<Real> bcc;
  if (mhd) bcc = pmbp->pmhd->bcc0;
  const Real gm1 = gt_var.gamma - 1.0;
  const Real prho_max = gt_var.prho_max;
  Real de = 0.0;
  Kokkos::parallel_reduce("gt_tceil", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(int idx, Real &lsum) {
    int i = is + (idx % ni);
    int j = js + ((idx/ni) % nj);
    int k = ks + ((idx/(ni*nj)) % nk);
    int m = idx/(ni*nj*nk);
    Real den = u0(m,IDN,k,j,i);
    if (den <= 0.0) return;
    Real ekin = 0.5*(SQR(u0(m,IM1,k,j,i)) + SQR(u0(m,IM2,k,j,i)) +
                     SQR(u0(m,IM3,k,j,i)))/den;
    Real emag = 0.0;
    if (mhd) {
      emag = 0.5*(SQR(bcc(m,IBX,k,j,i)) + SQR(bcc(m,IBY,k,j,i)) + SQR(bcc(m,IBZ,k,j,i)));
    }
    Real eint = u0(m,IEN,k,j,i) - ekin - emag;
    Real emax = den*prho_max/gm1;
    if (eint > emax) {
      u0(m,IEN,k,j,i) -= eint - emax;
      lsum += (eint - emax)*size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
    }
  }, Kokkos::Sum<Real>(de));
  gt_var.de_tceil += de;
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void GravitoTurbRenormalizeMass()
//! \brief Multiplies every conserved variable in the active cells by M_target/M (see the
//! file header); with MHD the field and its energy are left alone.  With
//! mass_renorm_skip_dense only the cells at rho <= mass_renorm_rho_dense are multiplied,
//! by (M_target - M_dense)/(M - M_dense).  Acts at the last RK stage of each cycle
//! (GravitoTurbUserSrcs).

void GravitoTurbRenormalizeMass(Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  Real mgas = TotalGasMass(pmbp);
  if (mgas <= 0.0) return;
  Real fac = gt_var.mass_target/mgas;
  const Real rho_d = gt_var.renorm_rho_dense;
  const bool skip = gt_var.renorm_skip_dense;
  if (rho_d > 0.0) {
    Real mdense = TotalGasMass(pmbp, rho_d);
    if (skip) {
      Real mthin = mgas - mdense;
      if (mthin <= 0.0 || gt_var.mass_target <= mdense) return;   // nothing to rescale
      fac = (gt_var.mass_target - mdense)/mthin;
    } else {
      gt_var.dm_renorm_dense += (fac - 1.0)*mdense;
    }
  }
  gt_var.dm_renorm += gt_var.mass_target - mgas;

  auto &indcs = pm->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  if (gt_var.renorm_gauss && gt_var.mass_target > mgas) {
    // Tsung et al. 2025: drho = A exp(-z^2/h^2), A = (M_target - M)/sum(exp(-z^2/h^2) dV)
    int nk = indcs.nx3, nj = indcs.nx2, ni = indcs.nx1;
    int nmkji = pmbp->nmb_thispack*nk*nj*ni;
    auto &size = pmbp->pmb->mb_size;
    const Real ih2 = 1.0/SQR(gt_var.renorm_h);
    Real wsum = 0.0;
    Kokkos::parallel_reduce("gt_renorm_w", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
    KOKKOS_LAMBDA(int idx, Real &lsum) {
      int k = ks + ((idx/(ni*nj)) % nk);
      int m = idx/(ni*nj*nk);
      Real z = CellCenterX(k-ks, nk, size.d_view(m).x3min, size.d_view(m).x3max);
      lsum += exp(-z*z*ih2)*size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
    }, Kokkos::Sum<Real>(wsum));
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &wsum, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
    if (wsum <= 0.0) return;
    const Real amp = (gt_var.mass_target - mgas)/wsum;
    const bool mhd = gt_var.mhd;
    const int nfl = mhd ? pmbp->pmhd->nmhd : pmbp->phydro->nhydro;
    const int nvar = nfl + (mhd ? pmbp->pmhd->nscalars : pmbp->phydro->nscalars);
    const bool ideal = mhd ? pmbp->pmhd->peos->eos_data.is_ideal
                           : pmbp->phydro->peos->eos_data.is_ideal;
    auto &u0 = GasU0(pmbp);
    auto &w0 = GasW0(pmbp);
    // The added mass gets the cell's velocity (u0) and specific internal energy.  The
    // latter is taken from the primitives (w0, start of this stage), NOT from
    // E - KE - B^2/2: in the magnetically dominated corona (e_int ~ 1e-3 B^2/2 at t = 0)
    // that difference, with the field of the previous primitive recovery, has large
    // relative errors, which a cell-dependent factor 1 + drho/rho would amplify.
    par_for("gt_renorm_gauss", DevExeSpace(), 0, (pmbp->nmb_thispack-1),
            ks, ke, js, je, is, ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      Real den = u0(m,IDN,k,j,i);
      if (den <= 0.0) return;
      Real z = CellCenterX(k-ks, nk, size.d_view(m).x3min, size.d_view(m).x3max);
      Real drho = amp*exp(-z*z*ih2);
      Real v1 = u0(m,IM1,k,j,i)/den, v2 = u0(m,IM2,k,j,i)/den, v3 = u0(m,IM3,k,j,i)/den;
      if (ideal) {
        Real espec = w0(m,IEN,k,j,i)/w0(m,IDN,k,j,i);
        u0(m,IEN,k,j,i) += drho*(espec + 0.5*(v1*v1 + v2*v2 + v3*v3));
      }
      u0(m,IM1,k,j,i) += drho*v1;
      u0(m,IM2,k,j,i) += drho*v2;
      u0(m,IM3,k,j,i) += drho*v3;
      Real f = 1.0 + drho/den;
      for (int n=nfl; n<nvar; ++n) u0(m,n,k,j,i) *= f;   // scalars keep concentration
      u0(m,IDN,k,j,i) = den + drho;
    });
    return;
  }
  if (!gt_var.mhd) {
    int nvar = pmbp->phydro->nhydro + pmbp->phydro->nscalars;
    auto &u0 = pmbp->phydro->u0;
    // one thread per cell (the density test must see the density before it is scaled)
    par_for("gt_renorm", DevExeSpace(), 0, (pmbp->nmb_thispack-1),
            ks, ke, js, je, is, ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      if (skip && u0(m,IDN,k,j,i) > rho_d) return;
      for (int n=0; n<nvar; ++n) u0(m,n,k,j,i) *= fac;
    });
  } else {
    int nvar = pmbp->pmhd->nmhd + pmbp->pmhd->nscalars;
    auto &u0 = pmbp->pmhd->u0;
    auto &bcc = pmbp->pmhd->bcc0;
    par_for("gt_renorm_mhd", DevExeSpace(), 0, (pmbp->nmb_thispack-1),
            ks, ke, js, je, is, ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      if (skip && u0(m,IDN,k,j,i) > rho_d) return;
      Real emag = 0.5*(SQR(bcc(m,IBX,k,j,i)) + SQR(bcc(m,IBY,k,j,i)) +
                       SQR(bcc(m,IBZ,k,j,i)));
      for (int n=0; n<nvar; ++n) {
        if (n == IEN) {
          u0(m,IEN,k,j,i) = (u0(m,IEN,k,j,i) - emag)*fac + emag;
        } else {
          u0(m,n,k,j,i) *= fac;
        }
      }
    });
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void GravitoTurbRefinement()
//! \brief Jeans-number AMR criterion with a density gate (see the file header).

void GravitoTurbRefinement(MeshBlockPack *pmbp) {
  auto &refine_flag = pmbp->pmesh->pmr->refine_flag;
  if (pmbp->pmesh->time < gt_var.amr_tstart) {return;}

  int nmb = pmbp->nmb_thispack;
  auto &indcs = pmbp->pmesh->mb_indcs;
  // cells examined: the active cells, or with amr_buffer the ghost zones as well
  // (w0 is filled over the whole block, ghost zones included, by ConToPrim)
  const int ng = gt_var.amr_buffer ? indcs.ng : 0;
  const int il = indcs.is - ng, n1 = indcs.nx1 + 2*ng;
  const int jl = indcs.js - ng, n2 = indcs.nx2 + 2*ng;
  const int kl = indcs.ks - ng, n3 = indcs.nx3 + 2*ng;
  const int nkji = n3*n2*n1;
  const int nji  = n2*n1;
  int mbs = pmbp->pmesh->gids_eachrank[global_variable::my_rank];

  auto &w0 = GasW0(pmbp);
  auto &size = pmbp->pmb->mb_size;
  auto &mblev = pmbp->pmb->mb_lev;
  int root_level = pmbp->pmesh->root_level;
  Real gamma = gt_var.gamma;
  Real gm1 = gamma - 1.0;
  Real fpG = gt_var.four_pi_G;
  Real rho_min = gt_var.amr_rho_min;
  Real cs2_min = SQR(gt_var.amr_cs_min);
  Real njeans = gt_var.amr_njeans;
  Real nderef = gt_var.amr_njeans*gt_var.amr_njeans_deref;
  Real rho_hold = gt_var.amr_rho_hold;
  int hold_level = gt_var.amr_hold_level;

  par_for_outer("GravitoTurbAMR", DevExeSpace(), 0, 0, 0, (nmb-1),
  KOKKOS_LAMBDA(TeamMember_t tmember, const int m) {
    // min over gated cells of cs^2/rho; nJ = 2 pi sqrt(cs^2/rho)/(dx sqrt(4 pi G))
    Real team_qmin = (FLT_MAX);
    Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tmember, nkji),
    [=](const int idx, Real &qmin) {
      int k = (idx)/nji;
      int j = (idx - k*nji)/n1;
      int i = (idx - k*nji - j*n1) + il;
      j += jl;
      k += kl;
      Real rho = w0(m,IDN,k,j,i);
      if (rho > rho_min) {
        Real cs2 = fmax(gamma*gm1*w0(m,IEN,k,j,i)/rho, cs2_min);
        qmin = fmin(cs2/rho, qmin);
      }
    }, Kokkos::Min<Real>(team_qmin));
    // densest gas in the same cells, for the hold
    Real team_rmax = 0.0;
    if (rho_hold > 0.0) {
      Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tmember, nkji),
      [=](const int idx, Real &rmax) {
        int k = (idx)/nji;
        int j = (idx - k*nji)/n1;
        int i = (idx - k*nji - j*n1) + il;
        rmax = fmax(w0(m,IDN,k+kl,j+jl,i), rmax);
      }, Kokkos::Max<Real>(team_rmax));
    }

    // only derefine when flag has not been set by other criteria
    int &flag = refine_flag.d_view(m+mbs);
    bool held = (rho_hold > 0.0) && (team_rmax > rho_hold);
    if (team_qmin < (FLT_MAX)) {
      Real nj = 2.0*M_PI*sqrt(team_qmin/fpG)/size.d_view(m).dx1;
      if (nj < njeans) {flag = 1;}
      if ((nj > nderef) && (flag == 0) && !held) {flag = -1;}
    } else if ((flag == 0) && !held) {
      flag = -1;
    }
    if (held) {
      int rel = mblev.d_view(m) - root_level;
      if (rel < hold_level) {
        flag = 1;
      } else if (rel == hold_level && flag < 0) {
        flag = 0;
      }
    }
  });
  refine_flag.modify_device();
  refine_flag.sync_host();
  return;
}
