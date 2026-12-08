//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file hydro_bcs.cpp
//  \brief

#include <cstdlib>
#include <iostream>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "eos/eos.hpp"
#include "shearing_box/shearing_box.hpp"

void BCHelperHydro(MeshBlockPack *ppack, DualArray2D<Real> u_in, DvceArray5D<Real> u0,
                    int is, int ie, int js, int je, int ks, int ke, int n1, int n2,
                    int n3, bool coarse);

//----------------------------------------------------------------------------------------
//! \fn void BoundaryValues::HydroBCs()
//! \brief Apply physical boundary conditions for all Hydro variables on the fine array at
//  faces of the MB which are at the edge of the computational domain. This is applied
//  *after* prolongation (see Hydro::Prolongate / Hydro::ApplyPhysicalBCs), so that the
//  corner ghost zones between a coarse neighbor and a physical boundary -- which are
//  filled by extrapolation from the coarse/fine interface ghosts -- read valid data.
void MeshBoundaryValues::HydroBCs(MeshBlockPack *ppack, DualArray2D<Real> u_in,
                                  DvceArray5D<Real> u0) {
  auto &indcs = ppack->pmesh->mb_indcs;
  int &ng = indcs.ng;

  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*ng) : 1;
  int is = indcs.is;
  int ie = indcs.ie;
  int js = indcs.js;
  int je = indcs.je;
  int ks = indcs.ks;
  int ke = indcs.ke;

  BCHelperHydro(ppack, u_in, u0, is, ie, js, je, ks, ke, n1, n2, n3, false);
}

//----------------------------------------------------------------------------------------
//! \fn void BoundaryValues::HydroBCsCoarse()
//! \brief Apply physical boundary conditions for all Hydro variables on the coarse array.
//  This must be done *before* prolongation so that the prolongation stencil has valid
//  data in the coarse ghost zones that sit at a physical boundary.
void MeshBoundaryValues::HydroBCsCoarse(MeshBlockPack *ppack, DualArray2D<Real> u_in,
                                  DvceArray5D<Real> coarse_u0) {
  auto &indcs = ppack->pmesh->mb_indcs;
  int &ng = indcs.ng;

  int cn1 = indcs.cnx1 + 2*ng;
  int cn2 = (indcs.cnx2 > 1)? (indcs.cnx2 + 2*ng) : 1;
  int cn3 = (indcs.cnx3 > 1)? (indcs.cnx3 + 2*ng) : 1;
  int cis = indcs.cis;
  int cie = indcs.cie;
  int cjs = indcs.cjs;
  int cje = indcs.cje;
  int cks = indcs.cks;
  int cke = indcs.cke;

  BCHelperHydro(ppack, u_in, coarse_u0, cis, cie, cjs, cje, cks, cke, cn1, cn2, cn3,
                true);
}

void BCHelperHydro(MeshBlockPack *ppack, DualArray2D<Real> u_in, DvceArray5D<Real> u0,
              int is, int ie, int js, int je, int ks, int ke, int n1, int n2, int n3,
              bool coarse) {
  // loop over all MeshBlocks in this MeshBlockPack
  auto &pm = ppack->pmesh;
  int &ng = ppack->pmesh->mb_indcs.ng;
  auto &mb_bcs = ppack->pmb->mb_bcs;

  int nvar = u0.extent_int(1);  // TODO(@user): 2nd index from L of in array must be NVAR
  int nmb = ppack->nmb_thispack;

  // only apply BCs if not (periodic) or (shear_periodic)
  if (pm->mesh_bcs[BoundaryFace::inner_x1] != BoundaryFlag::periodic &&
      pm->mesh_bcs[BoundaryFace::inner_x1] != BoundaryFlag::shear_periodic) {
    par_for("hydrobc_x1", DevExeSpace(), 0,(nmb-1),0,(nvar-1),0,(n3-1),0,(n2-1),
    KOKKOS_LAMBDA(int m, int n, int k, int j) {
      // apply physical boundaries to inner_x1
      switch (mb_bcs.d_view(m,BoundaryFace::inner_x1)) {
        case BoundaryFlag::reflect:
          for (int i=0; i<ng; ++i) {
            if (n==(IVX)) {
              u0(m,n,k,j,is-i-1) = -u0(m,n,k,j,is+i);
            } else {
              u0(m,n,k,j,is-i-1) =  u0(m,n,k,j,is+i);
            }
          }
          break;
        case BoundaryFlag::outflow:
          for (int i=0; i<ng; ++i) {
            u0(m,n,k,j,is-i-1) = u0(m,n,k,j,is);
          }
          break;
        case BoundaryFlag::inflow:
          for (int i=0; i<ng; ++i) {
            u0(m,n,k,j,is-i-1) = u_in.d_view(n,BoundaryFace::inner_x1);
          }
          break;
        case BoundaryFlag::diode:
          for (int i=0; i<ng; ++i) {
            if (n==(IVX)) {
              u0(m,n,k,j,is-i-1) = fmin(0.0,u0(m,n,k,j,is));
            } else {
              u0(m,n  ,k,j,is-i-1) = u0(m,n,k,j,is);
            }
          }
          break;
        case BoundaryFlag::vacuum:
          for (int i=0; i<ng; ++i) {
            u0(m,n,k,j,is-i-1) = 0.0;
          }
          break;
        default:
          break;
      }

      // apply physical boundaries to outer_x1
      switch (mb_bcs.d_view(m,BoundaryFace::outer_x1)) {
        case BoundaryFlag::reflect:
          for (int i=0; i<ng; ++i) {
            if (n==(IVX)) {  // reflect 1-velocity
              u0(m,n,k,j,ie+i+1) = -u0(m,n,k,j,ie-i);
            } else {
              u0(m,n,k,j,ie+i+1) =  u0(m,n,k,j,ie-i);
            }
          }
          break;
        case BoundaryFlag::outflow:
          for (int i=0; i<ng; ++i) {
            u0(m,n,k,j,ie+i+1) = u0(m,n,k,j,ie);
          }
          break;
        case BoundaryFlag::inflow:
          for (int i=0; i<ng; ++i) {
            u0(m,n,k,j,ie+i+1) = u_in.d_view(n,BoundaryFace::outer_x1);
          }
          break;
        case BoundaryFlag::diode:
          for (int i=0; i<ng; ++i) {
            if (n==(IVX)) {
              u0(m,n,k,j,ie+i+1) = fmax(0.0,u0(m,n,k,j,ie));
            } else {
              u0(m,n  ,k,j,ie+i+1) = u0(m,n,k,j,ie);
            }
          }
          break;
        case BoundaryFlag::vacuum:
          for (int i=0; i<ng; ++i) {
            u0(m,n,k,j,ie+i+1) = 0.0;
          }
          break;
        default:
          break;
      }
    });
  }

  if (pm->one_d) return;

  // only apply BCs if not periodic
  if (pm->mesh_bcs[BoundaryFace::inner_x2] != BoundaryFlag::periodic) {
    par_for("hydrobc_x2", DevExeSpace(), 0,(nmb-1),0,(nvar-1),0,(n3-1),0,(n1-1),
    KOKKOS_LAMBDA(int m, int n, int k, int i) {
      // apply physical boundaries to inner_x2
      switch (mb_bcs.d_view(m,BoundaryFace::inner_x2)) {
        case BoundaryFlag::reflect:
          for (int j=0; j<ng; ++j) {
            if (n==(IVY)) {  // reflect 2-velocity
              u0(m,n,k,js-j-1,i) = -u0(m,n,k,js+j,i);
            } else {
              u0(m,n,k,js-j-1,i) =  u0(m,n,k,js+j,i);
            }
          }
          break;
        case BoundaryFlag::outflow:
          for (int j=0; j<ng; ++j) {
            u0(m,n,k,js-j-1,i) = u0(m,n,k,js,i);
          }
          break;
        case BoundaryFlag::inflow:
          for (int j=0; j<ng; ++j) {
            u0(m,n,k,js-j-1,i) = u_in.d_view(n,BoundaryFace::inner_x2);
          }
          break;
        case BoundaryFlag::diode:
          for (int j=0; j<ng; ++j) {
            if (n==(IVY)) {
              u0(m,n,k,js-j-1,i) = fmin(0.0,u0(m,n,k,js,i));
            } else {
              u0(m,n,k,js-j-1,i) = u0(m,n,k,js,i);
            }
          }
          break;
        case BoundaryFlag::vacuum:
          for (int j=0; j<ng; ++j) {
            u0(m,n,k,js-j-1,i) = 0.0;
          }
          break;
        default:
          break;
      }

      // apply physical boundaries to outer_x2
      switch (mb_bcs.d_view(m,BoundaryFace::outer_x2)) {
        case BoundaryFlag::reflect:
          for (int j=0; j<ng; ++j) {
            if (n==(IVY)) {  // reflect 2-velocity
              u0(m,n,k,je+j+1,i) = -u0(m,n,k,je-j,i);
            } else {
              u0(m,n,k,je+j+1,i) =  u0(m,n,k,je-j,i);
            }
          }
          break;
        case BoundaryFlag::outflow:
          for (int j=0; j<ng; ++j) {
            u0(m,n,k,je+j+1,i) = u0(m,n,k,je,i);
          }
          break;
        case BoundaryFlag::inflow:
          for (int j=0; j<ng; ++j) {
            u0(m,n,k,je+j+1,i) = u_in.d_view(n,BoundaryFace::outer_x2);
          }
          break;
        case BoundaryFlag::diode:
          for (int j=0; j<ng; ++j) {
            if (n==(IVY)) {
              u0(m,n,k,je+j+1,i) = fmax(0.0,u0(m,n,k,je,i));
            } else {
              u0(m,n,k,je+j+1,i) = u0(m,n,k,je,i);
            }
          }
          break;
        case BoundaryFlag::vacuum:
          for (int j=0; j<ng; ++j) {
            u0(m,n,k,je+j+1,i) = 0.0;
          }
          break;
        default:
          break;
      }
    });
  }
  if (pm->two_d) return;

  // only apply BCs if not periodic
  if (pm->mesh_bcs[BoundaryFace::inner_x3] == BoundaryFlag::periodic) return;

  // hse_outflow (Booth & Clarke 2019): the ghost density follows the hydrostatic,
  // isothermal extrapolation of the edge cell under the shearing box's vertical gravity
  // -Omega^2 z (or <shearing_box> vertical_gravity_coef),
  // rho(z) = rho_e exp(-Omega^2 (z^2 - z_e^2) / (2 a^2)), a^2 = P_e/rho_e;
  // velocities are copied and the normal one clamped outward (diode); the energy is
  // rebuilt from a^2 and the ghost velocity.  A plain diode ghost is a flat reservoir at
  // the edge density with dP/dz = 0 across the face, so gravity accelerates the edge cell
  // inward and the Riemann solver draws mass in from the ghost; with hydrostatic support
  // in the ghost the edge cell stays balanced.  Without a stratified shearing box
  // (Omega = 0) this reduces to diode.  Disc self-gravity is not included in the
  // extrapolation.  Not implemented for x1/x2 (falls to default there).
  // This helper also serves MHD's u0, where phydro is null: take the EOS and shearing box
  // from whichever fluid exists.  With MHD, u0(IEN) holds the total energy: the edge
  // temperature is taken after removing the edge cell's magnetic energy, and the ghost
  // energy adds the ghost's.  The field BC (bfield_bcs.cpp) treats hse_outflow as
  // outflow, copying the edge faces into the ghosts, so the ghost's cell-centred field is
  // known here from the active faces: Bx, By as in the edge cell, Bz = the boundary face.
  // hse_outflow_vf is the same for the gas; its field ghosts are vertical
  // (bfield_bcs.cpp: Bx = By = 0, Bz = the boundary face), so the ghost field energy is
  // Bz_face^2/2 only.
  // (The field exchange and CT update precede the physical BCs, so these faces are
  // current.)
  const bool mhd = (ppack->pmhd != nullptr);
  DvceArray4D<Real> bx1f, bx2f, bx3f;
  if (mhd) {
    auto &bf = coarse ? ppack->pmhd->coarse_b0 : ppack->pmhd->b0;
    bx1f = bf.x1f; bx2f = bf.x2f; bx3f = bf.x3f;
  }
  auto &size = ppack->pmb->mb_size;
  auto &eos = (ppack->phydro != nullptr) ? ppack->phydro->peos->eos_data
                                         : ppack->pmhd->peos->eos_data;
  auto *psbox = (ppack->phydro != nullptr) ? ppack->phydro->psbox_u
                                           : ppack->pmhd->psbox_u;
  const bool ideal = eos.is_ideal;
  const Real gm1 = eos.gamma - 1.0;
  const Real ciso2 = SQR(eos.iso_cs);
  const Real dfloor = eos.dfloor;
  Real om2 = 0.0;
  if (psbox != nullptr && psbox->is_stratified) {
    om2 = psbox->vert_grav;   // g_z = -vert_grav*z (default omega0^2)
  }
  const int nk = ke - ks + 1;

  par_for("hydrobc_x3", DevExeSpace(), 0,(nmb-1),0,(nvar-1),0,(n2-1),0,(n1-1),
  KOKKOS_LAMBDA(int m, int n, int j, int i) {
    // apply physical boundaries to inner_x3
    switch (mb_bcs.d_view(m,BoundaryFace::inner_x3)) {
      case BoundaryFlag::reflect:
        for (int k=0; k<ng; ++k) {
          if (n==(IVZ)) {  // reflect 3-velocity
            u0(m,n,ks-k-1,j,i) = -u0(m,n,ks+k,j,i);
          } else {
            u0(m,n,ks-k-1,j,i) =  u0(m,n,ks+k,j,i);
          }
        }
        break;
      case BoundaryFlag::outflow:
        for (int k=0; k<ng; ++k) {
          u0(m,n,ks-k-1,j,i) = u0(m,n,ks,j,i);
        }
        break;
      case BoundaryFlag::inflow:
        for (int k=0; k<ng; ++k) {
          u0(m,n,ks-k-1,j,i) = u_in.d_view(n,BoundaryFace::inner_x3);
        }
        break;
      case BoundaryFlag::diode:
        for (int k=0; k<ng; ++k) {
          if (n==(IVZ)) {
            u0(m,n,ks-k-1,j,i) = fmin(0.0,u0(m,n,ks,j,i));
          } else {
            u0(m,n,ks-k-1,j,i) = u0(m,n,ks,j,i);
          }
        }
        break;
      case BoundaryFlag::hse_outflow:
      case BoundaryFlag::hse_outflow_vf: {
        const bool vf = (mb_bcs.d_view(m,BoundaryFace::inner_x3) ==
                         BoundaryFlag::hse_outflow_vf);
        Real de = u0(m,IDN,ks,j,i);
        Real mx = u0(m,IM1,ks,j,i), my = u0(m,IM2,ks,j,i), mz = u0(m,IM3,ks,j,i);
        Real vx = mx/de, vy = my/de, vz = fmin(0.0, mz/de);
        Real a2 = ciso2;
        Real emag_e = 0.0, emag_g = 0.0;   // edge and ghost magnetic energy (MHD)
        if (mhd) {
          Real bh2 = SQR(0.5*(bx1f(m,ks,j,i) + bx1f(m,ks,j,i+1))) +
                     SQR(0.5*(bx2f(m,ks,j,i) + bx2f(m,ks,j+1,i)));
          emag_e = 0.5*(bh2 + SQR(0.5*(bx3f(m,ks,j,i) + bx3f(m,ks+1,j,i))));
          emag_g = 0.5*((vf ? 0.0 : bh2) + SQR(bx3f(m,ks,j,i)));
        }
        if (ideal) {
          Real ekin = 0.5*(mx*mx + my*my + mz*mz)/de;
          a2 = fmax(gm1*(u0(m,IEN,ks,j,i) - ekin - emag_e)/de, 1.0e-30);
        }
        Real dz = (size.d_view(m).x3max - size.d_view(m).x3min)/static_cast<Real>(nk);
        Real ze = size.d_view(m).x3min + 0.5*dz;
        for (int k=0; k<ng; ++k) {
          Real z = ze - (k+1)*dz;
          Real f = exp(-om2*(z*z - ze*ze)/(2.0*a2));
          Real dg = fmax(de*f, dfloor);
          if (n==IDN) {
            u0(m,n,ks-k-1,j,i) = dg;
          } else if (n==IM1) {
            u0(m,n,ks-k-1,j,i) = dg*vx;
          } else if (n==IM2) {
            u0(m,n,ks-k-1,j,i) = dg*vy;
          } else if (n==IM3) {
            u0(m,n,ks-k-1,j,i) = dg*vz;
          } else if (ideal && n==IEN) {
            u0(m,n,ks-k-1,j,i) = dg*a2/gm1 + 0.5*dg*(vx*vx + vy*vy + vz*vz) + emag_g;
          } else {
            u0(m,n,ks-k-1,j,i) = u0(m,n,ks,j,i)*(dg/de);   // passive scalars
          }
        }
        break;
      }
      case BoundaryFlag::vacuum:
        for (int k=0; k<ng; ++k) {
          u0(m,n,ks-k-1,j,i) = 0.0;
        }
        break;
      default:
        break;
    }

    // apply physical boundaries to outer_x3
    switch (mb_bcs.d_view(m,BoundaryFace::outer_x3)) {
      case BoundaryFlag::reflect:
        for (int k=0; k<ng; ++k) {
          if (n==(IVZ)) {  // reflect 3-velocity
            u0(m,n,ke+k+1,j,i) = -u0(m,n,ke-k,j,i);
          } else {
            u0(m,n,ke+k+1,j,i) =  u0(m,n,ke-k,j,i);
          }
        }
        break;
      case BoundaryFlag::outflow:
        for (int k=0; k<ng; ++k) {
          u0(m,n,ke+k+1,j,i) = u0(m,n,ke,j,i);
        }
        break;
      case BoundaryFlag::inflow:
        for (int k=0; k<ng; ++k) {
          u0(m,n,ke+k+1,j,i) = u_in.d_view(n,BoundaryFace::outer_x3);
        }
        break;
      case BoundaryFlag::diode:
        for (int k=0; k<ng; ++k) {
          if (n==(IVZ)) {
            u0(m,n,ke+k+1,j,i) = fmax(0.0,u0(m,n,ke,j,i));
          } else {
            u0(m,n,ke+k+1,j,i) = u0(m,n,ke,j,i);
          }
        }
        break;
      case BoundaryFlag::hse_outflow:
      case BoundaryFlag::hse_outflow_vf: {
        const bool vf = (mb_bcs.d_view(m,BoundaryFace::outer_x3) ==
                         BoundaryFlag::hse_outflow_vf);
        Real de = u0(m,IDN,ke,j,i);
        Real mx = u0(m,IM1,ke,j,i), my = u0(m,IM2,ke,j,i), mz = u0(m,IM3,ke,j,i);
        Real vx = mx/de, vy = my/de, vz = fmax(0.0, mz/de);
        Real a2 = ciso2;
        Real emag_e = 0.0, emag_g = 0.0;   // edge and ghost magnetic energy (MHD)
        if (mhd) {
          Real bh2 = SQR(0.5*(bx1f(m,ke,j,i) + bx1f(m,ke,j,i+1))) +
                     SQR(0.5*(bx2f(m,ke,j,i) + bx2f(m,ke,j+1,i)));
          emag_e = 0.5*(bh2 + SQR(0.5*(bx3f(m,ke,j,i) + bx3f(m,ke+1,j,i))));
          emag_g = 0.5*((vf ? 0.0 : bh2) + SQR(bx3f(m,ke+1,j,i)));
        }
        if (ideal) {
          Real ekin = 0.5*(mx*mx + my*my + mz*mz)/de;
          a2 = fmax(gm1*(u0(m,IEN,ke,j,i) - ekin - emag_e)/de, 1.0e-30);
        }
        Real dz = (size.d_view(m).x3max - size.d_view(m).x3min)/static_cast<Real>(nk);
        Real ze = size.d_view(m).x3max - 0.5*dz;
        for (int k=0; k<ng; ++k) {
          Real z = ze + (k+1)*dz;
          Real f = exp(-om2*(z*z - ze*ze)/(2.0*a2));
          Real dg = fmax(de*f, dfloor);
          if (n==IDN) {
            u0(m,n,ke+k+1,j,i) = dg;
          } else if (n==IM1) {
            u0(m,n,ke+k+1,j,i) = dg*vx;
          } else if (n==IM2) {
            u0(m,n,ke+k+1,j,i) = dg*vy;
          } else if (n==IM3) {
            u0(m,n,ke+k+1,j,i) = dg*vz;
          } else if (ideal && n==IEN) {
            u0(m,n,ke+k+1,j,i) = dg*a2/gm1 + 0.5*dg*(vx*vx + vy*vy + vz*vz) + emag_g;
          } else {
            u0(m,n,ke+k+1,j,i) = u0(m,n,ke,j,i)*(dg/de);   // passive scalars
          }
        }
        break;
      }
      case BoundaryFlag::vacuum:
        for (int k=0; k<ng; ++k) {
          u0(m,n,ke+k+1,j,i) = 0.0;
        }
        break;
      default:
        break;
    }
  });

  return;
}

