#!/usr/bin/env python3
"""Linear MRI growth with constant-Elsasser ambipolar diffusion (<mhd>/ambipolar_model = elsasser).

Uniform B_z, one vertical mode k_z = 2 pi/L_z, unstratified 3D shearing box (q = 3/2, Omega = 1),
adiabatic HLLD. For k || B || z the AD term is linear Ohmic diffusion with eta_A = v_A^2/(Am Omega)
(capped at eta_ad_max), so the growth rate is the largest real eigenvalue of
  d/dt (u_x,u_y,b_x,b_y) = [[0, 2W, ikv, 0], [-(2-q)W, 0, 0, ikv],
                            [ikv, 0, -eta k^2, 0], [0, ikv, -qW, -eta k^2]]   (b = dB/sqrt(rho)).
Cases also check that the constant-Am model scales with density (rho0 = 4 at fixed v_A gives the
same rate) while the constant-eta_ad model does not, and that the cap acts like a larger Am.
Usage: python3 ad_mri.py [athena binary]   (writes results.tsv)
"""
import sys, os, subprocess, numpy as np
ATH = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    '~/athenak-worktrees/fargo-amr/build-fft/src/athena')
Q, W, P0, GAM = 1.5, 1.0, 0.6, 5.0/3.0
VA = 1.0/(2.0*np.pi)                 # k v_A = Omega for k = 2 pi (L_z = 1)

def sigma_theory(eta, k=2*np.pi, va=VA):
    ikv = 1j*k*va
    M = np.array([[0, 2*W, ikv, 0], [-(2-Q)*W, 0, 0, ikv],
                  [ikv, 0, -eta*k*k, 0], [0, ikv, -Q*W, -eta*k*k]], dtype=complex)
    return np.max(np.linalg.eigvals(M).real)

def write_input(name, nz, rho0, ad):
    B = VA*np.sqrt(rho0); p = P0*rho0; beta = 2*p/B**2
    dz = 1.0/nz; nxy = 4; lxy = nxy*dz
    mhd_ad = '\n'.join(f'{k} = {v}' for k, v in ad.items())
    txt = f"""<job>
basename = {name}
<mesh>
nghost = 2
nx1 = {nxy}
x1min = {-lxy/2}
x1max = {lxy/2}
ix1_bc = shear_periodic
ox1_bc = shear_periodic
nx2 = {nxy}
x2min = {-lxy/2}
x2max = {lxy/2}
ix2_bc = periodic
ox2_bc = periodic
nx3 = {nz}
x3min = -0.5
x3max = 0.5
ix3_bc = periodic
ox3_bc = periodic
<meshblock>
nx1 = {nxy}
nx2 = {nxy}
nx3 = {nz}
<time>
evolution = dynamic
integrator = rk2
cfl_number = 0.3
nlim = -1
tlim = TLIM
ndiag = 1000000
<shearing_box>
qshear = {Q}
omega0 = {W}
<mhd>
eos = ideal
gamma = {GAM}
reconstruct = plm
rsolver = hlld
{mhd_ad}
<problem>
pgen_name = mri3d
beta = {float(beta):.15g}
pres = {float(p):.15g}
dens = {float(rho0):.15g}
amp = 1.0e-6
ifield = 2
kz_mode = 1
user_hist = true
<output1>
file_type = hst
dt = 0.05
data_format = %.15e
user_hist_only = true
"""
    return txt

def run(name, nz, rho0, ad, eta_th):
    s_th = sigma_theory(eta_th)
    tlim = min(10.0/max(s_th, 0.05), 80.0)
    os.makedirs(name, exist_ok=True)
    with open(f'{name}/in.athinput', 'w') as f:
        f.write(write_input(name, nz, rho0, ad).replace('TLIM', f'{tlim:.3f}'))
    r = subprocess.run([ATH, '-i', 'in.athinput'], cwd=name, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:]); raise SystemExit(f'{name} failed')
    h = np.loadtxt(f'{name}/{name}.user.hst')
    with open(f'{name}/{name}.user.hst') as f:
        hdr = [l for l in f if l.startswith('#')][-1]
    labels = [c.split('=')[-1] for c in hdr.strip('# \n').split()]
    t = h[:, labels.index('time')]; me1 = h[:, labels.index('1-ME')]
    sel = (t > 0.5*tlim)                       # growing mode dominates after ~5 e-folds
    s_num = 0.5*np.polyfit(t[sel], np.log(me1[sel]), 1)[0]
    return s_th, s_num, tlim

if __name__ == '__main__':
    va2 = VA**2
    cases = [  # name, nz, rho0, <mhd> AD params, eta_A for the theory
        ('ideal',      32, 1.0, {}, 0.0),
        ('am100',      32, 1.0, {'ambipolar_model': 'elsasser', 'ambipolar_am': 100}, va2/100),
        ('am10',       32, 1.0, {'ambipolar_model': 'elsasser', 'ambipolar_am': 10}, va2/10),
        ('am3',        32, 1.0, {'ambipolar_model': 'elsasser', 'ambipolar_am': 3}, va2/3),
        ('am1',        32, 1.0, {'ambipolar_model': 'elsasser', 'ambipolar_am': 1}, va2/1),
        ('am3_rho4',   32, 4.0, {'ambipolar_model': 'elsasser', 'ambipolar_am': 3}, va2/3),
        ('const3',     32, 1.0, {'eta_ad': 1.0/3.0}, va2/3),            # eta_A = eta_ad B^2, B^2 = va2
        ('const3_rho4',32, 4.0, {'eta_ad': 1.0/3.0}, 4*va2/3),          # B^2 = 4 va2 -> 4x eta_A
        ('am1_cap',    32, 1.0, {'ambipolar_model': 'elsasser', 'ambipolar_am': 1,
                                 'eta_ad_max': va2/2}, va2/2),          # cap = Am 2
        ('am3_nz16',   16, 1.0, {'ambipolar_model': 'elsasser', 'ambipolar_am': 3}, va2/3),
        ('am3_nz64',   64, 1.0, {'ambipolar_model': 'elsasser', 'ambipolar_am': 3}, va2/3),
    ]
    rows = []
    print(f"{'case':12s} {'nz':>3s} {'rho0':>4s} {'eta_A':>9s} {'sigma_th':>9s} {'sigma_num':>9s} {'rel.err':>8s}")
    for name, nz, rho0, ad, eta in cases:
        s_th, s_num, tlim = run(name, nz, rho0, ad, eta)
        err = (s_num - s_th)/s_th
        rows.append((name, nz, rho0, eta, s_th, s_num, err, tlim))
        print(f'{name:12s} {nz:3d} {rho0:4.1f} {eta:9.3e} {s_th:9.5f} {s_num:9.5f} {err:+8.2e}', flush=True)
    with open('results.tsv', 'w') as f:
        f.write('case\tnz\trho0\teta_A\tsigma_th\tsigma_num\trel_err\ttlim\n')
        for r in rows: f.write('\t'.join(str(x) for x in r) + '\n')
