#!/usr/bin/env python3
"""ad_mri.py cases with the ambipolar term on RKL2 super-time-stepping
(<mhd>/resistivity_integrator = sts, <time>/sts_integrator = rkl2), shearing box with orbital
advection (default on) and one case without. nz = 64/128 put the explicit AD step 8-16x below the
CFL step, so the sweeps use several RKL2 stages. Writes results_sts.tsv."""
import os, sys, subprocess, numpy as np
import ad_mri as A

def run_sts(name, nz, am, oa=True, sts=True):
    eta = A.VA**2/am
    s_th = A.sigma_theory(eta); tlim = min(10.0/max(s_th, 0.05), 80.0)
    ad = {'ambipolar_model': 'elsasser', 'ambipolar_am': am}
    if sts: ad['resistivity_integrator'] = 'sts'
    txt = A.write_input(name, nz, 1.0, ad).replace('TLIM', f'{tlim:.3f}')
    if sts: txt = txt.replace('<time>\n', '<time>\nsts_integrator = rkl2\n')
    txt = txt.replace('<shearing_box>\n', f'<shearing_box>\norbital_advection = {"true" if oa else "false"}\n')
    os.makedirs(name, exist_ok=True)
    open(f'{name}/in.athinput', 'w').write(txt)
    r = subprocess.run([A.ATH, '-i', 'in.athinput'], cwd=name, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-2000:]); raise SystemExit(f'{name} failed')
    ncyc = int([l for l in r.stdout.splitlines() if l.startswith('time=') and 'cycle=' in l][-1].split('cycle=')[1])
    h = np.loadtxt(f'{name}/{name}.user.hst')
    t, me1 = h[:, 0], h[:, 10]
    sel = t > 0.5*tlim
    s_num = 0.5*np.polyfit(t[sel], np.log(me1[sel]), 1)[0]
    return eta, s_th, s_num, ncyc, tlim

cases = [('sts_am10', 32, 10, True, True), ('sts_am3', 32, 3, True, True), ('sts_am1', 32, 1, True, True),
         ('sts_am1_nooa', 32, 1, False, True),
         ('sts_am1_nz64', 64, 1, True, True), ('exp_am1_nz64', 64, 1, True, False),
         ('sts_am1_nz128', 128, 1, True, True), ('exp_am1_nz128', 128, 1, True, False)]
print(f"{'case':14s} {'nz':>3s} {'Am':>3s} {'sigma_th':>9s} {'sigma_num':>9s} {'rel.err':>9s} {'cycles':>7s}")
rows = []
for name, nz, am, oa, sts in cases:
    eta, s_th, s_num, ncyc, tlim = run_sts(name, nz, am, oa, sts)
    rows.append((name, nz, am, oa, sts, eta, s_th, s_num, (s_num-s_th)/s_th, ncyc, tlim))
    print(f'{name:14s} {nz:3d} {am:3d} {s_th:9.5f} {s_num:9.5f} {(s_num-s_th)/s_th:+9.2e} {ncyc:7d}', flush=True)
with open('results_sts.tsv', 'w') as f:
    f.write('case\tnz\tAm\torbital_advection\tsts\teta_A\tsigma_th\tsigma_num\trel_err\tcycles\ttlim\n')
    for r in rows: f.write('\t'.join(str(x) for x in r) + '\n')
