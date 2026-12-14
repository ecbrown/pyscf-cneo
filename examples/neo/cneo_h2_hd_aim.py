#!/usr/bin/env python
# Copyright 2014-2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

'''
Multicomponent CNEO -> AIM-WFX-3.0 / AIM HDF5 / direct C17 libaim example:
  1. H2 (0.74 bohr, STO-3G, quantum_nuc=[1], nuc_basis='2s1p') QC_FCI_NEO
     state-selected root export and Gamma_MC(r) evaluation;
  2. H2 vs HD and H2+ vs HD+ isotope handoff (explicit H+ FERMION vs D+ BOSON).
'''

import argparse
from pathlib import Path
import numpy as np

from pyscf import aim
from pyscf import neo
from pyscf.neo import aim as neo_aim
from pyscf.neo import aim_rdm
from pyscf.neo import qc


def run_h2_qc_fci_fixture(state=0, out_dir=None):
    mol = neo.M(
        atom='H 0 0 0; H 0.74 0 0',
        unit='Bohr',
        basis='sto-3g',
        quantum_nuc=[1],
        nuc_basis='2s1p',
        spin=0,
        verbose=0,
    )
    mf = neo.HF(mol).run()
    solver = qc.QC_FCI_NEO(mf)
    solver.kernel(nstates=max(2, state + 1))
    info = aim_rdm.extract_cneo_state(solver, state=state)
    print(f'[QC_FCI_NEO root {state}] E_tot = {info["energy_tot"]:.12f} Ha')
    print(f'  Tr(D_e S_e) = {info["electron"]["trace"]:.12f}')
    for sp in info['quantum_species']:
        print(
            f'  species {sp["symbol"]}: mass_me={sp["mass_me"]:.6f} '
            f'stats={sp["statistics"]} spin={sp["spin"]} Tr(D_s S_s)={sp["trace"]:.12f}'
        )
    print(f'  Tr(Gamma_MC) = {info["tr_gamma_mc"]:.12f}')

    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        with neo_aim.NEOAIM(solver, state=state) as na:
            wfx_p = na.export_wfx(out_p / f'h2_qc_fci_root{state}.wfx')
            h5_p = na.export_h5(out_p / f'h2_qc_fci_root{state}.h5')
            print(f'  wrote {wfx_p} and {h5_p}')
            if aim.has_direct_libaim():
                pts = np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
                res = na.eval_gamma_mc(pts)
                print(f'  Gamma_MC(0, 0.74) = {res["gamma_mc"].tolist()}')


def run_isotope_handoff():
    for label, atom, charge, spin in (
        ('H2',  'H 0 0 0; H 0 0 1.4',  0, 0),
        ('HD',  'H 0 0 0; H+ 0 0 1.4', 0, 0),
        ('H2+', 'H 0 0 0; H 0 0 2.0',  1, 1),
        ('HD+', 'H 0 0 0; H+ 0 0 2.0', 1, 1),
    ):
        mol = neo.M(
            atom=atom,
            unit='Bohr',
            basis='sto-3g',
            charge=charge,
            spin=spin,
            quantum_nuc=[0, 1],
            nuc_basis='2s1p',
            verbose=0,
        )
        mf = neo.HF(mol).run()
        st = aim_rdm.extract_cneo_state(mf)
        sp_desc = ', '.join(
            f'{sp["symbol"]}({sp["statistics"]}, m={sp["mass_me"]:.2f} m_e)'
            for sp in st['quantum_species']
        )
        print(f'[{label}] E_tot={st["energy_tot"]:.12f} Ha | N_e={st["electron"]["trace"]:.6f} | {sp_desc}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=int, default=0, help='zero-based QC_FCI_NEO root (default: 0)')
    parser.add_argument('--out-dir', default=None, help='optional output directory for WFX/HDF5 files')
    args = parser.parse_args()
    run_h2_qc_fci_fixture(state=args.state, out_dir=args.out_dir)
    run_isotope_handoff()


if __name__ == '__main__':
    main()
