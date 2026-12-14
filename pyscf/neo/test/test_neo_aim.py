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
Unit tests for CNEO component RDM extraction, ``AIM-WFX-3.0`` / ``AIM HDF5``
multicomponent handoff, and optional direct C17 ``libaim`` ``Gamma_MC(r)``
evaluation via ``pyscf.neo.aim``.
'''

from pathlib import Path
import tempfile
import unittest
import numpy as np

from pyscf import aim
from pyscf import neo
from pyscf.data import nist
from pyscf.neo import aim as neo_aim
from pyscf.neo import aim_rdm
from pyscf.neo import fci_n_minus_2_resolution
from pyscf.neo import fci_n_resolution
from pyscf.neo import qc
from pyscf.tools import aimh5_format
from pyscf.tools import wfx_format


class KnownValues(unittest.TestCase):
    def test_h2_qc_fci_root_selected_and_gamma_mc(self):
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
        solver.kernel(nstates=2)

        st0 = aim_rdm.extract_cneo_state(solver, state=0)
        st1 = aim_rdm.extract_cneo_state(solver, state=1)
        self.assertAlmostEqual(st0['electron']['trace'], 2.0, places=10)
        self.assertAlmostEqual(st1['electron']['trace'], 2.0, places=10)
        self.assertEqual(len(st0['quantum_species']), 1)
        sp0 = st0['quantum_species'][0]
        self.assertEqual(sp0['symbol'], 'H+')
        self.assertEqual(sp0['statistics'], 'FERMION')
        self.assertAlmostEqual(sp0['trace'], 1.0, places=10)
        self.assertAlmostEqual(
            st0['tr_gamma_mc'],
            st0['electron']['trace'] + sp0['trace'] / sp0['mass_me'],
            places=12,
        )
        self.assertNotAlmostEqual(st0['energy_tot'], st1['energy_tot'], places=6)

        with tempfile.TemporaryDirectory() as tmp:
            wfx1 = Path(tmp) / 'h2_root1.wfx'
            h51 = Path(tmp) / 'h2_root1.h5'
            with neo_aim.NEOAIM(solver, state=1) as na:
                na.export_wfx(wfx1)
                na.export_h5(h51)
                if aim.has_direct_libaim():
                    info = na.info()
                    self.assertTrue(info['has_electrons'])
                    self.assertEqual(info['n_quantum_species'], 1)
                    self.assertAlmostEqual(info['tr_gamma_mc'], st1['tr_gamma_mc'], places=8)

                    pts = np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0], [0.37, 0.25, 0.0]])
                    eval_mem = na.eval_gamma_mc(pts)
                    jet_wfx = wfx_format.evaluate_multicomponent_density_jet(str(wfx1), pts)
                    np.testing.assert_allclose(eval_mem['gamma_mc'], jet_wfx['gamma_mc'], rtol=1e-10, atol=1e-12)
                    np.testing.assert_allclose(eval_mem['rho_species'][:, 0], jet_wfx['rho_e'], rtol=1e-10, atol=1e-12)
                    np.testing.assert_allclose(eval_mem['rho_species'][:, 1], jet_wfx['species'][0]['rho'], rtol=1e-10, atol=1e-12)

                    with neo_aim.load_mc_state(str(wfx1)) as na_wfx:
                        eval_wfx = na_wfx.eval_gamma_mc(pts)
                        np.testing.assert_allclose(eval_wfx['gamma_mc'], eval_mem['gamma_mc'], rtol=1e-10, atol=1e-12)

                    with neo_aim.load_mc_state(str(h51)) as na_h5:
                        eval_h5 = na_h5.eval_gamma_mc(pts)
                        np.testing.assert_allclose(eval_h5['gamma_mc'], eval_mem['gamma_mc'], rtol=1e-10, atol=1e-12)

    def test_h2_hd_and_h2p_hdp_isotopes_and_dft_epc(self):
        mol_h2 = neo.M(
            atom='H 0 0 0; H 0 0 1.4',
            unit='Bohr',
            basis='sto-3g',
            quantum_nuc=[0, 1],
            nuc_basis='2s1p',
            verbose=0,
        )
        mol_hd = neo.M(
            atom='H 0 0 0; H+ 0 0 1.4',
            unit='Bohr',
            basis='sto-3g',
            quantum_nuc=[0, 1],
            nuc_basis='2s1p',
            verbose=0,
        )
        mf_h2 = neo.HF(mol_h2).run()
        mf_hd = neo.HF(mol_hd).run()

        st_h2 = aim_rdm.extract_cneo_state(mf_h2)
        st_hd = aim_rdm.extract_cneo_state(mf_hd)
        self.assertEqual([sp['symbol'] for sp in st_h2['quantum_species']], ['H+', 'H+'])
        self.assertEqual([sp['symbol'] for sp in st_hd['quantum_species']], ['H+', 'D+'])
        self.assertEqual(st_hd['quantum_species'][0]['statistics'], 'FERMION')
        self.assertEqual(st_hd['quantum_species'][1]['statistics'], 'BOSON')
        expected_d_mass_me = (2.01410177811 - nist.E_MASS / nist.ATOMIC_MASS) * nist.ATOMIC_MASS / nist.E_MASS
        self.assertAlmostEqual(st_hd['quantum_species'][1]['mass_me'], expected_d_mass_me, places=6)

        mol_hdp = neo.M(
            atom='H 0 0 0; H+ 0 0 2.0',
            unit='Bohr',
            basis='sto-3g',
            charge=1,
            spin=1,
            quantum_nuc=[0, 1],
            nuc_basis='2s1p',
            verbose=0,
        )
        mf_hdp = neo.HF(mol_hdp).run()
        st_hdp = aim_rdm.extract_cneo_state(mf_hdp)
        self.assertAlmostEqual(st_hdp['electron']['trace'], 1.0, places=10)

        mf_dft = neo.CDFT(mol_hd, xc='pbe', epc='17-2').run()
        st_dft = aim_rdm.extract_cneo_state(mf_dft)
        self.assertTrue(st_dft['pair_density_unavailable'])

    def test_fci_n_resolution_mp2_and_positron(self):
        mol = neo.M(
            atom='H 0 0 0; H+ 0 0 1.4',
            unit='Bohr',
            basis='sto-3g',
            quantum_nuc=[0, 1],
            nuc_basis='1s1p',
            verbose=0,
        )
        mf = neo.CDFT(mol, xc='HF', unrestricted=True, epc=None).run()
        s_n = fci_n_resolution.FCI(mf)
        s_n.kernel()
        st_n = aim_rdm.extract_cneo_state(s_n, state=0)
        self.assertAlmostEqual(st_n['electron']['trace'], 2.0, places=10)
        self.assertEqual(len(st_n['quantum_species']), 2)
        self.assertIsNotNone(st_n['quantum_species'][0]['gamma_ea'])

        s_nm2 = fci_n_minus_2_resolution.FCI(mf)
        s_nm2.kernel()
        st_nm2 = aim_rdm.extract_cneo_state(s_nm2, state=0)
        self.assertAlmostEqual(st_nm2['energy_tot'], st_n['energy_tot'], places=10)

        mol_pos = neo.M(
            atom='H 0 0 0',
            unit='Bohr',
            basis='sto-3g',
            charge=-1,
            spin=0,
            positron_charge=0,
            positron_spin=1,
            quantum_nuc=['H'],
            nuc_basis='2s1p',
            verbose=0,
        )
        mf_pos = neo.HF(mol_pos).run()
        st_pos = aim_rdm.extract_cneo_state(mf_pos)
        self.assertEqual([sp['symbol'] for sp in st_pos['quantum_species']], ['H+', 'e+'])
        self.assertAlmostEqual(st_pos['quantum_species'][1]['mass_me'], 1.0, places=12)

        mol_r = neo.M(
            atom='H 0 0 0; H 0 0 1.4',
            unit='Bohr',
            basis='sto-3g',
            quantum_nuc=[1],
            nuc_basis='2s1p',
            verbose=0,
        )
        mf_r = neo.HF(mol_r, unrestricted=False).run()
        mp2_r = neo.MP2(mf_r)
        mp2_r.kernel()
        st_mp2 = aim_rdm.extract_cneo_state(mp2_r)
        self.assertTrue(st_mp2['pair_density_unavailable'])
        self.assertAlmostEqual(st_mp2['electron']['trace'], 2.0, places=10)

    def test_cneo_sa_gasscf_mc_state(self):
        mol = neo.M(
            atom='H 0 0 0; H 0 0 1.4',
            unit='Bohr',
            basis='sto-3g',
            quantum_nuc=[0],
            nuc_basis='2s1p',
            verbose=0,
        )
        mf = neo.HF(mol).run()
        mc = neo.CNEOGASSCF(
            mf,
            ncas_e=2,
            nelecas_e=2,
            gas_spaces_e=[1, 1],
            gas_nelec_e=[(0, 2), (2, 2)],
            nuc_spaces={'n0': 5},
            nuc_gas_spaces={'n0': [2, 3]},
            nuc_gas_nelec={'n0': [(0, 1), (1, 1)]},
        ).state_average_([0.5, 0.5])
        mc.kernel()

        st_sa = aim_rdm.extract_cneo_state(mc)
        self.assertAlmostEqual(st_sa['electron']['trace'], 2.0, places=9)
        self.assertIsNotNone(st_sa['electron']['active_2rdm'])
        self.assertIsNotNone(st_sa['quantum_species'][0]['gamma_ea'])

        if neo_aim.has_direct_libaim():
            with neo_aim.NEOAIM(mc) as na:
                info0 = na.species_info(0)
                self.assertEqual(info0['has_ea_2rdm'], 1)
                self.assertAlmostEqual(info0['tr_ea_2rdm'], 2.0, places=8)
                basins, rep = na.integrate_basins(max_basins=16)
                self.assertGreaterEqual(len(basins), 1)
                self.assertIn('q_total', rep)


if __name__ == '__main__':
    unittest.main()
