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

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import h5py
import numpy as np

from pyscf import gto, mcscf, scf
from pyscf.mcscf.krgasscf import KRCASSCF
from pyscf.tools import aimh5_format, wfx_format


def _find_aim_cli():
    candidates = [
        os.environ.get('AIM_BIN', ''),
        shutil.which('aim') or '',
        '/home/ecbrown/src/aim/build/bin/aim',
    ]
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


class KnownValues(unittest.TestCase):
    def test_rhf_integrals_and_wfx_roundtrip(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 1.4', unit='Bohr', basis='sto-3g', verbose=0)
        mf = scf.RHF(mol).run()

        with tempfile.TemporaryDirectory() as tmp:
            h5_path = Path(tmp) / 'h2_rhf.aimh5'
            wfx_path = Path(tmp) / 'h2_rhf.wfx'
            h5_rt = Path(tmp) / 'h2_rt.h5'

            aimh5_format.write_aimh5(h5_path, mf, include_integrals=True, include_2e=True)
            with h5py.File(h5_path, 'r') as hf:
                self.assertEqual(hf.attrs['format'].decode(), 'aimh5')
                self.assertEqual(hf.attrs['format_name'].decode(), 'AIM HDF5')
                self.assertEqual(hf.attrs['format_version'].decode(), '1.0.0')
                self.assertEqual(hf.attrs['units'].decode(), 'hartree_atomic_units')
                self.assertEqual(int(hf.attrs['index_base']), 0)
                self.assertEqual(hf.attrs['hdf5_libver'].decode(), 'V110')
                for grp in aimh5_format.AIMH5_CANONICAL_GROUPS:
                    self.assertIn(grp, hf)

                g1e = hf['integrals/one_electron']
                self.assertEqual(g1e['basis_space'][()].decode().rstrip('\x00 '), 'contracted_ao')
                np.testing.assert_allclose(g1e['overlap'][:], mol.intor('int1e_ovlp'), atol=1e-12)
                np.testing.assert_allclose(g1e['kinetic'][:], mol.intor('int1e_kin'), atol=1e-12)
                np.testing.assert_allclose(g1e['nuclear_attraction'][:], mol.intor('int1e_nuc'), atol=1e-12)
                np.testing.assert_allclose(g1e['core_hamiltonian'][:], mf.get_hcore(), atol=1e-12)
                self.assertAlmostEqual(float(g1e['core_energy_hartree'][()]), mol.energy_nuc(), places=12)
                self.assertIn('two_electron', hf['integrals'])

            aimh5_format.aimh5_to_wfx(h5_path, wfx_path)
            parsed = wfx_format.read_wfx(wfx_path)
            self.assertEqual(parsed['n_nuclei'], 2)
            self.assertEqual(parsed['n_occ_mo'], 1)
            self.assertAlmostEqual(parsed['energy'], mf.e_tot, places=8)

            aimh5_format.wfx_to_aimh5(wfx_path, h5_rt)
            res = aimh5_format.read_aimh5_results(h5_rt)
            self.assertEqual(res['format'], 'aimh5')
            self.assertEqual(res['index_base'], 0)

    def test_sa_casscf_selected_state_and_active_2rdm(self):
        mol = gto.M(atom='Li 0 0 0; H 0 0 3.015', unit='Bohr', basis='sto-3g', verbose=0)
        mf = scf.RHF(mol).run()
        mc = mcscf.CASSCF(mf, 2, 2).state_average_([0.5, 0.5]).run()

        with tempfile.TemporaryDirectory() as tmp:
            h5_path = Path(tmp) / 'lih_sacasscf.h5'
            wfx_path = Path(tmp) / 'lih_sacasscf.wfx'
            aimh5_format.write_aimh5(h5_path, mc, state=1)

            with h5py.File(h5_path, 'r') as hf:
                self.assertEqual(int(hf['system/is_four_component'][()]), 0)
                self.assertEqual(int(hf['system/pair_density_unavailable'][()]), 0)
                self.assertIn('state_ensemble', hf['rdm'])
                self.assertIn('state_specific_1rdm', hf['rdm'])
                self.assertIn('active_2rdm', hf['rdm'])
                self.assertEqual(int(hf['rdm/active_2rdm/n_active'][()]), 2)
                kind = hf['rdm/state_specific_1rdm/kind'][0].decode().rstrip('\x00 ')
                self.assertEqual(kind, 'CI_UNRELAXED')

            aimh5_format.aimh5_to_wfx(h5_path, wfx_path)
            parsed = wfx_format.read_wfx(wfx_path)
            self.assertEqual(len(parsed['state_rdms']), 1)
            self.assertIsNotNone(parsed['active_2rdms'])

    def test_4c_dhf_and_krcasscf_active_2rdm_roundtrip(self):
        mol_he = gto.M(atom='He 0 0 0', unit='Bohr', basis='cc-pvdz', verbose=0)
        mf_dhf = scf.DHF(mol_he).run()

        mol_lih = gto.M(atom='Li 0 0 0; H 0 0 3.015', unit='Bohr', basis='sto-3g', verbose=0)
        mf_lih = scf.DHF(mol_lih).run()
        mc4 = KRCASSCF(mf_lih, 2, 2).state_average_([0.5, 0.5]).run()

        with tempfile.TemporaryDirectory() as tmp:
            h5_dhf = Path(tmp) / 'he_dhf.h5'
            wfx_dhf = Path(tmp) / 'he_dhf.wfx'
            aimh5_format.write_aimh5(h5_dhf, mf_dhf)
            with h5py.File(h5_dhf, 'r') as hf:
                self.assertEqual(int(hf['system/is_four_component'][()]), 1)
                self.assertIn('electronic_large', hf['basis'])
                self.assertIn('electronic_small', hf['basis'])
                self.assertIn('spinor_basis', hf['orbitals'])
                self.assertIn('kramers_1rdm', hf['rdm'])
            aimh5_format.aimh5_to_wfx(h5_dhf, wfx_dhf)
            p_dhf = wfx_format.read_wfx(wfx_dhf)
            self.assertTrue(p_dhf['is_four_component'])

            h5_kr = Path(tmp) / 'lih_krcasscf.h5'
            wfx_kr = Path(tmp) / 'lih_krcasscf.wfx'
            aimh5_format.write_aimh5(h5_kr, mc4, state=0)
            with h5py.File(h5_kr, 'r') as hf:
                self.assertEqual(int(hf['system/is_four_component'][()]), 1)
                self.assertIn('kramers_active_2rdm', hf['rdm'])
                self.assertEqual(int(hf['rdm/kramers_active_2rdm/n_active'][()]), 4)
            aimh5_format.aimh5_to_wfx(h5_kr, wfx_kr)
            p_kr = wfx_format.read_wfx(wfx_kr)
            self.assertTrue(p_kr['is_four_component'])
            self.assertIsNotNone(p_kr['relativistic'].get('kramers_active_2rdm'))

    def test_multi_molecule_bundle_and_optional_aim_cli(self):
        mol_he = gto.M(atom='He 0 0 0', unit='Bohr', basis='sto-3g', verbose=0)
        mf_he = scf.RHF(mol_he).run()
        mol_h2 = gto.M(atom='H 0 0 0; H 0 0 1.4', unit='Bohr', basis='sto-3g', verbose=0)
        mf_h2 = scf.RHF(mol_h2).run()

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'project.aimh5'
            aimh5_format.write_aimh5(bundle, mf_he, mol_id='he', project_title='PySCF Bundle')
            aimh5_format.write_aimh5(bundle, mf_h2, mol_id='h2', project_title='PySCF Bundle')

            with h5py.File(bundle, 'r') as hf:
                self.assertIn('project', hf)
                self.assertIn('molecules', hf)
                self.assertIn('he', hf['molecules'])
                self.assertIn('h2', hf['molecules'])

            wfx_h2 = Path(tmp) / 'h2_from_bundle.wfx'
            aimh5_format.aimh5_to_wfx(f'{bundle}#h2', wfx_h2)
            p_h2 = wfx_format.read_wfx(wfx_h2)
            self.assertEqual(p_h2['n_nuclei'], 2)

            aim_bin = _find_aim_cli()
            if aim_bin is not None:
                subprocess.run([aim_bin, 'verify', f'{bundle}#he'], check=True)
                subprocess.run([aim_bin, 'verify', f'{bundle}#h2'], check=True)

                in_h5 = Path(tmp) / 'he_in.h5'
                out_h5 = Path(tmp) / 'he_out.h5'
                out_wfx = Path(tmp) / 'he_out.wfx'
                aimh5_format.write_aimh5(in_h5, mf_he)
                subprocess.run(
                    [
                        aim_bin, 'run',
                        '--in-h5', str(in_h5),
                        '--out-h5', str(out_h5),
                        '--out-wfx', str(out_wfx),
                        '--iqa', 'auto',
                        '--ints', '1',
                        '--threads', '2',
                    ],
                    check=True,
                )
                subprocess.run([aim_bin, 'verify', str(out_h5)], check=True)
                subprocess.run([aim_bin, 'verify', str(out_wfx)], check=True)
                h5_res = aimh5_format.read_aimh5_results(out_h5)
                self.assertTrue(h5_res['has_topology'])
                self.assertTrue(h5_res['has_basins'])
                self.assertAlmostEqual(h5_res['basins']['sum_N'], 2.0, places=3)
                wfx_res = wfx_format.read_aim_results(out_wfx)
                self.assertIsNotNone(wfx_res['topology'])

    def test_cneo_multicomponent_aimh5_roundtrip_and_metadata(self):
        from pyscf import neo
        from pyscf.neo import qc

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
        qc_fci = qc.QC_FCI_NEO(mf)
        qc_fci.kernel(nstates=2)

        with tempfile.TemporaryDirectory() as tmp:
            h5_path = Path(tmp) / 'h2_cneo_root1.h5'
            wfx_rt = Path(tmp) / 'h2_cneo_root1_rt.wfx'
            h5_rt = Path(tmp) / 'h2_cneo_root1_rt.h5'

            aimh5_format.write_aimh5(h5_path, qc_fci, state=1, include_integrals=True)
            with h5py.File(h5_path, 'r') as hf:
                self.assertEqual(hf.attrs['producer'].decode(), 'CNEO-PySCF')
                self.assertEqual(hf.attrs['hdf5_libver'].decode(), 'V110')
                self.assertEqual(int(hf['multicomponent/n_species'][()]), 1)
                self.assertEqual(int(hf['multicomponent/rdm_norm'][()]), 1)
                sp0 = hf['multicomponent/species_0']
                self.assertEqual(sp0['symbol'][()].decode(), 'H+')
                self.assertEqual(sp0['statistics'][()].decode(), 'FERMION')
                self.assertAlmostEqual(float(sp0['spin'][()]), 0.5, places=12)
                self.assertEqual(int(sp0['has_ea_2rdm'][()]), 1)
                self.assertEqual(int(hf['metadata/selected_root'][()]), 1)
                self.assertAlmostEqual(float(hf['metadata/electron_trace'][()]), 2.0, places=10)
                self.assertGreater(float(hf['metadata/tr_gamma_mc'][()]), 2.0)

            aimh5_format.aimh5_to_wfx(h5_path, wfx_rt)
            parsed = wfx_format.read_wfx(wfx_rt)
            self.assertIsNotNone(parsed['multicomponent'])
            self.assertEqual(parsed['multicomponent']['n_species'], 1)
            self.assertTrue(parsed['multicomponent']['species'][0]['has_ea_2rdm'])

            aimh5_format.wfx_to_aimh5(wfx_rt, h5_rt)
            res = aimh5_format.read_aimh5_results(h5_rt)
            self.assertEqual(res['producer'], 'CNEO-PySCF')
            self.assertIsNotNone(res['multicomponent'])
            self.assertEqual(res['multicomponent']['n_species'], 1)

            aim_bin = _find_aim_cli()
            if aim_bin is not None:
                subprocess.run([aim_bin, 'verify', str(h5_path)], check=True)
                subprocess.run([aim_bin, 'verify', str(h5_rt)], check=True)

    def test_cneo_sa_gasscf_aimh5(self):
        from pyscf import neo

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

        with tempfile.TemporaryDirectory() as tmp:
            h5_path = Path(tmp) / 'h2_cneo_sa_gasscf.h5'
            aimh5_format.write_aimh5(h5_path, mc, include_integrals=True)
            with h5py.File(h5_path, 'r') as hf:
                self.assertEqual(hf.attrs['producer'].decode(), 'CNEO-PySCF')
                self.assertEqual(int(hf['rdm/state_ensemble/state_count'][()]), 2)
                self.assertEqual(int(hf['multicomponent/n_species'][()]), 1)
                sp0 = hf['multicomponent/species_0']
                self.assertEqual(int(sp0['has_ea_2rdm'][()]), 1)
                ne_o = int(sp0['ea_n_e_orb'][()])
                ns_o = int(sp0['ea_n_sp_orb'][()])
                gea = np.asarray(sp0['gamma_ea'][()], dtype=np.float64).reshape(ne_o * ns_o, ne_o * ns_o)
                self.assertAlmostEqual(float(np.trace(gea)), 2.0, places=9)

            aim_bin = _find_aim_cli()
            if aim_bin is not None:
                subprocess.run([aim_bin, 'verify', str(h5_path)], check=True)


if __name__ == '__main__':
    unittest.main()
