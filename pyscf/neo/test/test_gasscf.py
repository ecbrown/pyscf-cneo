#!/usr/bin/env python

import unittest
import numpy as np
from pyscf import neo


class KnownValues(unittest.TestCase):
    def test_neo_and_cneo_sa_gasscf_h2(self):
        mol = neo.M(
            atom='H 0 0 0; H 0 0 1.4',
            unit='Bohr',
            basis='sto-3g',
            quantum_nuc=[0],
            nuc_basis='2s1p',
            verbose=0,
        )
        mf = neo.HF(mol).run()

        mc_neo = neo.NEOGASSCF(
            mf,
            ncas_e=2,
            nelecas_e=2,
            gas_spaces_e=[1, 1],
            gas_nelec_e=[(0, 2), (2, 2)],
            nuc_spaces={'n0': 5},
            nuc_gas_spaces={'n0': [2, 3]},
            nuc_gas_nelec={'n0': [(0, 1), (1, 1)]},
        ).state_average_([0.5, 0.5])
        mc_neo.kernel()
        self.assertTrue(mc_neo.converged)
        self.assertEqual(len(mc_neo.e_states), 2)
        dm_neo = mc_neo.make_rdm1()
        s_e = mol.components['e'].intor_symmetric('int1e_ovlp')
        s_n = mol.components['n0'].intor_symmetric('int1e_ovlp')
        self.assertAlmostEqual(float(np.trace(dm_neo['e'] @ s_e)), 2.0, places=9)
        self.assertAlmostEqual(float(np.trace(dm_neo['n0'] @ s_n)), 1.0, places=9)

        mc_cneo = neo.CNEOGASSCF(
            mf,
            ncas_e=2,
            nelecas_e=2,
            gas_spaces_e=[1, 1],
            gas_nelec_e=[(0, 2), (2, 2)],
            nuc_spaces={'n0': 5},
            nuc_gas_spaces={'n0': [2, 3]},
            nuc_gas_nelec={'n0': [(0, 1), (1, 1)]},
        ).state_average_([0.5, 0.5])
        mc_cneo.kernel()
        self.assertTrue(mc_cneo.converged)
        dm_cneo = mc_cneo.make_rdm1()
        r_ao = mol.components['n0'].intor_symmetric('int1e_r', comp=3)
        r_exp = np.einsum('xij,ij->x', r_ao, dm_cneo['n0'])
        self.assertTrue(np.allclose(r_exp, mol.atom_coord(0), atol=1e-7))

        g2_ee = mc_cneo.make_rdm2_e()
        g2_en = mc_cneo.make_rdm2_en('n0')
        self.assertAlmostEqual(float(np.einsum('pprr->', g2_ee)), 2.0, places=9)
        self.assertAlmostEqual(float(np.einsum('ppaa->', g2_en)), 2.0, places=9)


if __name__ == '__main__':
    unittest.main()
