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

r'''
Comprehensive integration & physics test suite for ``pyscf.aim`` (optional
``libaim`` C17 amalgamation):
  1. Lazy-load behavior when ``ENABLE_AIM=OFF`` (`has_direct_libaim()`);
  2. Keith ``1..84`` (`s..i`) primitive mapping, `<Primitive Exponents Lx Ly Lz>`,
     and `AIM-WFX-3.0` lossless interchange;
  3. Flagship `B2-` `SA-CASSCF(7e, 8o)` (`^2Pi_u` & `X ^4Sigma_g^-`) dissociation
     benchmark across `R in {2.60, 3.07, 4.50, 8.00, 12.00}` bohr: cylindrical
     symmetry, `N(Omega_B) = 5.500 +- 0.002`, `Q(Omega_B) = -0.500 +- 0.002`,
     exact in-memory vs `AIM-WFX-3.0` file parity, and quantitative proof that
     `aim_wfn_set_active_2rdm` cancels the spurious `+0.25/R` 1-RDM Coulomb repulsion;
  4. Direct in-memory adapters for `KRGASSCF` (`N_GAS <= 8`), `SCF` (`RHF`/`UHF`/
     `ROHF`/`RKS`/`UKS`), `FCI`, `X2C`, `4c-DHF`, ECP `<EDF>` core density
     restoration, and `geometry_aim` (`d = 0` spherical GTOs);
  5. Periodic auto-`k` (`aim_select_kgrid_auto`) and `geometry_aim` on a 2D slab
     (`N_z = 1`), insulating `Rock-Salt LiH`, and metallic `BCC Li` (`R_k: 30 -> 50`);
     crystal cell validation and refusals.
'''

import ctypes
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
try:
    _rt_dll = ctypes.CDLL(None)
    if hasattr(_rt_dll, 'openblas_set_num_threads'):
        _rt_dll.openblas_set_num_threads(ctypes.c_int(1))
except Exception:
    pass
import tempfile
import unittest
import numpy as np
import scipy.linalg

from pyscf import gto
from pyscf import lib
from pyscf import scf
from pyscf import dft
from pyscf import mcscf
from pyscf import fci
from pyscf import symm
from pyscf.fci import cistring, spin_op, direct_spin1_symm
from pyscf.pbc import gto as pbcgto
from pyscf.mcscf.krgasscf import KRGASSCF, make_2c_bp1e_scf
from pyscf.tools import wfx_format
from pyscf.aim import (
    AIM,
    AIMCP,
    AIMCrystal,
    AIM_FMT_H5,
    AIM_FMT_WFX_3_0,
    AIM_LINALG_SYSTEM,
    AIM_SYM_C1,
    AIM_SYM_MAXIMAL,
    geometry_aim,
    get_version,
    has_direct_libaim,
    has_openmp,
    keith_type_to_lxyz_c,
    linalg_tier,
    lxyz_to_keith_type_c,
    select_kgrid_auto,
)


class _ExactSymmSpinPureFCI(direct_spin1_symm.FCISolver):
    '''Exact dense `D2h`-irrep + `S^2`-projected FCI solver for fast, spin-pure
    `CAS(7e, 8o)` state-averaged dissociation benchmarks (`490` dets per irrep).
    '''

    def __init__(self, mol, target_ss=0.75, wfnsym='B3u', shift=2.0):
        super().__init__(mol)
        self.target_ss = float(target_ss)
        self.wfnsym = wfnsym
        self.shift = float(shift)
        self._cache = {}

    def kernel(self, h1e, eri, norb, nelec, ci0=None, ecore=0, **kwargs):
        nroots = kwargs.get('nroots', self.nroots) or 1
        orbsym = kwargs.get('orbsym', self.orbsym)
        if orbsym is None:
            orbsym = getattr(self, 'orbsym', np.zeros(norb, dtype=int))
        orbsym = np.asarray(orbsym, dtype=int)
        nelec = fci.addons._unpack_nelec(nelec, self.spin)
        na = cistring.num_strings(norb, nelec[0])
        nb = cistring.num_strings(norb, nelec[1])
        target_irrep = (
            symm.irrep_name2id(self.mol.groupname, self.wfnsym)
            if isinstance(self.wfnsym, str)
            else int(self.wfnsym)
        )

        key = (tuple(orbsym.tolist()), nelec, target_irrep)
        if key not in self._cache:
            bits = np.arange(norb, dtype=np.int64)
            strs_a = np.asarray(cistring.gen_strings4orblist(range(norb), nelec[0]), dtype=np.int64)
            strs_b = np.asarray(cistring.gen_strings4orblist(range(norb), nelec[1]), dtype=np.int64)
            sa = np.bitwise_xor.reduce(
                np.where((strs_a[:, None] >> bits) & 1, orbsym[None, :], 0), axis=1
            )
            sb = np.bitwise_xor.reduce(
                np.where((strs_b[:, None] >> bits) & 1, orbsym[None, :], 0), axis=1
            )
            sym_ab = (sa[:, None] ^ sb[None, :]).ravel()
            idx = np.where(sym_ab == target_irrep)[0]
            ni = idx.size
            s2_blk = np.zeros((ni, ni), dtype=np.float64)
            v = np.zeros(na * nb, dtype=np.float64)
            with lib.with_omp_threads(1):
                for k, gidx in enumerate(idx):
                    v[:] = 0.0
                    v[gidx] = 1.0
                    s2_blk[:, k] = spin_op.contract_ss(v.reshape(na, nb), norb, nelec).ravel()[idx]
            sdiff = 0.5 * (s2_blk + s2_blk.T) - self.target_ss * np.eye(ni)
            self._cache[key] = (idx, self.shift * (sdiff @ sdiff))

        idx, pen = self._cache[key]
        h2e = fci.direct_spin1.absorb_h1e(h1e, eri, norb, nelec, 0.5)
        ni = idx.size
        H = np.zeros((ni, ni), dtype=np.float64)
        v = np.zeros(na * nb, dtype=np.float64)
        with lib.with_omp_threads(1):
            for k, gidx in enumerate(idx):
                v[:] = 0.0
                v[gidx] = 1.0
                H[:, k] = fci.direct_spin1.contract_2e(h2e, v.reshape(na, nb), norb, nelec).ravel()[idx]
        H = 0.5 * (H + H.T) + pen
        evals, evecs = scipy.linalg.eigh(H, subset_by_index=[0, nroots - 1])
        evals = evals + ecore
        cs = []
        for r in range(nroots):
            full_c = np.zeros(na * nb, dtype=np.float64)
            full_c[idx] = evecs[:, r]
            cs.append(full_c.reshape(na, nb))
        self.converged = np.ones(nroots, dtype=bool)
        return (float(evals[0]), cs[0]) if nroots == 1 else (evals, cs)


def _build_b2_anion_sacasscf_and_quartet(R_bohr, basis='cc-pvdz'):
    '''Solve spin-pure state-averaged `^2Pi_u` (`Pi_ux (+) Pi_uy`) and `X ^4Sigma_g^-`
    `CASSCF(7e, 8o)` for `B2-` (`cart=False`) at bond length `R_bohr`.
    '''
    half_r = 0.5 * float(R_bohr)
    atom_str = f'B 0 0 {-half_r:.10f}; B 0 0 {half_r:.10f}'

    mol_q = gto.M(
        atom=atom_str,
        unit='Bohr',
        basis=basis,
        charge=-1,
        spin=3,
        symmetry='D2h',
        cart=False,
        verbose=0,
    )
    mf_q = scf.ROHF(mol_q)
    mf_q.irrep_nelec = {'Ag': (3, 2), 'B1u': (2, 2), 'B3u': (1, 0), 'B2u': (1, 0)}
    mf_q.conv_tol = 1e-12
    mf_q.kernel()

    mol_d = gto.M(
        atom=atom_str,
        unit='Bohr',
        basis=basis,
        charge=-1,
        spin=1,
        symmetry='D2h',
        cart=False,
        verbose=0,
    )
    mc_pi = mcscf.CASSCF(mol_d, 8, (4, 3))
    sx = _ExactSymmSpinPureFCI(mol_d, target_ss=0.75, wfnsym='B3u')
    sy = _ExactSymmSpinPureFCI(mol_d, target_ss=0.75, wfnsym='B2u')
    mcscf.state_average_mix_(mc_pi, [sx, sy], [0.5, 0.5])
    mo_init = mc_pi.sort_mo_by_irrep(
        {'Ag': 2, 'B1u': 2, 'B2u': 1, 'B3u': 1, 'B2g': 1, 'B3g': 1},
        {'Ag': 1, 'B1u': 1},
        mf_q.mo_coeff,
    )
    mc_pi.conv_tol = 1e-9
    mc_pi.conv_tol_grad = 1e-5
    mc_pi.kernel(mo_init)

    mc_q = mcscf.CASSCF(mf_q, 8, (5, 2))
    mc_q.fcisolver = _ExactSymmSpinPureFCI(mol_q, target_ss=3.75, wfnsym='B1g')
    mc_q.conv_tol = 1e-9
    mc_q.conv_tol_grad = 1e-5
    mc_q.kernel(mo_init)

    return mc_pi, mc_q


def _build_interatomic_uncorrelated_2rdm(mol, mo_coeff, ncore, ncas, rdm1_act, rdm2_act):
    '''Localize the 8 active `(2s, 2p)` orbitals onto atom `B_1` (`z < 0`) and
    atom `B_2` (`z > 0`) via `<z>` eigen-localization, keeping exact intra-atomic
    2-RDM blocks while replacing interatomic `(A, B)` blocks with the 1-RDM
    fractional-charge product `gamma_AA (x) gamma_BB`.
    '''
    c_act = mo_coeff[:, ncore:ncore + ncas]
    with mol.with_common_origin((0.0, 0.0, 0.0)):
        z_ao = mol.intor_symmetric('int1e_r')[2]
    z_act = c_act.T @ z_ao @ c_act
    z_evals, U_loc = scipy.linalg.eigh(0.5 * (z_act + z_act.T))
    idx_A = np.where(z_evals < 0.0)[0]
    idx_B = np.where(z_evals > 0.0)[0]

    d1_loc = U_loc.T @ rdm1_act @ U_loc
    p2_loc = np.einsum(
        'ua,vb,xc,yd,uvxy->abcd', U_loc, U_loc, U_loc, U_loc, rdm2_act, optimize=True
    )

    n_AB_exact = float(np.einsum('aabb->', p2_loc[np.ix_(idx_A, idx_A, idx_B, idx_B)]))
    n_A = float(np.trace(d1_loc[np.ix_(idx_A, idx_A)]))
    n_B = float(np.trace(d1_loc[np.ix_(idx_B, idx_B)]))

    p2_uncorr_loc = p2_loc.copy()
    prod_AB = np.einsum('ab,cd->abcd', d1_loc[np.ix_(idx_A, idx_A)], d1_loc[np.ix_(idx_B, idx_B)])
    p2_uncorr_loc[np.ix_(idx_A, idx_A, idx_B, idx_B)] = prod_AB
    p2_uncorr_loc[np.ix_(idx_B, idx_B, idx_A, idx_A)] = prod_AB.transpose(2, 3, 0, 1)

    p2_uncorr_mo = np.einsum(
        'ua,vb,xc,yd,abcd->uvxy', U_loc, U_loc, U_loc, U_loc, p2_uncorr_loc, optimize=True
    )
    return p2_uncorr_mo, n_AB_exact, n_A * n_B


def _set_explicit_pair_density(aim_wfn, mc, rdm1_act, rdm2_act=None):
    '''Hand ``libaim`` a model pair density as explicit cumulant modes.'''
    ncore, ncas = mc.ncore, mc.ncas
    nocc = ncore + ncas
    act = slice(ncore, nocc)
    d1 = np.zeros((nocc, nocc))
    d1[:ncore, :ncore] = 2.0 * np.eye(ncore)
    d1[act, act] = rdm1_act
    coulomb = np.einsum('pq,rs->pqrs', d1, d1)
    p2 = coulomb - 0.5 * np.einsum('ps,rq->pqrs', d1, d1)
    if rdm2_act is not None:
        p2[act, act, act, act] = rdm2_act
    cum = p2 - coulomb
    cum = 0.5 * (cum + cum.transpose(1, 0, 2, 3))
    cum = 0.5 * (cum + cum.transpose(0, 1, 3, 2))
    mat = cum.reshape(nocc * nocc, nocc * nocc)
    lam, vec = np.linalg.eigh(0.5 * (mat + mat.T))
    keep = np.abs(lam) > 1e-13
    _, _, _, ext_mo_prim = wfx_format.unfold_mo_to_raw_primitives(mc.mol, mc.mo_coeff)
    c_occ = ext_mo_prim.T[:nocc]
    modes = np.array([c_occ.T @ v.reshape(nocc, nocc) @ c_occ for v in vec[:, keep].T])
    aim_wfn._set_cumulant_modes(lam[keep], np.ascontiguousarray(0.5 * (modes + modes.transpose(0, 2, 1))))


class TestPySCFAIMBridge(unittest.TestCase):

    def test_lazy_import_and_optional_libaim_metadata(self):
        self.assertEqual(AIM_FMT_WFX_3_0, 5)
        self.assertEqual(AIM_FMT_H5, 6)
        field_names = [name for name, _ in AIMCP._fields_]
        self.assertIn('local_test_passed', field_names)
        if not has_direct_libaim():
            with self.assertRaisesRegex(RuntimeError, 'ENABLE_AIM=ON'):
                get_version()

    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_libaim_abi_and_keith_1_to_84_wfx3(self):
        self.assertEqual(get_version(), (0, 0, 1))
        self.assertTrue(has_openmp())
        self.assertEqual(linalg_tier(), AIM_LINALG_SYSTEM)
        self.assertEqual(len(wfx_format.AIMALL_TYPE_POWERS), 84)

        for ptype in range(1, 85):
            lxyz_py = wfx_format.AIMALL_TYPE_POWERS[ptype]
            lxyz_c = keith_type_to_lxyz_c(ptype)
            self.assertEqual(lxyz_py, lxyz_c)
            self.assertEqual(lxyz_to_keith_type_c(*lxyz_py), ptype)
            self.assertEqual(wfx_format.lxyz_to_keith_type(*lxyz_py), ptype)
            self.assertEqual(wfx_format.keith_type_to_lxyz(ptype), lxyz_c)

        custom_spdfghi = gto.basis.parse('''
B    S
      8.5000000              1.0000000
B    P
      2.2000000              1.0000000
B    D
      1.3000000              1.0000000
B    F
      0.9500000              1.0000000
B    G
      0.7500000              1.0000000
B    H
      0.6200000              1.0000000
B    I
      0.5200000              1.0000000
''')
        for cart in (False, True):
            mol = gto.M(
                atom='B 0 0 0; H 0 0 2.35',
                unit='Bohr',
                basis={'B': custom_spdfghi, 'H': 'sto-3g'},
                cart=cart,
                verbose=0,
            )
            mf = scf.RHF(mol)
            mf.conv_tol = 1e-13
            mf.kernel()
            s_ao = mol.intor('int1e_ovlp')
            s_mo = mf.mo_coeff.T @ s_ao @ mf.mo_coeff
            mf.mo_coeff = mf.mo_coeff @ (1.5 * np.eye(s_mo.shape[0]) - 0.5 * s_mo)

            aim_wfn = AIM(mf)
            self.assertLess(aim_wfn.orthonormality_error, 1e-12)

            with tempfile.TemporaryDirectory() as td:
                wfx_path = os.path.join(td, f'bh_spdfghi_cart_{int(cart)}.wfx')
                aim_wfn.export_wfx(wfx_path)
                parsed = wfx_format.read_wfx(wfx_path)
                self.assertEqual(parsed['aim_wfx_version'], 'AIM-WFX-3.0')
                self.assertIsNotNone(parsed['prim_lxyz'])
                present_types = set(int(t) for t in parsed['prim_types'])
                self.assertTrue({1, 2, 5, 11, 21, 36, 56, 57, 84}.issubset(present_types))
                ortho = wfx_format.verify_wfx_orthonormality(parsed, atol=1e-11, raise_on_error=True)
                self.assertTrue(ortho['passed'])

                aim_file = AIM.from_file(wfx_path)
                self.assertEqual(aim_file.file_format, AIM_FMT_WFX_3_0)
                self.assertLess(aim_file.orthonormality_error, 1e-12)

                probe_pts = np.array([
                    [0.35, -0.22, 0.61],
                    [-0.48, 0.51, 1.42],
                    [0.12, 0.19, -0.33],
                ])
                jet_mem = aim_wfn.eval_density(probe_pts, deriv=2, need_kin=True)
                jet_fil = aim_file.eval_density(probe_pts, deriv=2, need_kin=True)
                ao_val = dft.numint.eval_ao(mol, probe_pts, deriv=2)
                mgga_ref = dft.numint.eval_rho(
                    mol, ao_val, mf.make_rdm1(), xctype='MGGA', with_lapl=True
                )
                self.assertLess(np.max(np.abs(jet_mem['rho'] - mgga_ref[0])), 1e-12)
                self.assertLess(np.max(np.abs(jet_mem['rho'] - jet_fil['rho'])), 1e-14)
                self.assertLess(np.max(np.abs(jet_mem['laplacian'] - mgga_ref[4])), 1e-10)

    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_b2_anion_sacasscf_dissociation_benchmark(self):
        bond_lengths = (2.60, 3.07, 4.50, 8.00, 12.00)
        cyl_pts = np.array([[0.7, 0.0, 0.4], [0.0, 0.7, 0.4]], dtype=np.float64)
        grid_kw = dict(n_theta=28, n_phi=56, n_rad=52, compute_iqa=True)

        rows = {}
        with tempfile.TemporaryDirectory() as td:
            for R in bond_lengths:
                mc_pi, mc_q = _build_b2_anion_sacasscf_and_quartet(R, basis='cc-pvdz')
                self.assertLess(abs(mc_pi.e_states[0] - mc_pi.e_states[1]), 1e-9)

                aim_sa = AIM(mc_pi, use_2rdm=True)
                aim_ss0 = AIM(mc_pi, state=0, use_2rdm=True)
                rho_sa = aim_sa.eval_density(cyl_pts, deriv=0, need_kin=False)['rho']
                rho_ss = aim_ss0.eval_density(cyl_pts, deriv=0, need_kin=False)['rho']
                drho_sa = float(abs(rho_sa[0] - rho_sa[1]))
                drho_ss = float(abs(rho_ss[0] - rho_ss[1]))
                self.assertLess(drho_sa, 1e-12)
                self.assertGreater(drho_ss, 5e-7)

                bas_sa = aim_sa.integrate_basins(**grid_kw)
                for atom_res in bas_sa['atoms']:
                    self.assertAlmostEqual(atom_res['N'], 5.500, delta=0.002)
                    self.assertAlmostEqual(atom_res['q'], -0.500, delta=0.002)

                aim_q = AIM(mc_q, use_2rdm=True)
                bas_q = aim_q.integrate_basins(**grid_kw)
                for atom_res in bas_q['atoms']:
                    self.assertAlmostEqual(atom_res['N'], 5.500, delta=0.002)
                    self.assertAlmostEqual(atom_res['q'], -0.500, delta=0.002)

                if abs(R - 3.07) < 1e-6:
                    bas_c1 = aim_sa.integrate_basins(**grid_kw, sym_mode=AIM_SYM_C1)
                    self.assertEqual(bas_sa['n_unique_computed'], 2)
                    self.assertEqual(bas_c1['n_unique_computed'], 2)
                    self.assertLess(abs(bas_sa['atoms'][1]['N'] - bas_c1['atoms'][1]['N']), 1e-11)
                    self.assertLess(abs(bas_sa['sum_E_IQA'] - bas_c1['sum_E_IQA']), 1e-10)

                wfx_path = os.path.join(td, f'b2_anion_r_{R:.2f}.wfx')
                aim_sa.export_wfx(wfx_path)
                aim_wfx = AIM.from_file(wfx_path)
                self.assertEqual(aim_wfx.file_format, AIM_FMT_WFX_3_0)
                bas_wfx = aim_wfx.integrate_basins(**grid_kw)
                for a_mem, a_fil in zip(bas_sa['atoms'], bas_wfx['atoms']):
                    self.assertLess(abs(a_mem['N'] - a_fil['N']), 1e-12)
                    self.assertLess(abs(a_mem['E_IQA'] - a_fil['E_IQA']), 1e-12)
                self.assertLess(abs(bas_sa['sum_E_IQA'] - bas_wfx['sum_E_IQA']), 1e-12)

                dm1_list, dm2_list = mc_pi.fcisolver.states_make_rdm12(
                    mc_pi.ci, mc_pi.ncas, mc_pi.nelecas
                )
                w = np.asarray(mc_pi.weights, dtype=np.float64)
                rdm1_act = np.einsum('k,kpq->pq', w, dm1_list)
                rdm2_act = np.einsum('k,kpqrs->pqrs', w, dm2_list)
                aim_1rdm = AIM(mc_pi, use_2rdm=False)
                self.assertFalse(aim_1rdm.iqa_available)
                _set_explicit_pair_density(aim_1rdm, mc_pi, rdm1_act)
                bas_1rdm = aim_1rdm.integrate_basins(**grid_kw)

                inter_repulsion = None
                if R >= 8.0:
                    p2_uncorr_ab, n_ab_exact, n_ab_1rdm = _build_interatomic_uncorrelated_2rdm(
                        mc_pi.mol, mc_pi.mo_coeff, mc_pi.ncore, mc_pi.ncas, rdm1_act, rdm2_act
                    )
                    self.assertAlmostEqual(n_ab_exact, 12.0, delta=(1.5e-2 if R < 10.0 else 5.0e-4))
                    self.assertAlmostEqual(n_ab_1rdm, 12.25, delta=1e-4)

                    aim_uncorr_ab = AIM(mc_pi, use_2rdm=True)
                    _set_explicit_pair_density(aim_uncorr_ab, mc_pi, rdm1_act, p2_uncorr_ab)
                    bas_uncorr_ab = aim_uncorr_ab.integrate_basins(**grid_kw)
                    inter_repulsion = bas_uncorr_ab['sum_E_IQA'] - bas_sa['sum_E_IQA']
                    self.assertAlmostEqual(
                        inter_repulsion, 0.25 / R, delta=(7.0e-3 if R < 10.0 else 5.0e-4)
                    )

                rows[R] = {
                    'e_2pi_u': float(mc_pi.e_tot),
                    'e_4sigma_g': float(mc_q.e_tot),
                    'N_B': bas_sa['atoms'][0]['N'],
                    'q_B': bas_sa['atoms'][0]['q'],
                    'N_B_q': bas_q['atoms'][0]['N'],
                    'e_iqa_2rdm': bas_sa['sum_E_IQA'],
                    'e_iqa_1rdm': bas_1rdm['sum_E_IQA'],
                    'e_iqa_quartet': bas_q['sum_E_IQA'],
                    'drho_sa': drho_sa,
                    'drho_ss': drho_ss,
                    'dn_wfx3': float(abs(bas_sa['atoms'][0]['N'] - bas_wfx['atoms'][0]['N'])),
                    'deiqa_wfx3': float(abs(bas_sa['sum_E_IQA'] - bas_wfx['sum_E_IQA'])),
                    'inter_repulsion_cancelled': inter_repulsion,
                }
        TestPySCFAIMBridge.last_b2_rows = rows
        print('\nB2- SA-CASSCF(7e, 8o) / cc-pVDZ Dissociation Benchmark:')
        for R in bond_lengths:
            rw = rows[R]
            ir_str = f"{rw['inter_repulsion_cancelled']:+.6f} (0.25/R={0.25/R:+.6f})" if rw['inter_repulsion_cancelled'] is not None else 'N/A'
            print(
                f"R={R:5.2f} | E(2Pi_u)={rw['e_2pi_u']:.8f} | E(4Sig_g-)={rw['e_4sigma_g']:.8f} | "
                f"N(B)={rw['N_B']:.6f} | Q(B)={rw['q_B']:+.6f} | E_IQA(2RDM)={rw['e_iqa_2rdm']:.6f} | "
                f"E_IQA(1RDM)={rw['e_iqa_1rdm']:.6f} | dE_inter={ir_str} | "
                f"|drho_SA|={rw['drho_sa']:.2e} | |drho_SS|={rw['drho_ss']:.2e} | "
                f"|dN_WFX3|={rw['dn_wfx3']:.2e} | |dEIQA_WFX3|={rw['deiqa_wfx3']:.2e}"
            )

        self.assertLess(rows[2.60]['e_2pi_u'], rows[2.60]['e_4sigma_g'])
        self.assertLess(rows[3.07]['e_4sigma_g'], rows[3.07]['e_2pi_u'])
        self.assertLess(abs(rows[12.00]['e_2pi_u'] - rows[12.00]['e_4sigma_g']), 4e-3)
        self.assertLess(abs(rows[12.00]['e_iqa_2rdm'] - rows[12.00]['e_2pi_u']), 1.2e-2)
        self.assertGreater(rows[12.00]['e_iqa_1rdm'] - rows[12.00]['e_iqa_2rdm'], 0.40)

    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_krgasscf_scf_fci_relativistic_and_ecp_edf(self):
        mol_b2 = gto.M(
            atom='B 0 0 -1.535; B 0 0 1.535',
            unit='Bohr',
            basis='sto-3g',
            charge=-1,
            spin=1,
            cart=False,
            verbose=0,
        )
        mf_x2c = scf.X2C(mol_b2)
        h1_x2c, s1_x2c = mf_x2c.get_hcore(), mf_x2c.get_ovlp()
        mf_x2c.mo_energy, mf_x2c.mo_coeff = scipy.linalg.eigh(h1_x2c, s1_x2c)
        mf_x2c.mo_occ = np.array([1.0] * 8 + [0.0] * 12)
        mc_kr = KRGASSCF(mf_x2c, [2, 2], [3, 7], [4, 7], ncore=2, nroots=2)
        mc_kr.conv_tol = 1e-13
        mc_kr.conv_tol_grad = 1e-10
        mc_kr.kernel()
        self.assertTrue(mc_kr.converged)

        aim_kr = AIM(mc_kr, use_2rdm=True)
        cyl_pts = np.array([[0.7, 0.0, 0.4], [0.0, 0.7, 0.4]], dtype=np.float64)
        rho_kr = aim_kr.eval_density(cyl_pts, deriv=0, need_kin=False)['rho']
        self.assertLess(abs(rho_kr[0] - rho_kr[1]), 1e-12)

        bas_kr = aim_kr.integrate_basins(n_theta=24, n_phi=48, n_rad=44, compute_iqa=True)
        for atom_res in bas_kr['atoms']:
            self.assertAlmostEqual(atom_res['N'], 5.500, delta=0.002)
            self.assertAlmostEqual(atom_res['q'], -0.500, delta=0.002)

        with tempfile.TemporaryDirectory() as td:
            kr_wfx = os.path.join(td, 'b2_anion_x2c_krgasscf.wfx')
            aim_kr.export_wfx(kr_wfx)
            bas_kr_wfx = AIM.from_file(kr_wfx).integrate_basins(
                n_theta=24, n_phi=48, n_rad=44, compute_iqa=True
            )
            self.assertLess(abs(bas_kr['atoms'][0]['N'] - bas_kr_wfx['atoms'][0]['N']), 1e-12)
            self.assertLess(abs(bas_kr['sum_E_IQA'] - bas_kr_wfx['sum_E_IQA']), 1e-12)

        mf_sf = make_2c_bp1e_scf(mol_b2, so_scale=0.0)
        mc_sf = KRGASSCF(mf_sf, [4], [7], [7], ncore=2, nroots=4)
        mc_sf.kernel()
        aim_sf = AIM(mc_sf, use_2rdm=True)
        bas_sf = aim_sf.integrate_basins(n_theta=22, n_phi=44, n_rad=40, compute_iqa=True)
        self.assertAlmostEqual(bas_sf['atoms'][0]['N'], 5.500, delta=0.002)

        mol_lih = gto.M(atom='Li 0 0 0; H 0 0 3.015', unit='Bohr', basis='sto-3g', cart=False, verbose=0)
        mf_rhf = scf.RHF(mol_lih).set(conv_tol=1e-13).run()
        mf_uhf = scf.UHF(mol_lih).set(conv_tol=1e-13).run()
        mf_rks = dft.RKS(mol_lih, xc='pbe').set(conv_tol=1e-12).run()
        ci_fci = fci.FCI(mf_rhf).run()
        mf_dhf = scf.DHF(mol_lih).set(conv_tol=1e-12).run()

        b_rhf = AIM(mf_rhf).integrate_basins(n_theta=20, n_phi=40, n_rad=40, compute_iqa=True)
        b_uhf = AIM(mf_uhf).integrate_basins(n_theta=20, n_phi=40, n_rad=40, compute_iqa=True)
        b_rks = AIM(mf_rks).integrate_basins(n_theta=20, n_phi=40, n_rad=40, compute_iqa=False)
        b_fci = AIM(ci_fci).integrate_basins(n_theta=20, n_phi=40, n_rad=40, compute_iqa=True)
        b_dhf = AIM(mf_dhf).integrate_basins(n_theta=20, n_phi=40, n_rad=40, compute_iqa=False)

        self.assertLess(abs(b_rhf['sum_E_IQA'] - b_uhf['sum_E_IQA']), 1e-5)
        self.assertAlmostEqual(b_rks['sum_N'], 4.0, delta=0.01)
        self.assertAlmostEqual(b_fci['sum_N'], 4.0, delta=0.01)
        self.assertAlmostEqual(b_dhf['sum_N'], 4.0, delta=0.02)

        mol_lihp = gto.M(
            atom='Li 0 0 0; H 0 0 3.20', unit='Bohr', basis='sto-3g', charge=1, spin=1, cart=False, verbose=0
        )
        mf_rohf = scf.ROHF(mol_lihp).run()
        mf_uks = dft.UKS(mol_lihp, xc='pbe').run()
        self.assertAlmostEqual(
            AIM(mf_rohf).integrate_basins(n_theta=18, n_phi=36, n_rad=36, compute_iqa=False)['sum_N'],
            3.0,
            delta=0.01,
        )
        self.assertAlmostEqual(
            AIM(mf_uks).integrate_basins(n_theta=18, n_phi=36, n_rad=36, compute_iqa=False)['sum_N'],
            3.0,
            delta=0.01,
        )

        mol_nah = gto.M(
            atom='Na 0 0 0; H 0 0 3.566',
            unit='Bohr',
            basis={'Na': 'lanl2dz', 'H': 'cc-pvdz'},
            ecp={'Na': 'lanl2dz'},
            cart=False,
            verbose=0,
        )
        mf_nah = scf.RHF(mol_nah).set(conv_tol=1e-12).run()
        aim_edf = AIM(mf_nah, restore_ecp_edf=True)
        cp_na = aim_edf.refine_cp([0.0, 0.0, 0.0])
        self.assertEqual(cp_na['signature'], -3)
        bas_nah = aim_edf.integrate_basins(n_theta=22, n_phi=44, n_rad=48, compute_iqa=False)
        self.assertAlmostEqual(bas_nah['sum_N'], 12.0, delta=0.02)
        self.assertGreater(bas_nah['atoms'][0]['q'], 0.7)

        with tempfile.TemporaryDirectory() as td:
            edf_wfx = os.path.join(td, 'nah_ecp_edf.wfx')
            aim_edf.export_wfx(edf_wfx)
            bas_nah_wfx = AIM.from_file(edf_wfx).integrate_basins(
                n_theta=22, n_phi=44, n_rad=48, compute_iqa=False
            )
            self.assertLess(abs(bas_nah['atoms'][0]['N'] - bas_nah_wfx['atoms'][0]['N']), 1e-12)

        aim_geom = geometry_aim('B 0 0 -1.535; B 0 0 1.535', charge=-1, spin=1, unit='Bohr')
        self.assertFalse(aim_geom.cart)
        bas_geom = aim_geom.integrate_basins(n_theta=22, n_phi=44, n_rad=44, compute_iqa=False)
        self.assertAlmostEqual(bas_geom['atoms'][0]['N'], 5.500, delta=0.002)
        self.assertAlmostEqual(bas_geom['atoms'][1]['N'], 5.500, delta=0.002)

    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_asymmetric_density_on_symmetric_frame_is_not_copied(self):
        mol = gto.M(atom='H 0 0 -10; H 0 0 10', unit='Bohr', basis='sto-3g',
                    charge=1, spin=1, verbose=0)
        mf = scf.ROHF(mol)
        s11 = mol.intor('int1e_ovlp')[0, 0]
        mf.mo_coeff = np.array([[1.0 / np.sqrt(s11), 0.0], [0.0, 1.0]])
        mf.mo_occ = np.array([1.0, 0.0])
        mf.mo_energy = np.zeros(2)
        mf.e_tot = 0.0
        w = AIM(mf, use_2rdm=False)
        with self.assertWarns(RuntimeWarning):
            res = w.integrate_basins(n_theta=24, n_phi=48, n_rad=40, compute_iqa=False)
        self.assertEqual(res['n_unique_computed'], 2)
        self.assertAlmostEqual(res['atoms'][0]['N'], 1.0, delta=1e-4)
        self.assertAlmostEqual(res['atoms'][1]['N'], 0.0, delta=1e-4)
        self.assertAlmostEqual(res['sum_N'], 1.0, delta=1e-4)
        self.assertFalse(res['converged'])

    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_crystal_cells_refused_or_unclassified_by_libaim(self):
        with self.assertRaisesRegex(RuntimeError, 'cut short'):
            AIMCrystal.create_bcc_li(5.5)
        with self.assertRaisesRegex(RuntimeError, 'cut short'):
            AIMCrystal.create_rocksalt_lih(7.0)
        with self.assertRaisesRegex(RuntimeError, 'positive finite'):
            AIMCrystal.from_geometry([3.0], [[0.0, 0.0, 0.0]], np.diag([5.0, 5.0, 0.0]))

        cr = AIMCrystal.create_rocksalt_lih(7.716, nk_mp=4)
        with self.assertRaisesRegex(RuntimeError, 'status -8'):
            cr.torus_topology()
        cell = cr.integrate_cell(n_theta=6, n_phi=12, n_rad=10)
        self.assertTrue(all(np.isnan(atom['r_bcp']) for atom in cell['atoms']))
        cr.close()

        with self.assertWarnsRegex(RuntimeWarning, 'hydrogen images'):
            AIMCrystal.create_rocksalt_lih(13.0, nk_mp=3).close()

        fcc = 4.0 * (np.ones((3, 3)) - np.eye(3))
        with self.assertWarnsRegex(RuntimeWarning, 'atoms are not used'):
            AIMCrystal.from_geometry([6.0, 6.0], [[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]], fcc).close()

    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_periodic_auto_kgrid_and_geometry_solids_and_slab(self):
        slab_cell = pbcgto.Cell()
        slab_cell.atom = 'Li 0.0 0.0 0.0; H 3.0 3.0 0.8'
        slab_cell.a = np.diag([6.0, 6.0, 28.0])
        slab_cell.unit = 'Bohr'
        slab_cell.verbose = 0
        slab_cell.build()

        res_slab = geometry_aim(slab_cell)
        self.assertEqual(res_slab.dim_periodic, 2)
        self.assertEqual(res_slab.nk[2], 1)
        self.assertGreater(res_slab.nk[0], 1)
        self.assertEqual(res_slab.nk[0], res_slab.nk[1])
        self.assertEqual(res_slab.nk_metal[2], 1)
        self.assertGreater(res_slab.nk_metal[0], res_slab.nk_insulator[0])

        wire_info = select_kgrid_auto(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]],
            np.diag([26.0, 26.0, 5.0]),
            is_metallic=False,
        )
        self.assertEqual(wire_info['dim_periodic'], 1)
        self.assertEqual(wire_info['nk'][0], 1)
        self.assertEqual(wire_info['nk'][1], 1)
        self.assertGreater(wire_info['nk'][2], 1)

        a_lih = 7.716
        h_lih = 0.5 * a_lih
        lat_lih = np.array([
            [0.0, h_lih, h_lih],
            [h_lih, 0.0, h_lih],
            [h_lih, h_lih, 0.0],
        ])
        res_lih = geometry_aim(
            [('Li', (0.0, 0.0, 0.0)), ('H', (h_lih, h_lih, h_lih))],
            lattice=lat_lih,
            unit='Bohr',
        )
        self.assertEqual(res_lih.dim_periodic, 3)
        self.assertFalse(res_lih.is_metallic)
        self.assertGreater(res_lih.band_gap_ha, 0.02)
        self.assertEqual(res_lih.nk, res_lih.nk_insulator)
        self.assertEqual(res_lih.nk[0] % 2, 1)

        flux_lih = res_lih.verify_ws_zero_flux()
        self.assertLess(flux_lih['max_flux_111'], 1e-14)
        self.assertLess(flux_lih['max_flux_100'], 1e-14)
        topo_lih = res_lih.torus_topology()
        self.assertEqual(topo_lih['euler'], 0)

        cell_lih_sym = res_lih.integrate_cell(n_theta=12, n_phi=24, n_rad=22, sym_mode=AIM_SYM_MAXIMAL)
        cell_lih_c1 = res_lih.integrate_cell(n_theta=12, n_phi=24, n_rad=22, sym_mode=AIM_SYM_C1)
        self.assertGreater(cell_lih_sym['atoms'][0]['q'], 0.70)
        self.assertLess(abs(cell_lih_sym['atoms'][0]['N'] - cell_lih_c1['atoms'][0]['N']), 8e-3)
        res_lih.close()

        a_li = 6.597
        h_li = 0.5 * a_li
        lat_li = np.array([
            [-h_li, h_li, h_li],
            [h_li, -h_li, h_li],
            [h_li, h_li, -h_li],
        ])
        res_li = geometry_aim([('Li', (0.0, 0.0, 0.0))], lattice=lat_li, unit='Bohr')
        self.assertEqual(res_li.dim_periodic, 3)
        self.assertTrue(res_li.is_metallic)
        self.assertLessEqual(res_li.band_gap_ha, 0.02)
        self.assertEqual(res_li.nk, res_li.nk_metal)
        self.assertGreater(res_li.nk[0], res_li.nk_insulator[0])
        self.assertEqual(res_li.nk[0] % 2, 1)

        flux_li = res_li.verify_ws_zero_flux()
        self.assertLess(flux_li['max_flux_111'], 1e-14)
        self.assertLess(flux_li['max_flux_100'], 1e-14)
        topo_li = res_li.torus_topology()
        self.assertEqual(topo_li['counts_nbrc'], (1, 7, 12, 6))
        self.assertEqual(topo_li['euler'], 0)

        cell_li = res_li.integrate_cell(n_theta=20, n_phi=40, n_rad=32)
        self.assertAlmostEqual(cell_li['atoms'][0]['N'], 3.000, delta=3e-3)
        self.assertLess(abs(cell_li['atoms'][0]['L']), 2e-3)
        res_li.close()


if __name__ == '__main__':
    unittest.main()
