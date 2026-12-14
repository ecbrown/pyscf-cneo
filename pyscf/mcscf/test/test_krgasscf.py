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
Comprehensive tests for variational Kramers-Restricted and Kramers-Unrestricted
State-Averaged GASSCF (`KRGASSCF`, `KRRASSCF`, `KRCASSCF`, `KUGASSCF`),
coupled-perturbed quaternion Z-vector orbital-relaxed properties, and
relativistic 2c/4c `PGA-WFX-2.0` spinor interchange.
'''

import os
import numpy as np
import pytest

from pyscf import gto
from pyscf import scf
from pyscf import mcscf
from pyscf.mcscf.krgasscf import (
    KRGASSCF,
    KRRASSCF,
    KRCASSCF,
    KUGASSCF,
    make_2c_bp1e_scf,
    apply_relativistic_fields_,
    apply_time_reversal_vector,
    compute_ao_electric_and_magnetic_dipoles,
)
from pyscf.tools.wfx_format import (
    run_multispin_sacasscf_and_export_wfx,
    export_krgasscf_wfx,
    read_wfx,
    verify_wfx_orthonormality,
    verify_wfx_spinor_orthonormality,
)


def _finite_field_electric_dipoles_z(build_and_run_fn, eps=1e-4, richardson=True):
    '''Central finite-difference ``-dE_I / dE_z`` at ``+-eps`` (with 4-point
    Richardson extrapolation at ``+-eps`` and ``+-eps/2`` to eliminate the
    ``(1/6) gamma_{zzzz} eps^2 ~ 1e-6`` hyperpolarizability truncation error at ``eps=1e-4``).
    '''
    fd1 = -(build_and_run_fn(+eps) - build_and_run_fn(-eps)) / (2.0 * eps)
    if not richardson:
        return fd1
    h2 = 0.5 * eps
    fd2 = -(build_and_run_fn(+h2) - build_and_run_fn(-h2)) / (2.0 * h2)
    return (4.0 * fd2 - fd1) / 3.0


def test_lih_c_inf_parity_and_2c_4c_zvector_wfx(tmp_path):
    '''1. LiH (R = 3.015 Bohr, STO-3G & cc-pVDZ, 1 core, 5 active pairs, 2e, 14 roots):
    - Verify c -> inf (SO = 0) matches spin-free 5S+3T SA-CASSCF to < 1e-10 Ha.
    - Verify 2c-BP1e, 2c-X2C, and 4c-DHF (DC & DCG) convergence, Kramers pairing,
      coupled Z-vector <Psi_I|mu_z|Psi_I>^{rel} vs finite-field +-1e-4 au (< 1e-7 au),
      and spinor PGA-WFX-2.0 round-trip (< 1e-13 orthonormality).
    '''
    for basis_name in ('sto-3g', 'cc-pvdz'):
        mol = gto.M(atom='Li 0 0 0; H 0 0 3.015', unit='Bohr', basis=basis_name, verbose=0)

        # 1a. Non-relativistic c -> inf (SO = 0) parity against spin-free 5S+3T SA-CASSCF
        sf = run_multispin_sacasscf_and_export_wfx(
            None, mol, ncas=5, nelecas=2, n_singlets=5, n_triplets=3,
            weight_mode='degeneracy', compute_zvec=False, compute_soc=False,
        )
        sf_sorted = np.sort(np.concatenate([
            sf['e_states'][:5], np.repeat(sf['e_states'][5:], 3)
        ]))
        mf_sf = make_2c_bp1e_scf(mol, so_scale=0.0)
        mc_sf = KRCASSCF(
            mf_sf, ncas_kramers_pairs=5, nelecas=2, ncore=1,
            nroots=14, spin_multiplet_target=(5, 3),
        )
        mc_sf.kernel()
        assert mc_sf.converged
        assert np.max(np.abs(mc_sf.e_states - sf_sorted)) < 1e-10

    # 1b. Full 2c-BP1e, 2c-X2C, 4c-DC, and 4c-DCG Z-vector vs finite-field & WFX round-trip on STO-3G
    mol_sto = gto.M(atom='Li 0 0 0; H 0 0 3.015', unit='Bohr', basis='sto-3g', verbose=0)

    def make_scf_model(kind, ez=0.0):
        ext = {'E': [0.0, 0.0, ez]} if ez != 0.0 else None
        if kind == '2c-bp1e':
            return make_2c_bp1e_scf(mol_sto, so_scale=1.0, ext_fields=ext)
        if kind == '2c-x2c':
            mf = scf.X2C(mol_sto)
            mf.conv_tol = 1e-13
            if ext is not None:
                apply_relativistic_fields_(mf, ext_fields=ext, picture_change=True)
            return mf.run()
        if kind in ('4c-dc', '4c-dcg'):
            mf = scf.DHF(mol_sto)
            mf.conv_tol = 1e-13
            if kind == '4c-dcg':
                mf.with_gaunt = True
            if ext is not None:
                apply_relativistic_fields_(mf, ext_fields=ext)
            return mf.run()
        raise ValueError(kind)

    for kind in ('2c-bp1e', '2c-x2c', '4c-dc', '4c-dcg'):
        mf0 = make_scf_model(kind, 0.0)
        mc0 = KRCASSCF(mf0, 5, 2, ncore=1, nroots=14, spin_multiplet_target=(5, 3))
        mc0.kernel()
        assert mc0.converged

        # Verify exact Kramers pairing phi_bar_p == T(phi_p)
        for p in range(mc0.n_kramers_pairs):
            tp = apply_time_reversal_vector(mol_sto, mc0.mo_coeff[:, 2 * p], mc0.basis_kind)
            assert np.max(np.abs(tp - mc0.mo_coeff[:, 2 * p + 1])) < 1e-13

        props = mc0.compute_properties_and_si()

        if kind == '2c-x2c':
            # Full end-to-end SCF + MCSCF finite-field check
            def _run_ez(ez_val):
                mf_e = make_scf_model(kind, ez_val)
                mc_e = KRCASSCF(mf_e, 5, 2, ncore=1, nroots=14, spin_multiplet_target=(5, 3))
                mc_e.kernel()
                return mc_e.e_states
            fd_muz = _finite_field_electric_dipoles_z(_run_ez, eps=1e-4)
        else:
            # Fast exact no-pair MO-cached finite-field check
            r_ao, _, _ = compute_ao_electric_and_magnetic_dipoles(mol_sto, mf0)
            rz_mo = mc0.mo_coeff.conj().T @ r_ao[2] @ mc0.mo_coeff
            nuc_z = float((mol_sto.atom_charges() * mol_sto.atom_coords()[:, 2]).sum())
            fd_muz = _finite_field_electric_dipoles_z(
                lambda ez: mc0.solve_perturbed_mo(ez * rz_mo, nuc_shift=-ez * nuc_z).e_states,
                eps=1e-4,
            )
        # Check non-degenerate Sigma states (root 0 = 1 ^1Sigma+, root 4 = 2 ^1Sigma+, root 13 = 3 ^1Sigma+)
        for r_idx in (0, 4, 13):
            assert abs(props['electric_dipoles_rel'][r_idx, 2] - fd_muz[r_idx]) < 1e-7
        # And multiplet-average of triplet/Pi manifolds matches to < 1e-7
        assert abs(np.mean(props['electric_dipoles_rel'][1:4, 2]) - np.mean(fd_muz[1:4])) < 1e-7

        wfx_path = str(tmp_path / f'lih_{kind}.wfx')
        exp = export_krgasscf_wfx(wfx_path, mc0, props=props)
        assert exp['scalar_orthonormality']['max_abs_err_ext'] < 1e-13
        assert exp['spinor_orthonormality']['max_abs_err_spinor'] < 1e-13

        parsed = read_wfx(wfx_path)
        rel = parsed['relativistic_spinor']
        assert rel is not None
        assert rel['kramers_mode'] == 'KR'
        assert rel['n_spinors'] == 12
        assert len(rel['spinor_state_rdms']) >= 28
        for blk in rel['spinor_state_rdms']:
            if blk['state_idx'] == 1 and blk['kind'] == 'ZVEC_RELAXED':
                assert np.max(np.abs(blk['rdm'] - props['relaxed_rdms'][0])) < 1e-13

    # 1c. Also verify Z-vector vs finite-field on LiH cc-pVDZ (2c-X2C, nontrivial virtual space!)
    mol_dz = gto.M(atom='Li 0 0 0; H 0 0 3.015', unit='Bohr', basis='cc-pvdz', verbose=0)
    mf_dz = scf.X2C(mol_dz).set(conv_tol=1e-13).run()
    mc_dz0 = KRCASSCF(mf_dz, 5, 2, ncore=1, nroots=14, spin_multiplet_target=(5, 3))
    mc_dz0.kernel()
    props_dz0 = mc_dz0.compute_properties_and_si()
    r_dz_ao, _, _ = compute_ao_electric_and_magnetic_dipoles(mol_dz, mf_dz)
    rz_dz_mo = mc_dz0.mo_coeff.conj().T @ r_dz_ao[2] @ mc_dz0.mo_coeff
    nuc_dz_z = float((mol_dz.atom_charges() * mol_dz.atom_coords()[:, 2]).sum())
    fd_dz = _finite_field_electric_dipoles_z(
        lambda ez: mc_dz0.solve_perturbed_mo(ez * rz_dz_mo, nuc_shift=-ez * nuc_dz_z).e_states,
        eps=1e-4,
    )
    for r_idx in (0, 4, 13):
        assert abs(props_dz0['electric_dipoles_rel'][r_idx, 2] - fd_dz[r_idx]) < 1e-7
    # Verify orbital relaxation is genuinely non-zero in cc-pVDZ!
    assert abs(props_dz0['electric_dipoles_rel'][0, 2] - props_dz0['electric_dipoles_unrel'][0, 2]) > 1e-3


def test_h2co_elsayed_mixing_and_spin_forbidden_phosphorescence(tmp_path):
    '''2. H2CO (STO-3G, 6 core pairs, 4 active pairs, 4e, 14 spinor roots):
    - c -> inf matches spin-free 5S+3T SA-CASSCF (< 1e-10 Ha) with zero T1->S0 dipole.
    - 2c-BP1e, 2c-X2C, and 4c-DHF yield variational 1-step El-Sayed mixing and
      nonzero spin-forbidden T1 -> S0 transition dipole.
    '''
    mol = gto.M(
        atom='C 0 0 0; O 0 0 2.273; H 0 1.774 -1.112; H 0 -1.774 -1.112',
        unit='Bohr', basis='sto-3g', verbose=0,
    )
    sf = run_multispin_sacasscf_and_export_wfx(
        None, mol, ncas=4, nelecas=4, n_singlets=5, n_triplets=3,
        weight_mode='degeneracy', compute_zvec=False, compute_soc=False,
    )
    sf_sorted = np.sort(np.concatenate([sf['e_states'][:5], np.repeat(sf['e_states'][5:], 3)]))

    mf_sf = make_2c_bp1e_scf(mol, so_scale=0.0)
    mc_sf = KRCASSCF(mf_sf, 4, 4, ncore=6, nroots=14, spin_multiplet_target=(5, 3))
    mc_sf.kernel()
    assert np.max(np.abs(mc_sf.e_states - sf_sorted)) < 1e-10
    p_sf = mc_sf.compute_properties_and_si()
    assert max(np.linalg.norm(p_sf['dipole_matrix'][0, k]) for k in (1, 2, 3)) < 1e-12

    t1_norms = {}
    for kind, mf in [
        ('2c-bp1e', make_2c_bp1e_scf(mol, so_scale=1.0)),
        ('2c-x2c', scf.X2C(mol).set(conv_tol=1e-13).run()),
        ('4c-dc', scf.DHF(mol).set(conv_tol=1e-13).run()),
    ]:
        mc = KRCASSCF(mf, 4, 4, ncore=6, nroots=14, spin_multiplet_target=(5, 3))
        mc.kernel()
        assert mc.converged
        props = mc.compute_properties_and_si()
        # T1 (^3A_2 n->pi*) sublevels are roots 1, 2, 3; S0 (^1A_1) is root 0
        sub_dips = [float(np.linalg.norm(props['dipole_matrix'][0, k])) for k in (1, 2, 3)]
        tot_t1_norm = float(np.linalg.norm(sub_dips))
        t1_norms[kind] = tot_t1_norm
        assert tot_t1_norm > 5e-4  # El-Sayed borrowed phosphorescence dipole (~8.2e-4 in 2c, ~5.5e-4 in 4c-DC)

        wfx_path = str(tmp_path / f'h2co_{kind}.wfx')
        exp = export_krgasscf_wfx(wfx_path, mc, props=props)
        assert exp['scalar_orthonormality']['max_abs_err_ext'] < 1e-13
        assert exp['spinor_orthonormality']['max_abs_err_spinor'] < 1e-13

    # 1e-SO parity between 2c-BP1e and 2c-X2C, plus 2e-(SS|LL) spin-same-orbit screening (~0.67x) in 4c-DC!
    assert abs(t1_norms['2c-bp1e'] - t1_norms['2c-x2c']) < 2e-5
    assert 0.5 < (t1_norms['4c-dc'] / t1_norms['2c-x2c']) < 0.85


def test_odd_electron_kramers_doublets_oh_hclplus_and_ku_zeeman(tmp_path):
    '''3. Odd-electron Kramers doublets OH (STO-3G & cc-pVDZ, 9e) & HCl+ (STO-3G, 17e):
    - Exact Kramers degeneracy (< 1e-12 Ha) at B = 0 across 2c-BP1e, 2c-X2C, 4c-DHF.
    - Coupled Z-vector electric AND magnetic (KU) relaxed expectation values match
      finite-field E_z = +-1e-4 and B_z = +-1e-4 au to < 1e-7 au!
    - Finite B_z = 0.01 au KUGASSCF vs KR Zeeman state interaction!
    '''
    mol_oh = gto.M(atom='O 0 0 0; H 0 0 1.8324', unit='Bohr', basis='sto-3g', spin=1, verbose=0)
    mf_oh = scf.X2C(mol_oh).set(conv_tol=1e-13).run()
    mc_oh = KRCASSCF(mf_oh, 4, 7, ncore=1, nroots=4)
    mc_oh.kernel()
    assert mc_oh.converged
    # Exact Kramers doublet degeneracies: (0, 1) = ^2Pi_{3/2}, (2, 3) = ^2Pi_{1/2}
    assert abs(mc_oh.e_states[1] - mc_oh.e_states[0]) < 1e-10
    assert abs(mc_oh.e_states[3] - mc_oh.e_states[2]) < 1e-10
    assert (mc_oh.e_states[2] - mc_oh.e_states[0]) > 3e-4  # ~112 cm^-1 in STO-3G

    props_oh = mc_oh.compute_properties_and_si()

    # Check electric Z-vector vs finite-field E_z = +-1e-4
    def _oh_ez(ez):
        mf_e = scf.X2C(mol_oh).set(conv_tol=1e-13)
        apply_relativistic_fields_(mf_e, ext_fields={'E': [0.0, 0.0, ez]}, picture_change=True)
        mf_e.run()
        mc_e = KRCASSCF(mf_e, 4, 7, ncore=1, nroots=4)
        mc_e.kernel()
        return mc_e.e_states

    fd_oh_ez = _finite_field_electric_dipoles_z(_oh_ez, eps=1e-4)
    for k in range(4):
        assert abs(props_oh['electric_dipoles_rel'][k, 2] - fd_oh_ez[k]) < 1e-7

    # Check magnetic KU Z-vector <m_z>^{rel} vs finite-field KUGASSCF B_z = +-1e-4!
    def _oh_bz(bz):
        mf_b = scf.X2C(mol_oh).set(conv_tol=1e-13)
        apply_relativistic_fields_(mf_b, ext_fields={'B': [0.0, 0.0, bz]}, picture_change=True)
        mf_b.run()
        mc_b = KUGASSCF(mf_b, [4], [7], [7], ncore=1, nroots=4)
        mc_b.kernel()
        return mc_b.e_states

    eps_b = 1e-4
    eb_p = _oh_bz(+eps_b)
    eb_m = _oh_bz(-eps_b)
    # Note: aligned magnetic branches have -m_z increasing (so m_z[0] > m_z[1]);
    # at B_z = +eps, H_B = -m_z B_z lowers branch 0; at B_z = -eps, branch 0 becomes upper (index 1)!
    fd_oh_mz = np.array([
        -(eb_p[0] - eb_m[1]) / (2.0 * eps_b),
        -(eb_p[1] - eb_m[0]) / (2.0 * eps_b),
        -(eb_p[2] - eb_m[3]) / (2.0 * eps_b),
        -(eb_p[3] - eb_m[2]) / (2.0 * eps_b),
    ])
    for k in range(4):
        assert abs(props_oh['magnetic_dipoles_rel'][k, 2] - fd_oh_mz[k]) < 1e-7

    # Finite B_z = 0.01 au KUGASSCF vs zero-field KR 4x4 Zeeman State Interaction!
    bz_fin = 0.01
    mf_oh_fin = scf.DHF(mol_oh).set(conv_tol=1e-13)
    apply_relativistic_fields_(mf_oh_fin, ext_fields={'B': [0.0, 0.0, bz_fin]})
    mf_oh_fin.run()
    mc_ku = KUGASSCF(mf_oh_fin, [4], [7], [7], ncore=1, nroots=4)
    mc_ku.kernel()
    assert mc_ku.converged

    mf_oh_4c0 = scf.DHF(mol_oh).set(conv_tol=1e-13).run()
    mc_kr0 = KRCASSCF(mf_oh_4c0, 4, 7, ncore=1, nroots=4)
    mc_kr0.kernel()
    p_kr0 = mc_kr0.compute_properties_and_si()
    H_zeeman_si = np.diag(mc_kr0.e_states) - bz_fin * p_kr0['magnetic_dipole_matrix'][:, :, 2]
    e_zeeman_si = np.linalg.eigvalsh(H_zeeman_si)
    # First-order Zeeman energies agree to O(B^2) (~5e-5 Ha 4c diamagnetic shift),
    # and linear Zeeman splittings agree to < 2e-5 Ha!
    assert np.max(np.abs(mc_ku.e_states - e_zeeman_si)) < 1e-4
    assert abs((mc_ku.e_states[3] - mc_ku.e_states[0]) - (e_zeeman_si[3] - e_zeeman_si[0])) < 2e-5

    wfx_ku = str(tmp_path / 'oh_4c_ku_bz001.wfx')
    exp_ku = export_krgasscf_wfx(wfx_ku, mc_ku)
    d_ku = read_wfx(wfx_ku)
    assert d_ku['relativistic_spinor']['kramers_mode'] == 'KU'
    assert exp_ku['spinor_orthonormality']['max_abs_err_spinor'] < 1e-13

    # HCl+ (STO-3G, 17e, 5 core pairs, 4 active pairs, 7e, 4 roots) + finite B_z = 0.01 KUGASSCF
    mol_hclp = gto.M(atom='Cl 0 0 0; H 0 0 2.4086', unit='Bohr', basis='sto-3g', charge=1, spin=1, verbose=0)
    mf_hclp = scf.DHF(mol_hclp).set(conv_tol=1e-13).run()
    mc_hclp = KRCASSCF(mf_hclp, 4, 7, ncore=5, nroots=4)
    mc_hclp.kernel()
    assert mc_hclp.converged
    assert abs(mc_hclp.e_states[1] - mc_hclp.e_states[0]) < 1e-12
    assert abs(mc_hclp.e_states[3] - mc_hclp.e_states[2]) < 1e-12
    # Heavy-atom Cl ^2Pi_{3/2} - ^2Pi_{1/2} spin-orbit splitting (~384 cm^-1 = 0.00175 Ha in minimal STO-3G 4c-DC)
    assert (mc_hclp.e_states[2] - mc_hclp.e_states[0]) > 1.5e-3


def test_multigas_hcl_ras_ngas3_and_corehole_l23_ngas4(tmp_path):
    '''4. Multi-GAS on HCl (R = 2.4086 Bohr, STO-3G):
    - N_GAS = 3 valence KRRASSCF (inter-GAS active-active rotations + Z-vector vs FD < 1e-7 au).
    - N_GAS = 4 Cl 2p_{1/2,3/2} L_{2,3} 1-core-hole KRGASSCF (12 spinor X-ray states).
    '''
    mol = gto.M(atom='Cl 0 0 0; H 0 0 2.4086', unit='Bohr', basis='sto-3g', verbose=0)

    # 4a. N_GAS = 3 KRRASSCF (7 spinor roots = S0 + complete 6-state 1 ^3Pi manifold) + Z-vector vs FD!
    mf_ras = scf.X2C(mol).set(conv_tol=1e-12).run()
    mc_ras0 = KRRASSCF(
        mf_ras, ras1_pairs=1, max_holes=2, ras2_pairs=3, ras3_pairs=1,
        max_particles=2, nelecas=8, ncore=5, nroots=7,
    )
    mc_ras0.kernel()
    assert mc_ras0.converged
    assert mc_ras0.n_gas == 3
    p_ras0 = mc_ras0.compute_properties_and_si()
    r_hcl, _, _ = compute_ao_electric_and_magnetic_dipoles(mol, mf_ras)
    rz_hcl = mc_ras0.mo_coeff.conj().T @ r_hcl[2] @ mc_ras0.mo_coeff
    nz_hcl = float((mol.atom_charges() * mol.atom_coords()[:, 2]).sum())
    fd_ras_muz = _finite_field_electric_dipoles_z(
        lambda ez: mc_ras0.solve_perturbed_mo(ez * rz_hcl, nuc_shift=-ez * nz_hcl).e_states,
        eps=1e-4,
    )
    assert abs(p_ras0['electric_dipoles_rel'][0, 2] - fd_ras_muz[0]) < 1e-7
    assert abs(np.mean(p_ras0['electric_dipoles_rel'][1:7, 2]) - np.mean(fd_ras_muz[1:7])) < 1e-7

    wfx_ras = str(tmp_path / 'hcl_ngas3_ras.wfx')
    export_krgasscf_wfx(wfx_ras, mc_ras0, props=p_ras0)
    d_ras = read_wfx(wfx_ras)
    assert d_ras['relativistic_spinor']['gas_spec']['n_gas'] == 3

    # 4b. N_GAS = 4 Cl 2p_{1/2,3/2} L_{2,3} 1-core-hole CVS-KRGASSCF in 2c-BP1e, 2c-X2C, and 4c-DHF!
    for mf_ch in (
        make_2c_bp1e_scf(mol, so_scale=1.0),
        mf_ras,
        scf.DHF(mol).set(conv_tol=1e-12).run(),
    ):
        mc_ch = KRGASSCF(
            mf_ch,
            n_kramers_pairs_per_gas=[3, 1, 3, 1],
            cum_elec_min=[5, 7, 13, 14],
            cum_elec_max=[5, 7, 13, 14],
            ncore=2,
            nroots=12,
            cvs_core_gas=(0,),
        )
        mc_ch.kernel()
        assert mc_ch.converged
        assert mc_ch.n_gas == 4
        # 8 L_3 (2p_{3/2}^-1 sigma*) states below 4 L_2 (2p_{1/2}^-1 sigma*) states by ~1.15 - 1.45 eV
        l3_l2_gap_ev = (mc_ch.e_states[8] - mc_ch.e_states[0]) * 27.211386245988
        assert 1.0 < l3_l2_gap_ev < 1.8

        wfx_ch = str(tmp_path / f'hcl_ngas4_l23_{mc_ch.hamiltonian_label}.wfx')
        exp_ch = export_krgasscf_wfx(wfx_ch, mc_ch)
        d_ch = read_wfx(wfx_ch)
        assert d_ch['relativistic_spinor']['gas_spec']['n_gas'] == 4
        assert d_ch['relativistic_spinor']['gas_spec']['cum_elec_max'] == [5, 7, 13, 14]
        assert exp_ch['scalar_orthonormality']['max_abs_err_ext'] < 1e-13
        assert exp_ch['spinor_orthonormality']['max_abs_err_spinor'] < 1e-13


def test_dirac_wfx_interoperability_when_available():
    '''5. Verify read_wfx & verify_wfx_spinor_orthonormality on DIRAC 4c/X2C WFX files.'''
    dirac_4c = os.environ.get('PYSCF_DIRAC_WFX_PATH', '')
    if not dirac_4c or not os.path.exists(dirac_4c):
        pytest.skip('DIRAC reference WFX not present on this machine')

    d = read_wfx(dirac_4c)
    chk_sc = verify_wfx_orthonormality(d, atol=1e-13)
    chk_sp = verify_wfx_spinor_orthonormality(d, atol=1e-13)
    assert chk_sc['passed']
    assert chk_sp['passed']

    # Cross-check PySCF 4c-KRCASSCF (Gaussian nucleus matching DIRAC default!) vs DIRAC energy
    mol = gto.M(atom='Li 0 0 0; H 0 0 3.015', unit='Bohr', basis='sto-3g', nucmod='G', verbose=0)
    mf = scf.DHF(mol).set(conv_tol=1e-13).run()
    mc = KRCASSCF(mf, 5, 2, ncore=1, nroots=1)
    mc.kernel()
    assert abs(mc.e_states[0] - d['energy_tot']) < 5e-6
