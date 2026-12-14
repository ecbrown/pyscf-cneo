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
State-resolved multicomponent RDM, natural-orbital, mass, spin/statistics,
and trace/moment helpers for PySCF CNEO wavefunctions.
'''

from functools import reduce
import numpy as np
import scipy.linalg

from pyscf import gto
from pyscf import lib
from pyscf import neo
from pyscf import scf
from pyscf.data import nist
from pyscf.fci import cistring


# Common nuclear spin and quantum-statistics defaults by element symbol (pure_symbol, rounded mass).
_NUCLEAR_SPIN_TABLE = {
    ('He', 4): (0.0, 'BOSON'),
    ('He', 3): (0.5, 'FERMION'),
    ('Li', 6): (1.0, 'BOSON'),
    ('Li', 7): (1.5, 'FERMION'),
    ('Be', 9): (1.5, 'FERMION'),
    ('B', 10): (3.0, 'BOSON'),
    ('B', 11): (1.5, 'FERMION'),
    ('C', 12): (0.0, 'BOSON'),
    ('C', 13): (0.5, 'FERMION'),
    ('N', 14): (1.0, 'BOSON'),
    ('N', 15): (0.5, 'FERMION'),
    ('O', 16): (0.0, 'BOSON'),
    ('O', 17): (2.5, 'FERMION'),
    ('F', 19): (0.5, 'FERMION'),
    ('Ne', 20): (0.0, 'BOSON'),
    ('Na', 23): (1.5, 'FERMION'),
    ('Mg', 24): (0.0, 'BOSON'),
    ('Al', 27): (2.5, 'FERMION'),
    ('Si', 28): (0.0, 'BOSON'),
    ('P', 31): (0.5, 'FERMION'),
    ('S', 32): (0.0, 'BOSON'),
    ('Cl', 35): (1.5, 'FERMION'),
    ('Cl', 37): (1.5, 'FERMION'),
    ('Br', 79): (1.5, 'FERMION'),
    ('I', 127): (2.5, 'FERMION'),
}


def _is_fci_neo_solver(obj):
    mod = getattr(type(obj), '__module__', '') or ''
    return (
        ('fci_n_resolution' in mod or 'fci_n_minus_2_resolution' in mod)
        and hasattr(obj, 'make_rdm1')
        and hasattr(obj, 'make_natorbs')
    )


def _is_qc_neo_solver(obj):
    from pyscf.neo.qc.qnuc import QC_NEO_BASE
    return isinstance(obj, QC_NEO_BASE)


def _is_neo_tddft(obj):
    from pyscf.neo import ctddft, tddft, tddft_slow
    return isinstance(obj, (tddft.TDDFT, ctddft.CTDDirect, tddft_slow.TDDirect))


def _is_neo_gasscf(obj):
    from pyscf.neo.gasscf import NEOGASSCF
    return isinstance(obj, NEOGASSCF)


def is_neo_object(obj):
    '''Return True if ``obj`` (or ``(obj, ref)``) is a CNEO Mole or solver.'''
    if isinstance(obj, tuple) and len(obj) == 2:
        return is_neo_object(obj[0]) or is_neo_object(obj[1])
    if isinstance(obj, (neo.Mole, neo.HF, neo.MP2)):
        return True
    if _is_qc_neo_solver(obj) or _is_fci_neo_solver(obj) or _is_neo_tddft(obj) or _is_neo_gasscf(obj):
        return True
    return False


def sorted_nuclear_keys(components):
    '''Return ``n{i}`` component keys sorted numerically by atom index ``i``.'''
    n_keys = [k for k in components if k.startswith('n')]
    return sorted(n_keys, key=lambda k: int(k[1:]))


def species_metadata_for_component(super_mol, key, comp_mol=None):
    '''Return exact isotope symbol, masses (amu & m_e), charge, spin, and statistics.'''
    if key == 'p':
        p_mol = comp_mol if comp_mol is not None else super_mol.components['p']
        return {
            'key': 'p',
            'atom_index': -1,
            'symbol': 'e+',
            'atom_symbol': 'e+',
            'atom_pure_symbol': 'e+',
            'mass_amu': float(nist.E_MASS / nist.ATOMIC_MASS),
            'mass_me': 1.0,
            'charge': 1.0,
            'spin': 0.5,
            'statistics': 'FERMION',
            'reference_coord_bohr': np.zeros(3, dtype=np.float64),
            'n_particles': float(sum(p_mol.nelec)),
        }

    if not key.startswith('n'):
        raise ValueError(f'Expected nuclear or positron component key, got {key!r}')

    n_mol = comp_mol if comp_mol is not None else super_mol.components[key]
    atom_index = int(getattr(n_mol, 'atom_index', int(key[1:])))
    raw_sym = super_mol.atom_symbol(atom_index)
    pure_sym = super_mol.atom_pure_symbol(atom_index)
    z_charge = float(super_mol.atom_charge(atom_index))
    mass_amu = float(super_mol.mass[atom_index])
    mass_me = float(mass_amu * nist.ATOMIC_MASS / nist.E_MASS)
    n_particles = float(getattr(n_mol, 'nnuc', 1.0))

    if 'H+' in raw_sym:
        sym, spin, stats = 'D+', 1.0, 'BOSON'
    elif 'H*' in raw_sym:
        sym, spin, stats = 'Mu+', 0.5, 'FERMION'
    elif 'H#' in raw_sym:
        sym, spin, stats = 'HeMu+', 0.5, 'FERMION'
    elif pure_sym == 'H':
        if abs(mass_amu - 2.014) < 0.1:
            sym, spin, stats = 'D+', 1.0, 'BOSON'
        elif abs(mass_amu - 3.016) < 0.1:
            sym, spin, stats = 'T+', 0.5, 'FERMION'
        else:
            sym, spin, stats = 'H+', 0.5, 'FERMION'
    else:
        a_mass = int(round(mass_amu + z_charge * nist.E_MASS / nist.ATOMIC_MASS))
        if (pure_sym, a_mass) in _NUCLEAR_SPIN_TABLE:
            spin, stats = _NUCLEAR_SPIN_TABLE[(pure_sym, a_mass)]
        elif a_mass % 2 == 0:
            spin, stats = 0.0, 'BOSON'
        else:
            spin, stats = 0.5, 'FERMION'
        z_int = int(round(z_charge))
        sym = f'{pure_sym}{z_int}+' if z_int > 1 else f'{pure_sym}+'

    return {
        'key': key,
        'atom_index': atom_index,
        'symbol': sym,
        'atom_symbol': raw_sym,
        'atom_pure_symbol': pure_sym,
        'mass_amu': mass_amu,
        'mass_me': mass_me,
        'charge': z_charge,
        'spin': float(spin),
        'statistics': stats,
        'reference_coord_bohr': np.asarray(super_mol.atom_coord(atom_index), dtype=np.float64),
        'n_particles': n_particles,
    }


def dm1_to_natural_orbitals(mol_comp, dm1_ao, lindep=1e-14):
    '''Diagonalize ``S^{1/2} D S^{1/2}`` to obtain orthonormal natural orbitals
    satisfying ``C^T S C = I`` and ``C diag(occ) C^T = D``.
    '''
    s1 = np.asarray(mol_comp.intor_symmetric('int1e_ovlp'), dtype=np.float64)
    dm = np.asarray(dm1_ao, dtype=np.float64)
    dm = 0.5 * (dm + dm.T)

    evals, evecs = scipy.linalg.eigh(s1)
    keep = evals > lindep
    ev_k = evals[keep]
    u_k = evecs[:, keep]
    s_half = (u_k * np.sqrt(ev_k)) @ u_k.T
    s_inv_half = u_k @ ((1.0 / np.sqrt(ev_k))[:, None] * u_k.T)

    dm_orth = s_half @ dm @ s_half
    dm_orth = 0.5 * (dm_orth + dm_orth.T)
    occ, vec_orth = scipy.linalg.eigh(dm_orth)
    order = np.argsort(occ)[::-1]
    occ = occ[order]
    no_coeff = s_inv_half @ vec_orth[:, order]
    # Re-orthogonalize once against S for machine precision
    s_no = no_coeff.T @ s1 @ no_coeff
    no_coeff = no_coeff @ (1.5 * np.eye(s_no.shape[0]) - 0.5 * s_no)
    return occ, no_coeff


def first_moment_bohr(mol_comp, dm1_ao):
    '''Compute first position moment ``Tr(r D)`` in Bohr (relative to origin).'''
    r_ints = np.asarray(mol_comp.intor_symmetric('int1e_r', comp=3), dtype=np.float64)
    dm = np.asarray(dm1_ao, dtype=np.float64)
    return np.einsum('xij,ji->x', r_ints, dm).astype(np.float64)


def _collapse_dm1_total(dm1_ao):
    arr = np.asarray(dm1_ao, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[0] == 2:
        return arr[0] + arr[1]
    return arr


def _recover_fci_solver_mf(solver, ref_obj=None):
    if ref_obj is not None and isinstance(ref_obj, neo.HF):
        return ref_obj
    closure = getattr(solver.make_rdm1, '__closure__', None)
    if closure:
        for cell in closure:
            val = cell.cell_contents
            if isinstance(val, neo.HF):
                return val
    raise ValueError(
        'Cannot recover parent neo.HF/CDFT object from fci_n_resolution solver; '
        'pass (solver, mf) tuple explicitly'
    )


def _same_spin_rdm2_fci(fcivec, index, norb, nparticle):
    '''Exact chemist-notation same-spin 2-RDM ``<a^+_p a^+_r a_s a_q>``
    for subsystem ``index`` of an ``fci_n_resolution`` wavefunction.
    '''
    n_p = int(norb[index])
    n_occ = int(nparticle[index])
    if n_occ < 2:
        return np.zeros((n_p, n_p, n_p, n_p), dtype=np.float64)
    ndim = len(norb)
    dim = [cistring.num_strings(norb[i], nparticle[i]) for i in range(ndim)]
    ci0 = np.asarray(fcivec, dtype=np.float64).reshape(dim)
    link_index = cistring.gen_linkstr_index(range(n_p), n_occ)
    t1 = np.zeros((n_p, n_p) + tuple(dim), dtype=np.float64)
    str0_idx = [slice(None)] * ndim
    str1_idx = [slice(None)] * ndim
    for str0, tab in enumerate(link_index):
        str0_idx[index] = str0
        c0_slice = ci0[tuple(str0_idx)]
        for a, i, str1, sign in tab:
            str1_idx[index] = str1
            t1[(a, i) + tuple(str1_idx)] += sign * c0_slice
    t1_flat = t1.reshape(n_p, n_p, -1)
    e_pq_rs = np.einsum('qpk,rsk->pqrs', t1_flat, t1_flat)
    from pyscf.neo import fci_n_resolution
    rdm1 = fci_n_resolution.make_rdm1(fcivec, index, norb, nparticle)
    delta = np.eye(n_p, dtype=np.float64)
    return e_pq_rs - np.einsum('qr,ps->pqrs', delta, rdm1)


def _qc_neo_2rdms(qc_solver, state_vec, c_no_e, s_e, motota, mototb, species_list, s_n_list):
    '''Compute electronic 2-RDM ``gamma_ee`` and electron-nucleus ``gamma_ea``
    tensors in natural-orbital representations for a ``QC_NEO_BASE`` solver.
    '''
    vec = np.asarray(state_vec, dtype=np.complex128).reshape(-1)
    n_q_e = int(qc_solver.n_qubit_e)
    create = qc_solver.create
    destroy = qc_solver.destroy

    # Map spin-orbitals to common electronic NO basis
    t_a = c_no_e.T @ s_e @ motota
    t_b = c_no_e.T @ s_e @ mototb
    t_e = np.asarray(t_a + t_b, dtype=np.float64)  # (n_e_no, n_qubit_e)

    a_set = set(int(x) for x in qc_solver.a_id)
    b_set = set(int(x) for x in qc_solver.b_id)
    ket_e = {}
    for p in range(n_q_e):
        for q in range(n_q_e):
            if (p in a_set and q in a_set) or (p in b_set and q in b_set):
                ket_e[(p, q)] = (create[0][p] @ (destroy[0][q] @ vec)).ravel()

    rdm1_e_so = np.asarray(qc_solver.make_rdm1_e(vec), dtype=np.complex128)
    ee_so = np.zeros((n_q_e, n_q_e, n_q_e, n_q_e), dtype=np.float64)
    for (p, q), _ in ket_e.items():
        bra_pq = ket_e[(q, p)].conj()
        for (r, s), ket_rs in ket_e.items():
            val = np.vdot(ket_e[(q, p)], ket_rs) if False else np.dot(bra_pq, ket_rs)
            if q == r:
                val -= rdm1_e_so[p, s]
            ee_so[p, q, r, s] = float(np.real(val))

    gamma_ee = np.einsum('ip,jq,kr,ls,pqrs->ijkl', t_e, t_e, t_e, t_e, ee_so, optimize=True)

    gamma_ea_list = []
    for k, sp in enumerate(species_list):
        c_n_mo = np.asarray(qc_solver.nuc_coeff[k], dtype=np.float64)
        c_n_no = np.asarray(sp['no_coeff'], dtype=np.float64)
        s_n = np.asarray(s_n_list[k], dtype=np.float64)
        t_n = c_n_no.T @ s_n @ c_n_mo  # (n_sp_no, n_q_p)
        n_q_p = int(qc_solver.n_qubit_p[k])
        ket_n = np.empty((n_q_p, n_q_p, vec.size), dtype=np.complex128)
        for a in range(n_q_p):
            for b in range(n_q_p):
                ket_n[a, b] = (create[k + 1][a] @ (destroy[k + 1][b] @ vec)).ravel()
        ea_so = np.zeros((n_q_e, n_q_e, n_q_p, n_q_p), dtype=np.float64)
        for (p, q), _ in ket_e.items():
            bra_pq = ket_e[(q, p)].conj()
            ea_so[p, q] = np.real(np.einsum('z,abz->ab', bra_pq, ket_n))
        # Transform to (i, j, mu, nu) then transpose to (i, mu, j, nu) matching aim_mc.c
        g_e_n = np.einsum('ip,jq,ua,vb,pqab->ijuv', t_e, t_e, t_n, t_n, ea_so, optimize=True)
        gamma_ea_list.append(np.ascontiguousarray(g_e_n.transpose(0, 2, 1, 3), dtype=np.float64))

    return np.ascontiguousarray(gamma_ee, dtype=np.float64), gamma_ea_list


def _assemble_cneo_state(
    super_mol,
    *,
    solver_class,
    model,
    root,
    n_roots,
    energy_tot,
    dm1_e_ao,
    mo_coeff_e,
    mo_occ_e,
    mo_ene_e,
    dm1_sp_ao_dict,
    mo_sp_dict=None,
    is_dft=False,
    pair_density_unavailable=False,
    xc_e=None,
    epc=None,
    lagrange_f=None,
    state_weights=None,
    state_ensemble=None,
    active_2rdm=None,
    active_orb_coeff=None,
    ncore_e=0,
    ncas_e=None,
    ext_mo_coeff=None,
    ext_dm1_mo=None,
    gamma_ea_by_key=None,
):
    e_mol = super_mol.components['e']
    s_e = np.asarray(e_mol.intor_symmetric('int1e_ovlp'), dtype=np.float64)
    dm1_e_tot = _collapse_dm1_total(dm1_e_ao)
    dm1_e_tot = 0.5 * (dm1_e_tot + dm1_e_tot.T)
    e_trace = float(np.trace(dm1_e_tot @ s_e))
    e_moment = first_moment_bohr(e_mol, dm1_e_tot)
    no_occ_e, no_coeff_e = dm1_to_natural_orbitals(e_mol, dm1_e_tot)

    is_unrestricted = (
        isinstance(dm1_e_ao, np.ndarray) and dm1_e_ao.ndim == 3 and dm1_e_ao.shape[0] == 2
    )
    if is_unrestricted:
        n_alpha = float(np.trace(dm1_e_ao[0] @ s_e))
        n_beta = float(np.trace(dm1_e_ao[1] @ s_e))
    else:
        n_alpha = 0.5 * (e_trace + float(e_mol.spin))
        n_beta = 0.5 * (e_trace - float(e_mol.spin))
    mult = int(round(abs(n_alpha - n_beta))) + 1

    electron = {
        'mol': e_mol,
        'ovlp': s_e,
        'dm1_ao': dm1_e_ao,
        'dm1_total_ao': dm1_e_tot,
        'is_unrestricted': is_unrestricted,
        'mo_coeff': mo_coeff_e,
        'mo_occ': mo_occ_e,
        'mo_energy': mo_ene_e,
        'no_coeff': no_coeff_e,
        'no_occ': no_occ_e,
        'n_electrons': e_trace,
        'n_alpha': n_alpha,
        'n_beta': n_beta,
        'mult': mult,
        'trace': e_trace,
        'first_moment_bohr': e_moment,
        'active_2rdm': active_2rdm,
        'active_orb_coeff': active_orb_coeff,
        'ncore_e': ncore_e,
        'ncas_e': ncas_e,
        'ext_mo_coeff': ext_mo_coeff,
        'ext_dm1_mo': ext_dm1_mo,
    }

    sp_keys = list(sorted_nuclear_keys(super_mol.components))
    if 'p' in super_mol.components:
        sp_keys.append('p')

    quantum_species = []
    tr_gamma_mc = e_trace
    for key in sp_keys:
        comp_mol = super_mol.components[key]
        meta = species_metadata_for_component(super_mol, key, comp_mol)
        s_s = np.asarray(comp_mol.intor_symmetric('int1e_ovlp'), dtype=np.float64)
        dm_s_raw = dm1_sp_ao_dict[key]
        dm_s = _collapse_dm1_total(dm_s_raw)
        dm_s = 0.5 * (dm_s + dm_s.T)
        tr_s = float(np.trace(dm_s @ s_s))
        mom_s = first_moment_bohr(comp_mol, dm_s)
        exp_pos = mom_s / tr_s if abs(tr_s) > 1e-14 else meta['reference_coord_bohr'].copy()

        if mo_sp_dict and key in mo_sp_dict and mo_sp_dict[key] is not None:
            no_occ_s, no_coeff_s = mo_sp_dict[key]
        else:
            no_occ_s, no_coeff_s = dm1_to_natural_orbitals(comp_mol, dm_s)

        gea = None if gamma_ea_by_key is None else gamma_ea_by_key.get(key)
        sp_entry = {
            **meta,
            'mol': comp_mol,
            'ovlp': s_s,
            'dm1_ao': dm_s_raw,
            'dm1_total_ao': dm_s,
            'no_coeff': no_coeff_s,
            'no_occ': no_occ_s,
            'trace': tr_s,
            'first_moment_bohr': mom_s,
            'expect_position_bohr': exp_pos,
            'gamma_ea': gea,
            'ea_n_e_orb': int(gea.shape[0]) if gea is not None else 0,
            'ea_n_sp_orb': int(gea.shape[1]) if gea is not None else 0,
        }
        quantum_species.append(sp_entry)
        tr_gamma_mc += tr_s / meta['mass_me']

    return {
        'super_mol': super_mol,
        'e_mol': e_mol,
        'solver_class': solver_class,
        'model': model,
        'root': int(root),
        'n_roots': int(n_roots),
        'energy_tot': float(energy_tot),
        'state_weights': state_weights,
        'state_ensemble': state_ensemble,
        'is_dft': bool(is_dft),
        'pair_density_unavailable': bool(pair_density_unavailable),
        'xc_e': xc_e,
        'epc': epc,
        'lagrange_f': lagrange_f,
        'electron': electron,
        'quantum_species': quantum_species,
        'tr_gamma_mc': float(tr_gamma_mc),
    }


def extract_cneo_state(obj, state=None, include_2rdm=True):
    '''Extract component RDMs, overlaps, exact isotope metadata, and optional
    2-RDMs for a CNEO SCF, DFT, CDFT, MP2, TDDFT, FCI, or QC-FCI object.
    '''
    ref_obj = None
    if isinstance(obj, tuple) and len(obj) == 2:
        obj, ref_obj = obj

    # 1. QC_NEO_BASE (QC_FCI_NEO, QC_CFCI_NEO, QC_UCC_NEO, QC_CUCC_NEO)
    if _is_qc_neo_solver(obj):
        from pyscf.neo.qc import lib as qc_lib
        from pyscf.neo.qc.elec import parse_mf_elec

        if obj.c is None:
            raise RuntimeError(f'{type(obj).__name__} has not been solved yet (obj.c is None)')
        mf = obj._scf
        super_mol = mf.mol
        c_mat = np.asarray(obj.c)
        if c_mat.ndim == 1:
            c_mat = c_mat[:, None]
        n_roots = int(c_mat.shape[1])
        root = 0 if state is None else int(state)
        if root < 0 or root >= n_roots:
            raise IndexError(f'Requested root {root} out of range [0, {n_roots})')
        state_vec = c_mat[:, root]
        e_arr = np.atleast_1d(np.real(obj.e))
        e_tot = float(e_arr[root])

        rdm1_e_so = np.asarray(obj.make_rdm1_e(state_vec))
        moa, mob, ea, eb, _, _, _, _ = parse_mf_elec(mf.mf_elec)
        motota, mototb, _ = qc_lib.mo_to_spinor(moa, mob, ea, eb)
        dm_ea = np.real(motota @ rdm1_e_so @ motota.conj().T)
        dm_eb = np.real(mototb @ rdm1_e_so @ mototb.conj().T)
        dm_ea = 0.5 * (dm_ea + dm_ea.T)
        dm_eb = 0.5 * (dm_eb + dm_eb.T)
        dm1_e_tot = dm_ea + dm_eb
        is_unres = not np.allclose(dm_ea, dm_eb, atol=1e-10)
        dm1_e_ao = np.stack([dm_ea, dm_eb], axis=0) if is_unres else dm1_e_tot

        e_mol = super_mol.components['e']
        s_e = np.asarray(e_mol.intor_symmetric('int1e_ovlp'), dtype=np.float64)
        no_occ_e, no_coeff_e = dm1_to_natural_orbitals(e_mol, dm1_e_tot)

        rdm1_n_list = obj.make_rdm1_n(state_vec)
        n_keys = sorted_nuclear_keys(super_mol.components)
        dm1_sp_ao = {}
        mo_sp = {}
        s_n_list = []
        sp_meta_tmp = []
        for k, key in enumerate(n_keys):
            comp_mol = super_mol.components[key]
            c_n = np.asarray(obj.nuc_coeff[k], dtype=np.float64)
            dm_n = np.real(c_n @ np.asarray(rdm1_n_list[k]) @ c_n.conj().T)
            dm_n = 0.5 * (dm_n + dm_n.T)
            dm1_sp_ao[key] = dm_n
            no_occ_n, no_coeff_n = dm1_to_natural_orbitals(comp_mol, dm_n)
            mo_sp[key] = (no_occ_n, no_coeff_n)
            s_n_list.append(np.asarray(comp_mol.intor_symmetric('int1e_ovlp'), dtype=np.float64))
            sp_meta_tmp.append({'no_coeff': no_coeff_n})

        gamma_ee = None
        gamma_ea_by_key = None
        pair_unavail = True
        can_2rdm = include_2rdm and hasattr(obj, 'create') and obj.create is not None and int(obj.n_qubit_e) <= 12
        if can_2rdm and type(obj).__name__ in ('QC_FCI_NEO', 'QC_CFCI_NEO'):
            gamma_ee, gea_list = _qc_neo_2rdms(
                obj, state_vec, no_coeff_e, s_e, motota, mototb, sp_meta_tmp, s_n_list
            )
            gamma_ea_by_key = {key: gea_list[k] for k, key in enumerate(n_keys)}
            pair_unavail = False

        return _assemble_cneo_state(
            super_mol,
            solver_class=type(obj).__name__,
            model=type(obj).__name__,
            root=root,
            n_roots=n_roots,
            energy_tot=e_tot,
            dm1_e_ao=dm1_e_ao,
            mo_coeff_e=no_coeff_e,
            mo_occ_e=no_occ_e,
            mo_ene_e=np.zeros(no_occ_e.size, dtype=np.float64),
            dm1_sp_ao_dict=dm1_sp_ao,
            mo_sp_dict=mo_sp,
            is_dft=False,
            pair_density_unavailable=pair_unavail,
            lagrange_f=getattr(obj, 'f', None),
            active_2rdm=gamma_ee,
            active_orb_coeff=no_coeff_e if gamma_ee is not None else None,
            gamma_ea_by_key=gamma_ea_by_key,
        )

    # 2. fci_n_resolution / fci_n_minus_2_resolution CISolver / CCISolver
    if _is_fci_neo_solver(obj):
        from pyscf.neo import fci_n_resolution
        if getattr(obj, 'c', None) is None:
            raise RuntimeError('CNEO FCI solver has not been solved yet (obj.c is None)')
        mf = _recover_fci_solver_mf(obj, ref_obj=ref_obj)
        super_mol = mf.mol
        c_list = obj.c if isinstance(obj.c, (list, tuple)) else [obj.c]
        e_arr = np.atleast_1d(np.real(obj.e))
        n_roots = len(c_list)
        root = 0 if state is None else int(state)
        if root < 0 or root >= n_roots:
            raise IndexError(f'Requested root {root} out of range [0, {n_roots})')
        fcivec = c_list[root]
        e_tot = float(e_arr[root])

        norb, nparticle = obj.make_rdm1.__defaults__[1:]
        dm_ea = np.asarray(obj.make_rdm1(0, fcivec=fcivec, ao_repr=True), dtype=np.float64)
        dm_eb = np.asarray(obj.make_rdm1(1, fcivec=fcivec, ao_repr=True), dtype=np.float64)
        dm_ea = 0.5 * (dm_ea + dm_ea.T)
        dm_eb = 0.5 * (dm_eb + dm_eb.T)
        dm1_e_tot = dm_ea + dm_eb
        is_unres = not np.allclose(dm_ea, dm_eb, atol=1e-10)
        dm1_e_ao = np.stack([dm_ea, dm_eb], axis=0) if is_unres else dm1_e_tot

        e_mol = super_mol.components['e']
        s_e = np.asarray(e_mol.intor_symmetric('int1e_ovlp'), dtype=np.float64)
        no_occ_e, no_coeff_e = dm1_to_natural_orbitals(e_mol, dm1_e_tot)

        n_keys = sorted_nuclear_keys(super_mol.components)
        dm1_sp_ao = {}
        mo_sp = {}
        for k, key in enumerate(n_keys):
            comp_mol = super_mol.components[key]
            dm_n = np.asarray(obj.make_rdm1(2 + k, fcivec=fcivec, ao_repr=True), dtype=np.float64)
            dm_n = 0.5 * (dm_n + dm_n.T)
            dm1_sp_ao[key] = dm_n
            mo_sp[key] = dm1_to_natural_orbitals(comp_mol, dm_n)

        gamma_ee = None
        gamma_ea_by_key = None
        pair_unavail = True
        if include_2rdm:
            moa = np.asarray(mf.mf_elec.mo_coeff[0], dtype=np.float64)
            mob = np.asarray(mf.mf_elec.mo_coeff[1], dtype=np.float64)
            ua = no_coeff_e.T @ s_e @ moa
            ub = no_coeff_e.T @ s_e @ mob
            g_aa = _same_spin_rdm2_fci(fcivec, 0, norb, nparticle)
            g_bb = _same_spin_rdm2_fci(fcivec, 1, norb, nparticle)
            g_ab = fci_n_resolution.make_rdm2(fcivec, 0, 1, norb, nparticle)
            g_ba = g_ab.transpose(2, 3, 0, 1)
            gamma_ee = (
                np.einsum('ip,jq,kr,ls,pqrs->ijkl', ua, ua, ua, ua, g_aa, optimize=True)
                + np.einsum('ip,jq,kr,ls,pqrs->ijkl', ub, ub, ub, ub, g_bb, optimize=True)
                + np.einsum('ip,jq,kr,ls,pqrs->ijkl', ua, ua, ub, ub, g_ab, optimize=True)
                + np.einsum('ip,jq,kr,ls,pqrs->ijkl', ub, ub, ua, ua, g_ba, optimize=True)
            )
            gamma_ee = np.ascontiguousarray(gamma_ee, dtype=np.float64)

            gamma_ea_by_key = {}
            for k, key in enumerate(n_keys):
                comp_mol = super_mol.components[key]
                s_n = np.asarray(comp_mol.intor_symmetric('int1e_ovlp'), dtype=np.float64)
                c_n_mo = np.asarray(mf.mf_nuc[k].mo_coeff, dtype=np.float64)
                c_n_no = mo_sp[key][1]
                un = c_n_no.T @ s_n @ c_n_mo
                g_an = fci_n_resolution.make_rdm2(fcivec, 0, 2 + k, norb, nparticle)
                g_bn = fci_n_resolution.make_rdm2(fcivec, 1, 2 + k, norb, nparticle)
                g_en = (
                    np.einsum('ip,jq,ua,vb,pqab->ijuv', ua, ua, un, un, g_an, optimize=True)
                    + np.einsum('ip,jq,ua,vb,pqab->ijuv', ub, ub, un, un, g_bn, optimize=True)
                )
                gamma_ea_by_key[key] = np.ascontiguousarray(g_en.transpose(0, 2, 1, 3), dtype=np.float64)
            pair_unavail = False

        is_c = isinstance(mf, neo.CDFT)
        return _assemble_cneo_state(
            super_mol,
            solver_class=type(obj).__name__,
            model='CNEO-FCI' if is_c else 'NEO-FCI',
            root=root,
            n_roots=n_roots,
            energy_tot=e_tot,
            dm1_e_ao=dm1_e_ao,
            mo_coeff_e=no_coeff_e,
            mo_occ_e=no_occ_e,
            mo_ene_e=np.zeros(no_occ_e.size, dtype=np.float64),
            dm1_sp_ao_dict=dm1_sp_ao,
            mo_sp_dict=mo_sp,
            is_dft=False,
            pair_density_unavailable=pair_unavail,
            lagrange_f=getattr(obj, 'f', None),
            active_2rdm=gamma_ee,
            active_orb_coeff=no_coeff_e if gamma_ee is not None else None,
            gamma_ea_by_key=gamma_ea_by_key,
        )

    # 3. neo.MP2
    if isinstance(obj, neo.MP2):
        mf = obj.mf
        super_mol = mf.mol
        dm_mf = mf.make_rdm1()
        dm1_e_ao = np.asarray(
            obj.mp_e.make_rdm1(ao_repr=True) if getattr(obj.mp_e, 't2', None) is not None else dm_mf['e'],
            dtype=np.float64,
        )
        e_mol = super_mol.components['e']
        no_occ_e, no_coeff_e = dm1_to_natural_orbitals(e_mol, _collapse_dm1_total(dm1_e_ao))
        dm1_sp_ao = {}
        mo_sp = {}
        for key in sorted_nuclear_keys(super_mol.components):
            dm1_sp_ao[key] = np.asarray(dm_mf[key], dtype=np.float64)
            comp_mf = mf.components[key]
            mo_sp[key] = (np.asarray(comp_mf.mo_occ, dtype=np.float64), np.asarray(comp_mf.mo_coeff, dtype=np.float64))
        if 'p' in super_mol.components:
            dm1_sp_ao['p'] = np.asarray(dm_mf['p'], dtype=np.float64)
        e_tot = float(mf.e_tot + getattr(obj.mp_e, 'e_corr', 0.0))
        return _assemble_cneo_state(
            super_mol,
            solver_class='MP2',
            model='CNEO-MP2',
            root=0,
            n_roots=1,
            energy_tot=e_tot,
            dm1_e_ao=dm1_e_ao,
            mo_coeff_e=no_coeff_e,
            mo_occ_e=no_occ_e,
            mo_ene_e=np.zeros(no_occ_e.size, dtype=np.float64),
            dm1_sp_ao_dict=dm1_sp_ao,
            mo_sp_dict=mo_sp,
            is_dft=False,
            pair_density_unavailable=True,
        )

    # 4. neo.TDDFT / neo.CTDDFT
    if _is_neo_tddft(obj):
        if getattr(obj, 'xy', None) is None:
            raise RuntimeError(f'{type(obj).__name__} has not been solved yet (obj.xy is None)')
        mf = obj._scf
        super_mol = mf.mol
        n_roots = len(obj.xy)
        root = 0 if state is None else int(state)
        if root < 0 or root >= n_roots:
            raise IndexError(f'Requested root {root} out of range [0, {n_roots})')

        dm_gs = mf.make_rdm1()
        xy_st = obj.xy[root]
        dm1_sp_ao = {}
        mo_sp = {}

        def _shift_rhf_dm(mo_c, mo_o, x_mat, y_mat, spin_fac):
            occ_idx = np.where(mo_o > 0)[0]
            vir_idx = np.where(mo_o == 0)[0]
            x_r = np.asarray(x_mat, dtype=np.float64)
            y_r = np.asarray(y_mat, dtype=np.float64)
            dm_oo = -(x_r @ x_r.T + y_r @ y_r.T) * spin_fac
            dm_vv = (x_r.T @ x_r + y_r.T @ y_r) * spin_fac
            c_o, c_v = mo_c[:, occ_idx], mo_c[:, vir_idx]
            return c_o @ dm_oo @ c_o.T + c_v @ dm_vv @ c_v.T

        if isinstance(xy_st, dict):
            # neo.TDDFT: dict per component
            xe, ye = xy_st['e']
            mo_ce, mo_oe = mf.mo_coeff['e'], np.asarray(mf.mo_occ['e'])
            if mo_oe.ndim == 2:
                dm_ea = np.asarray(dm_gs['e'][0], dtype=np.float64) + _shift_rhf_dm(mo_ce[0], mo_oe[0], xe[0], ye[0], 1.0)
                dm_eb = np.asarray(dm_gs['e'][1], dtype=np.float64) + _shift_rhf_dm(mo_ce[1], mo_oe[1], xe[1], ye[1], 1.0)
                dm1_e_ao = np.stack([dm_ea, dm_eb], axis=0)
            else:
                dm1_e_ao = np.asarray(dm_gs['e'], dtype=np.float64) + _shift_rhf_dm(mo_ce, mo_oe, xe, ye, 2.0)
            for key in sorted_nuclear_keys(super_mol.components):
                xn, yn = xy_st[key]
                dm1_sp_ao[key] = np.asarray(dm_gs[key], dtype=np.float64) + _shift_rhf_dm(
                    mf.mo_coeff[key], np.asarray(mf.mo_occ[key]), xn, yn, 1.0
                )
        else:
            # neo.CTDDFT: frozen nuclear orbitals, electronic (X, Y)
            xe, ye = xy_st
            mo_ce, mo_oe = mf.mo_coeff['e'], np.asarray(mf.mo_occ['e'])
            if mo_oe.ndim == 2:
                dm_ea = np.asarray(dm_gs['e'][0], dtype=np.float64) + _shift_rhf_dm(mo_ce[0], mo_oe[0], xe[0], ye[0], 1.0)
                dm_eb = np.asarray(dm_gs['e'][1], dtype=np.float64) + _shift_rhf_dm(mo_ce[1], mo_oe[1], xe[1], ye[1], 1.0)
                dm1_e_ao = np.stack([dm_ea, dm_eb], axis=0)
            else:
                dm1_e_ao = np.asarray(dm_gs['e'], dtype=np.float64) + _shift_rhf_dm(mo_ce, mo_oe, xe, ye, 2.0)
            for key in sorted_nuclear_keys(super_mol.components):
                dm1_sp_ao[key] = np.asarray(dm_gs[key], dtype=np.float64)

        e_mol = super_mol.components['e']
        no_occ_e, no_coeff_e = dm1_to_natural_orbitals(e_mol, _collapse_dm1_total(dm1_e_ao))
        e_tot = float(mf.e_tot + np.real(obj.e[root]))
        return _assemble_cneo_state(
            super_mol,
            solver_class=type(obj).__name__,
            model=f'CNEO-{type(obj).__name__}',
            root=root,
            n_roots=n_roots,
            energy_tot=e_tot,
            dm1_e_ao=dm1_e_ao,
            mo_coeff_e=no_coeff_e,
            mo_occ_e=no_occ_e,
            mo_ene_e=np.zeros(no_occ_e.size, dtype=np.float64),
            dm1_sp_ao_dict=dm1_sp_ao,
            mo_sp_dict=mo_sp,
            is_dft=isinstance(mf, neo.KS),
            pair_density_unavailable=True,
            lagrange_f=getattr(mf, 'f', None),
        )

    # 5. neo.HF / neo.KS / neo.CDFT
    if isinstance(obj, neo.HF):
        mf = obj
        super_mol = mf.mol
        dm = mf.make_rdm1()
        mf_e = mf.components['e']
        is_ks = isinstance(mf, neo.KS)
        xc_e = getattr(mf, 'xc_e', 'HF') if is_ks else 'HF'
        epc = getattr(mf, 'epc', None) if is_ks else None
        is_dft = bool(is_ks and (epc is not None or str(xc_e).upper() != 'HF'))

        if isinstance(mf, neo.CDFT):
            model = 'CNEO-CDFT'
        elif is_ks:
            model = 'CNEO-KS'
        else:
            model = 'CNEO-HF'

        dm1_sp_ao = {}
        mo_sp = {}
        for key in sorted_nuclear_keys(super_mol.components):
            comp_mf = mf.components[key]
            dm1_sp_ao[key] = np.asarray(dm[key], dtype=np.float64)
            mo_sp[key] = (np.asarray(comp_mf.mo_occ, dtype=np.float64), np.asarray(comp_mf.mo_coeff, dtype=np.float64))
        if 'p' in super_mol.components:
            dm1_sp_ao['p'] = np.asarray(dm['p'], dtype=np.float64)
            comp_p = mf.components['p']
            if isinstance(comp_p, scf.uhf.UHF):
                no_p, co_p = dm1_to_natural_orbitals(super_mol.components['p'], _collapse_dm1_total(dm['p']))
                mo_sp['p'] = (no_p, co_p)
            else:
                mo_sp['p'] = (np.asarray(comp_p.mo_occ, dtype=np.float64), np.asarray(comp_p.mo_coeff, dtype=np.float64))

        return _assemble_cneo_state(
            super_mol,
            solver_class=type(mf).__name__,
            model=model,
            root=0,
            n_roots=1,
            energy_tot=float(getattr(mf, 'e_tot', 0.0)),
            dm1_e_ao=dm['e'],
            mo_coeff_e=mf_e.mo_coeff,
            mo_occ_e=mf_e.mo_occ,
            mo_ene_e=mf_e.mo_energy,
            dm1_sp_ao_dict=dm1_sp_ao,
            mo_sp_dict=mo_sp,
            is_dft=is_dft,
            pair_density_unavailable=is_dft,
            xc_e=xc_e,
            epc=epc,
            lagrange_f=getattr(mf, 'f', None),
        )

    # 6. neo.gasscf.NEOGASSCF / CNEOGASSCF
    if _is_neo_gasscf(obj):
        if getattr(obj, 'ci', None) is None:
            raise RuntimeError(f'{type(obj).__name__} has not been solved yet (obj.ci is None)')
        super_mol = obj.mol
        e_mol = super_mol.components['e']
        n_roots = len(obj.ci)
        if state is not None:
            root = int(state)
            if root < 0 or root >= n_roots:
                raise IndexError(f'Requested root {root} out of range [0, {n_roots})')
            e_tot = float(obj.e_states[root])
        else:
            root = 0
            e_tot = float(obj.e_tot)

        dm1_e_ao = obj.make_rdm1_e(state=state, ao_repr=True)
        d1_e_mo = obj.make_rdm1_e(state=state, ao_repr=False)
        c_e = np.asarray(obj.mo_coeff['e'], dtype=np.float64)
        s_e = np.asarray(e_mol.intor_symmetric('int1e_ovlp'), dtype=np.float64)
        no_occ_e, no_coeff_e = dm1_to_natural_orbitals(e_mol, dm1_e_ao)

        nc_e, na_e = int(obj.ncore_e), int(obj.ncas_e)
        dm1_sp_ao = {}
        mo_sp = {}
        for key in obj.sp_keys:
            comp_mol = super_mol.components[key]
            dm_s = obj.make_rdm1_sp(key, state=state, ao_repr=True)
            dm1_sp_ao[key] = dm_s
            mo_sp[key] = dm1_to_natural_orbitals(comp_mol, dm_s)

        gamma_ee = None
        gamma_ea_by_key = None
        pair_unavail = True
        if include_2rdm:
            gamma_ee = np.ascontiguousarray(obj.make_rdm2_e(state=state), dtype=np.float64)
            gamma_ea_by_key = {}
            n_ext_e = nc_e + na_e
            u_e = no_coeff_e.T @ s_e @ c_e[:, :n_ext_e]
            d1_e_ext = d1_e_mo[:n_ext_e, :n_ext_e]
            for key in obj.sp_keys:
                comp_mol = super_mol.components[key]
                s_s = np.asarray(comp_mol.intor_symmetric('int1e_ovlp'), dtype=np.float64)
                c_s = np.asarray(obj.mo_coeff[key], dtype=np.float64)
                nc_s, na_s = int(obj.ncore_sp[key]), int(obj.ncas_sp[key])
                n_ext_s = nc_s + na_s
                c_s_no = mo_sp[key][1]
                u_s = c_s_no.T @ s_s @ c_s[:, :n_ext_s]

                d1_s_ext = obj.make_rdm1_sp(key, state=state, ao_repr=False)[:n_ext_s, :n_ext_s]
                g2_en_act = np.asarray(obj.make_rdm2_en(key, state=state), dtype=np.float64)
                g2_en_ext = np.zeros((n_ext_e, n_ext_e, n_ext_s, n_ext_s), dtype=np.float64)
                if nc_e > 0:
                    eye_ce = np.eye(nc_e, dtype=np.float64)
                    g2_en_ext[:nc_e, :nc_e, :, :] += 2.0 * np.einsum('ij,ab->ijab', eye_ce, d1_s_ext)
                if nc_s > 0 and na_e > 0:
                    eye_cs = np.eye(nc_s, dtype=np.float64)
                    g2_en_ext[nc_e:, nc_e:, :nc_s, :nc_s] += np.einsum('pq,ab->pqab', d1_e_ext[nc_e:, nc_e:], eye_cs)
                if na_e > 0 and na_s > 0:
                    g2_en_ext[nc_e:, nc_e:, nc_s:, nc_s:] = g2_en_act

                g_en_no = np.einsum(
                    'Ip,Jq,Aa,Bb,pqab->IJAB', u_e, u_e, u_s, u_s, g2_en_ext, optimize=True
                )
                gamma_ea_by_key[key] = np.ascontiguousarray(g_en_no.transpose(0, 2, 1, 3), dtype=np.float64)
            pair_unavail = False

        state_ensemble = None
        if n_roots > 1 and getattr(obj, 'e_states', None) is not None:
            state_ensemble = [
                {
                    'state_idx': k + 1,
                    'mult': int(e_mol.spin) + 1,
                    'irrep_id': 1,
                    'weight': float(obj.weights[k]),
                    'energy': float(obj.e_states[k]),
                    'label': f'Root_{k + 1}',
                }
                for k in range(n_roots)
            ]

        prefix = 'CNEO' if getattr(obj, 'cneo', False) else 'NEO'
        sa_tag = 'SA-GASSCF' if n_roots > 1 else 'GASSCF'
        return _assemble_cneo_state(
            super_mol,
            solver_class=type(obj).__name__,
            model=f'{prefix}-{sa_tag}',
            root=root,
            n_roots=n_roots,
            energy_tot=e_tot,
            dm1_e_ao=dm1_e_ao,
            mo_coeff_e=c_e,
            mo_occ_e=np.diag(d1_e_mo),
            mo_ene_e=np.zeros(c_e.shape[1], dtype=np.float64),
            dm1_sp_ao_dict=dm1_sp_ao,
            mo_sp_dict=mo_sp,
            is_dft=False,
            pair_density_unavailable=pair_unavail,
            lagrange_f=getattr(obj, 'f', None) if getattr(obj, 'cneo', False) else None,
            state_weights=np.asarray(obj.weights, dtype=np.float64) if n_roots > 1 else None,
            state_ensemble=state_ensemble,
            active_2rdm=gamma_ee,
            active_orb_coeff=c_e[:, nc_e:nc_e + na_e] if gamma_ee is not None else None,
            ncore_e=nc_e,
            ncas_e=na_e,
            ext_mo_coeff=c_e,
            ext_dm1_mo=d1_e_mo,
            gamma_ea_by_key=gamma_ea_by_key,
        )

    raise TypeError(f'Unsupported CNEO object for aim_rdm: {type(obj)!r}')
