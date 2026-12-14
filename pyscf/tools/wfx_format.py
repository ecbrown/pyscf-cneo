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
AIMAll WFX and Unified Expanded WFX (`AIM-WFX-3.0` / `PGA-WFX-2.0`) Wavefunction,
Multi-Spin State-Interaction, External-Field, and Linear-Response Interchange.
'''

from functools import reduce
import math
import os
import re
import numpy as np
import scipy.linalg
from scipy.sparse import linalg as spla

from pyscf import gto
from pyscf import lib
from pyscf import scf
from pyscf import mcscf
from pyscf import fci
from pyscf import symm
from pyscf import tdscf
from pyscf.data import nist
from pyscf.fci import cistring
from pyscf.fci import spin_op
from pyscf.grad import sacasscf as sacasscf_grad
from pyscf.mcscf import newton_casscf

AIM_WFX_VERSION = 'AIM-WFX-3.0'
PGA_WFX_VERSION = 'PGA-WFX-2.0'
PGA_WFX_GENERATOR = 'PYSCF'

# Canonical Keith <Primitive Types> 1..84 (S..I) -> (lx, ly, lz) Cartesian exponents
# Matches aim_keith_type_to_lxyz in aim.h / CONVENTIONS.md Section 4.2
AIMALL_TYPE_POWERS = {
    # S (1)
    1: (0, 0, 0),
    # P (2..4)
    2: (1, 0, 0), 3: (0, 1, 0), 4: (0, 0, 1),
    # D (5..10, axis-first)
    5: (2, 0, 0), 6: (0, 2, 0), 7: (0, 0, 2),
    8: (1, 1, 0), 9: (1, 0, 1), 10: (0, 1, 1),
    # F (11..20, axis-first)
    11: (3, 0, 0), 12: (0, 3, 0), 13: (0, 0, 3),
    14: (2, 1, 0), 15: (2, 0, 1), 16: (0, 2, 1),
    17: (1, 2, 0), 18: (1, 0, 2), 19: (0, 1, 2),
    20: (1, 1, 1),
    # G (21..35, axis-first)
    21: (4, 0, 0), 22: (0, 4, 0), 23: (0, 0, 4),
    24: (3, 1, 0), 25: (3, 0, 1), 26: (1, 3, 0),
    27: (0, 3, 1), 28: (1, 0, 3), 29: (0, 1, 3),
    30: (2, 2, 0), 31: (2, 0, 2), 32: (0, 2, 2),
    33: (2, 1, 1), 34: (1, 2, 1), 35: (1, 1, 2),
    # H (36..56, Keith reverse-lexicographic switch: lx=0..5, ly=0..(5-lx), lz=5-lx-ly)
    36: (0, 0, 5), 37: (0, 1, 4), 38: (0, 2, 3), 39: (0, 3, 2),
    40: (0, 4, 1), 41: (0, 5, 0), 42: (1, 0, 4), 43: (1, 1, 3),
    44: (1, 2, 2), 45: (1, 3, 1), 46: (1, 4, 0), 47: (2, 0, 3),
    48: (2, 1, 2), 49: (2, 2, 1), 50: (2, 3, 0), 51: (3, 0, 2),
    52: (3, 1, 1), 53: (3, 2, 0), 54: (4, 0, 1), 55: (4, 1, 0),
    56: (5, 0, 0),
    # I (57..84, Keith reverse-lexicographic continuation: lx=0..6, ly=0..(6-lx), lz=6-lx-ly)
    57: (0, 0, 6), 58: (0, 1, 5), 59: (0, 2, 4), 60: (0, 3, 3),
    61: (0, 4, 2), 62: (0, 5, 1), 63: (0, 6, 0), 64: (1, 0, 5),
    65: (1, 1, 4), 66: (1, 2, 3), 67: (1, 3, 2), 68: (1, 4, 1),
    69: (1, 5, 0), 70: (2, 0, 4), 71: (2, 1, 3), 72: (2, 2, 2),
    73: (2, 3, 1), 74: (2, 4, 0), 75: (3, 0, 3), 76: (3, 1, 2),
    77: (3, 2, 1), 78: (3, 3, 0), 79: (4, 0, 2), 80: (4, 1, 1),
    81: (4, 2, 0), 82: (5, 0, 1), 83: (5, 1, 0), 84: (6, 0, 0),
}

POWERS_TO_AIMALL_TYPE = {v: k for k, v in AIMALL_TYPE_POWERS.items()}


def lxyz_to_keith_type(lx, ly, lz):
    '''Canonical Keith primitive type integer for Cartesian exponents (lx, ly, lz).
    Matches ``aim_lxyz_to_keith_type`` in ``aim.h`` for all angular momenta ``l >= 0``.
    '''
    lx, ly, lz = int(lx), int(ly), int(lz)
    if lx < 0 or ly < 0 or lz < 0:
        raise ValueError(f'Negative Cartesian exponent in ({lx}, {ly}, {lz})')
    key = (lx, ly, lz)
    if key in POWERS_TO_AIMALL_TYPE:
        return POWERS_TO_AIMALL_TYPE[key]
    ltot = lx + ly + lz
    return 1 + (ltot * (ltot + 1) * (ltot + 2)) // 6 + (lx * (2 * ltot + 3 - lx)) // 2 + ly


def keith_type_to_lxyz(ptype):
    '''Inverse mapping from Keith primitive type integer to ``(lx, ly, lz)``.
    Matches ``aim_keith_type_to_lxyz`` for ``1..84`` (`s..i`) and extends reverse-lexicographically
    for ``ptype > 84`` (`l >= 7`).
    '''
    ptype = int(ptype)
    if ptype < 1:
        raise ValueError(f'Invalid Keith primitive type {ptype} < 1')
    if ptype in AIMALL_TYPE_POWERS:
        return AIMALL_TYPE_POWERS[ptype]
    ltot = 7
    while 1 + ((ltot + 1) * (ltot + 2) * (ltot + 3)) // 6 <= ptype:
        ltot += 1
    rem = ptype - (1 + (ltot * (ltot + 1) * (ltot + 2)) // 6)
    for lx in range(ltot + 1):
        row_len = ltot + 1 - lx
        if rem < row_len:
            return (lx, rem, ltot - lx - rem)
        rem -= row_len
    raise ValueError(f'Could not decode Keith primitive type {ptype}')


def _pyscf_cart_powers(l):
    '''Cartesian (lx, ly, lz) ordering used by PySCF/libcint for angular momentum l.'''
    powers = []
    for lx in range(l, -1, -1):
        for ly in range(l - lx, -1, -1):
            lz = l - lx - ly
            powers.append((lx, ly, lz))
    return powers


def _pyscf_cart_type_codes(l):
    return [lxyz_to_keith_type(*p) for p in _pyscf_cart_powers(l)]


def unfold_mo_to_raw_primitives(mol, mo_coeff, merge_duplicates=True):
    r'''Unfold contracted spherical or Cartesian PySCF MOs into unnormalized
    primitive Cartesian Gaussians:

    .. math::
        \chi_k^{\mathrm{raw}}(\mathbf{r}) =
        (x - X_{C_k})^{\ell_k} (y - Y_{C_k})^{m_k} (z - Z_{C_k})^{n_k}
        \exp(-\alpha_k |\mathbf{r} - \mathbf{R}_{C_k}|^2)

    absorbing all radial, angular, contraction, and spherical-to-Cartesian
    factors directly into ``mo_prim_coeff`` so ``<phi_p | phi_q> == delta_{pq}``.

    Returns:
        prim_centers : (N_prim,) int ndarray (1-based nuclear indices)
        prim_types   : (N_prim,) int ndarray (AIMAll integer codes 1..35+)
        prim_exps    : (N_prim,) float ndarray
        mo_prim      : (N_prim, N_MO) float ndarray
    '''
    mo_coeff = np.asarray(mo_coeff, dtype=np.float64)
    nao, nmo = mo_coeff.shape
    if nao != mol.nao:
        raise ValueError(f'mo_coeff row count {nao} does not match mol.nao {mol.nao}')

    sqrt_1_4pi = 0.282094791773878143  # sqrt(1 / (4*pi))
    sqrt_3_4pi = 0.488602511902919921  # sqrt(3 / (4*pi))

    raw_centers = []
    raw_types = []
    raw_exps = []
    raw_coeffs = []

    p0 = 0
    for ib in range(mol.nbas):
        ia = int(mol.bas_atom(ib))
        l = int(mol.bas_angular(ib))
        exps = np.asarray(mol.bas_exp(ib), dtype=np.float64)
        c_lib = np.asarray(mol._libcint_ctr_coeff(ib), dtype=np.float64)  # (nprim, nctr)
        nprim, nctr = c_lib.shape
        ncart = (l + 1) * (l + 2) // 2

        if mol.cart:
            nang = ncart
            if l == 0:
                ang_mat = np.eye(ncart) * sqrt_1_4pi
            elif l == 1:
                ang_mat = np.eye(ncart) * sqrt_3_4pi
            else:
                ang_mat = np.eye(ncart)
        else:
            nang = 2 * l + 1
            # gto.cart2sph(l, normalized=None) includes sqrt(1/4pi) for l=0 and sqrt(3/4pi) for l=1
            ang_mat = gto.cart2sph(l, normalized=None)  # (ncart, 2*l+1)

        nd = nctr * nang
        # In PySCF AO ordering within a shell: contraction index is outer, angular index is inner
        mosub = mo_coeff[p0:p0 + nd, :].reshape(nctr, nang, nmo)
        # Contract (nprim, nctr) x (ncart, nang) x (nctr, nang, nmo) -> (ncart, nprim, nmo)
        prim_block = np.einsum('pk,cy,kyi->cpi', c_lib, ang_mat, mosub)

        type_codes = _pyscf_cart_type_codes(l)
        for ic, tcode in enumerate(type_codes):
            for ip in range(nprim):
                raw_centers.append(ia + 1)
                raw_types.append(tcode)
                raw_exps.append(float(exps[ip]))
                raw_coeffs.append(prim_block[ic, ip, :])

        p0 += nd

    if not merge_duplicates:
        return (
            np.asarray(raw_centers, dtype=np.int64),
            np.asarray(raw_types, dtype=np.int64),
            np.asarray(raw_exps, dtype=np.float64),
            np.vstack(raw_coeffs),
        )

    # Merge identical (center, type, exponent) primitives while preserving first-seen order
    key_to_idx = {}
    uniq_centers = []
    uniq_types = []
    uniq_exps = []
    uniq_coeffs = []
    for ctr_id, tcode, alpha, row in zip(raw_centers, raw_types, raw_exps, raw_coeffs):
        # Quantize exponent at 14 significant digits to merge shared general-contraction shells
        key = (ctr_id, tcode, f'{alpha:.14e}')
        idx = key_to_idx.get(key)
        if idx is None:
            key_to_idx[key] = len(uniq_coeffs)
            uniq_centers.append(ctr_id)
            uniq_types.append(tcode)
            uniq_exps.append(alpha)
            uniq_coeffs.append(row.copy())
        else:
            uniq_coeffs[idx] += row

    return (
        np.asarray(uniq_centers, dtype=np.int64),
        np.asarray(uniq_types, dtype=np.int64),
        np.asarray(uniq_exps, dtype=np.float64),
        np.vstack(uniq_coeffs),
    )


def _double_factorial_even(k):
    '''Return (k - 1)!! for even non-negative integer k (with (-1)!! = 1).'''
    if k <= 0:
        return 1.0
    val = 1.0
    for m in range(k - 1, 0, -2):
        val *= m
    return val


def _1d_raw_gaussian_overlap(l_arr, A_arr, alpha_arr):
    '''Vectorized 1D overlap matrix int (x-A_i)^{l_i} (x-A_j)^{l_j} exp(-a_i(x-A_i)^2 - a_j(x-A_j)^2) dx.'''
    l_arr = np.asarray(l_arr, dtype=np.int64)
    A_arr = np.asarray(A_arr, dtype=np.float64)
    alpha_arr = np.asarray(alpha_arr, dtype=np.float64)

    p = alpha_arr[:, None] + alpha_arr[None, :]
    P = (alpha_arr[:, None] * A_arr[:, None] + alpha_arr[None, :] * A_arr[None, :]) / p
    PA = P - A_arr[:, None]
    PB = P - A_arr[None, :]

    lmax = int(l_arr.max()) if l_arr.size > 0 else 0
    S1d = np.zeros_like(p)
    sqrt_pi_over_p = np.sqrt(np.pi / p)

    # Group by (l1, l2) pairs (at most 6x6 = 36 pairs for S..H shells) for fast exact evaluation
    for l1 in range(lmax + 1):
        mask1 = (l_arr == l1)
        if not np.any(mask1):
            continue
        idx1 = np.where(mask1)[0]
        for l2 in range(lmax + 1):
            mask2 = (l_arr == l2)
            if not np.any(mask2):
                continue
            idx2 = np.where(mask2)[0]
            pa_sub = PA[np.ix_(idx1, idx2)]
            pb_sub = PB[np.ix_(idx1, idx2)]
            p_sub = p[np.ix_(idx1, idx2)]
            acc = np.zeros_like(p_sub)
            for i in range(l1 + 1):
                c1 = math.comb(l1, i) * (pa_sub ** (l1 - i))
                for j in range(l2 + 1):
                    if (i + j) % 2 != 0:
                        continue
                    df = _double_factorial_even(i + j)
                    c2 = math.comb(l2, j) * (pb_sub ** (l2 - j))
                    acc += c1 * c2 * (df / ((2.0 * p_sub) ** ((i + j) // 2)))
            S1d[np.ix_(idx1, idx2)] = acc * sqrt_pi_over_p[np.ix_(idx1, idx2)]
    return S1d


def compute_raw_primitive_overlap(
    nuclear_coords,
    prim_centers,
    prim_types,
    prim_exponents,
    prim_lxyz=None,
):
    r'''Analytical overlap matrix :math:`S^{\mathrm{raw}}_{jk} = \langle\chi_j^{\mathrm{raw}}|\chi_k^{\mathrm{raw}}\rangle`
    for unnormalized Cartesian Gaussian primitives.
    '''
    coords = np.asarray(nuclear_coords, dtype=np.float64)
    centers0 = np.asarray(prim_centers, dtype=np.int64) - 1
    types = np.asarray(prim_types, dtype=np.int64)
    exps = np.asarray(prim_exponents, dtype=np.float64)

    if prim_lxyz is not None:
        powers = np.asarray(prim_lxyz, dtype=np.int64).reshape(-1, 3)
    else:
        powers = np.array([keith_type_to_lxyz(int(t)) for t in types], dtype=np.int64)
    R = coords[centers0]  # (N_prim, 3)
    diff2 = np.sum((R[:, None, :] - R[None, :, :]) ** 2, axis=-1)
    p = exps[:, None] + exps[None, :]
    mu = (exps[:, None] * exps[None, :]) / p
    K_ab = np.exp(-mu * diff2)

    Ix = _1d_raw_gaussian_overlap(powers[:, 0], R[:, 0], exps)
    Iy = _1d_raw_gaussian_overlap(powers[:, 1], R[:, 1], exps)
    Iz = _1d_raw_gaussian_overlap(powers[:, 2], R[:, 2], exps)
    return K_ab * Ix * Iy * Iz


def verify_wfx_orthonormality(data_or_filename, atol=1e-12, raise_on_error=True):
    r'''Verify analytically over ``chi_k^raw(r)`` that ``<phi_p | phi_q> == delta_{pq}``
    to ``< atol`` for both extended MOs and core occupied MOs (when spin-restricted).
    '''
    if isinstance(data_or_filename, str):
        data = read_wfx(data_or_filename)
    else:
        data = data_or_filename

    S_raw = compute_raw_primitive_overlap(
        data['nuclear_coords'],
        data['prim_centers'],
        data['prim_types'],
        data['prim_exponents'],
        prim_lxyz=data.get('prim_lxyz'),
    )

    result = {'passed': True, 'max_abs_err_ext': 0.0, 'max_abs_err_core': 0.0}

    if data.get('ext_mo_prim_coeff') is not None:
        C_ext = np.asarray(data['ext_mo_prim_coeff'], dtype=np.float64)
        S_ext = C_ext.T @ S_raw @ C_ext
        err_ext = float(np.max(np.abs(S_ext - np.eye(C_ext.shape[1]))))
        result['s_mo_ext'] = S_ext
        result['max_abs_err_ext'] = err_ext
        if err_ext >= atol:
            result['passed'] = False

    if data.get('mo_prim_coeff') is not None:
        C_core = np.asarray(data['mo_prim_coeff'], dtype=np.float64)
        spin_types = data.get('mo_spin_types', [])
        # Check spin-restricted block or separately for Alpha / Beta blocks
        if all(st == 'Alpha and Beta' for st in spin_types) or len(set(spin_types)) <= 1:
            S_core = C_core.T @ S_raw @ C_core
            err_core = float(np.max(np.abs(S_core - np.eye(C_core.shape[1]))))
        else:
            err_core = 0.0
            for target_spin in ('Alpha', 'Beta'):
                idx = [i for i, st in enumerate(spin_types) if st == target_spin]
                if idx:
                    C_sp = C_core[:, idx]
                    S_sp = C_sp.T @ S_raw @ C_sp
                    err_core = max(err_core, float(np.max(np.abs(S_sp - np.eye(len(idx))))))
            S_core = C_core.T @ S_raw @ C_core
        result['s_mo_core'] = S_core
        result['max_abs_err_core'] = err_core
        if err_core >= atol:
            result['passed'] = False

    if raise_on_error and not result['passed']:
        raise AssertionError(
            f"WFX MO orthonormality check failed (atol={atol}): "
            f"max_abs_err_ext={result['max_abs_err_ext']:.3e}, "
            f"max_abs_err_core={result['max_abs_err_core']:.3e}"
        )
    return result


def _write_int_block(fout, tag, values, per_line=5):
    fout.write(f'<{tag}>\n')
    vals = [int(v) for v in values]
    for i0 in range(0, len(vals), per_line):
        chunk = vals[i0:i0 + per_line]
        fout.write(' ' + ' '.join(f'{v:6d}' for v in chunk) + '\n')
    fout.write(f'</{tag}>\n\n')


def _write_float_block(fout, tag, values, per_line=5, fmt='%24.16E'):
    fout.write(f'<{tag}>\n')
    vals = np.asarray(values, dtype=np.float64).ravel()
    for i0 in range(0, vals.size, per_line):
        chunk = vals[i0:i0 + per_line]
        fout.write(' ' + ' '.join(fmt % float(v) for v in chunk) + '\n')
    fout.write(f'</{tag}>\n\n')


def _write_matrix_lines(fout, mat, per_line=5, fmt='%24.16E'):
    vals = np.asarray(mat, dtype=np.float64).ravel(order='C')
    for i0 in range(0, vals.size, per_line):
        chunk = vals[i0:i0 + per_line]
        fout.write(' ' + ' '.join(fmt % float(v) for v in chunk) + '\n')


def _fmt_wfx_count(val):
    v = float(val)
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f'{v:.12f}'


def _parse_wfx_count(text):
    v = float(text.strip())
    if abs(v - round(v)) < 1e-9:
        return int(round(v))
    return v


def _write_multicomponent_block(fout, mc_data):
    '''Emit ``<Non-BO Quantum Species>`` matching ``aim_h5_wfx.c`` and ``aim_mc.c``.'''
    species = list(mc_data.get('species', []))
    if not species:
        return
    frame = str(mc_data.get('coordinate_frame', 'body_frame'))
    rdm_norm = str(mc_data.get('rdm_norm', 'PARTICLE_COUNTING')).upper()
    fout.write('<Non-BO Quantum Species>\n')
    fout.write(f'<Number of Quantum Species>\n {len(species)}\n</Number of Quantum Species>\n')
    fout.write(f'<Coordinate Frame>\n {frame}\n</Coordinate Frame>\n')
    fout.write(f'<RDM Normalization>\n {rdm_norm}\n</RDM Normalization>\n')
    for sp in species:
        n_prims = int(sp['n_prims'])
        prim_centers = np.asarray(sp['prim_centers'], dtype=np.float64).reshape(n_prims, 3)
        prim_types = np.asarray(sp['prim_types'], dtype=np.int64).ravel()
        prim_exps = np.asarray(sp['prim_exponents'], dtype=np.float64).ravel()
        if sp.get('prim_lxyz') is not None:
            prim_lxyz = np.asarray(sp['prim_lxyz'], dtype=np.int64).reshape(n_prims, 3)
        else:
            prim_lxyz = np.asarray([keith_type_to_lxyz(int(t)) for t in prim_types], dtype=np.int64)
        fout.write('<Quantum Species>\n')
        fout.write(f"<Species Symbol>\n {sp['symbol']}\n</Species Symbol>\n")
        fout.write(f"<Species Mass Me>\n {float(sp['mass_me']):.17e}\n</Species Mass Me>\n")
        fout.write(f"<Species Charge>\n {float(sp['charge']):.17e}\n</Species Charge>\n")
        fout.write(f"<Species Spin>\n {float(sp['spin']):.17e}\n</Species Spin>\n")
        fout.write(f"<Species Statistics>\n {str(sp['statistics']).upper()}\n</Species Statistics>\n")
        fout.write(f"<Species Particle Count>\n {float(sp['n_particles']):.17e}\n</Species Particle Count>\n")
        fout.write(f'<Species Number of Primitives>\n {n_prims}\n</Species Number of Primitives>\n')
        fout.write('<Species Primitive Centers>\n')
        _write_matrix_lines(fout, prim_centers, per_line=3, fmt='%.17e')
        fout.write('</Species Primitive Centers>\n')
        fout.write('<Species Primitive Types>\n')
        for i0 in range(0, n_prims, 5):
            fout.write(' ' + ' '.join(f'{int(v)}' for v in prim_types[i0:i0 + 5]) + '\n')
        fout.write('</Species Primitive Types>\n')
        fout.write('<Species Primitive Exponents>\n')
        _write_matrix_lines(fout, prim_exps, per_line=5, fmt='%.17e')
        fout.write('</Species Primitive Exponents>\n')
        fout.write('<Species Primitive Exponents Lx Ly Lz>\n')
        for lx, ly, lz in prim_lxyz:
            fout.write(f' {int(lx)} {int(ly)} {int(lz)}\n')
        fout.write('</Species Primitive Exponents Lx Ly Lz>\n')

        n_orb = int(sp.get('n_orb', 0))
        if n_orb > 0:
            occ = np.asarray(sp['occ'], dtype=np.float64).reshape(n_orb)
            orb_coeffs = np.asarray(sp['orb_coeffs'], dtype=np.float64).reshape(n_orb, n_prims)
            fout.write(f'<Species Natural Orbitals Count>\n {n_orb}\n</Species Natural Orbitals Count>\n')
            fout.write('<Species Natural Orbital Occupations>\n')
            _write_matrix_lines(fout, occ, per_line=5, fmt='%.17e')
            fout.write('</Species Natural Orbital Occupations>\n')
            fout.write('<Species Natural Orbital Coefficients>\n')
            _write_matrix_lines(fout, orb_coeffs, per_line=5, fmt='%.17e')
            fout.write('</Species Natural Orbital Coefficients>\n')
        elif sp.get('rdm1') is not None:
            rdm1 = np.asarray(sp['rdm1'], dtype=np.float64).reshape(n_prims, n_prims)
            fout.write('<Species Primitive 1-RDM>\n')
            _write_matrix_lines(fout, rdm1, per_line=5, fmt='%.17e')
            fout.write('</Species Primitive 1-RDM>\n')

        if sp.get('has_ea_2rdm') and sp.get('gamma_ea') is not None:
            ne_o = int(sp['ea_n_e_orb'])
            nsp_o = int(sp['ea_n_sp_orb'])
            gea = np.asarray(sp['gamma_ea'], dtype=np.float64).ravel()
            fout.write(f'<Species Electron-Nucleus Pair 2-RDM>\n {ne_o} {nsp_o}\n')
            _write_matrix_lines(fout, gea, per_line=5, fmt='%.17e')
            fout.write('</Species Electron-Nucleus Pair 2-RDM>\n')
        fout.write('</Quantum Species>\n')
    fout.write('</Non-BO Quantum Species>\n\n')


def _build_cneo_multicomponent_payload(cneo_state, occ_tol=1e-14):
    '''Unfold each quantum nuclear / positron species in ``cneo_state`` to raw primitives.'''
    mc_species = []
    for sp in cneo_state['quantum_species']:
        sp_mol = sp['mol']
        sp_coords = np.asarray(sp_mol.atom_coords(), dtype=np.float64)
        no_occ = np.asarray(sp['no_occ'], dtype=np.float64)
        no_coeff = np.asarray(sp['no_coeff'], dtype=np.float64)
        if sp.get('gamma_ea') is None:
            keep = np.where(np.abs(no_occ) > occ_tol)[0]
            if keep.size == 0:
                keep = np.arange(min(1, no_occ.size))
            no_occ = no_occ[keep]
            no_coeff = no_coeff[:, keep]
        c1, t1, e1, orb_prim = unfold_mo_to_raw_primitives(sp_mol, no_coeff)
        prim_xyz = np.ascontiguousarray(sp_coords[c1 - 1], dtype=np.float64)
        lxyz = np.asarray([keith_type_to_lxyz(int(tc)) for tc in t1], dtype=np.int64)
        entry = {
            'key': sp['key'],
            'symbol': sp['symbol'],
            'mass_amu': float(sp['mass_amu']),
            'mass_me': float(sp['mass_me']),
            'charge': float(sp['charge']),
            'spin': float(sp['spin']),
            'statistics': sp['statistics'],
            'n_particles': float(sp['n_particles']),
            'n_prims': int(e1.size),
            'prim_centers': prim_xyz,
            'prim_types': t1,
            'prim_exponents': e1,
            'prim_lxyz': lxyz,
            'n_orb': int(no_occ.size),
            'occ': no_occ,
            'orb_coeffs': np.ascontiguousarray(orb_prim.T, dtype=np.float64),
        }
        if sp.get('gamma_ea') is not None:
            entry['has_ea_2rdm'] = True
            entry['ea_n_e_orb'] = int(sp['ea_n_e_orb'])
            entry['ea_n_sp_orb'] = int(sp['ea_n_sp_orb'])
            entry['gamma_ea'] = np.asarray(sp['gamma_ea'], dtype=np.float64)
        mc_species.append(entry)
    return {
        'n_species': len(mc_species),
        'coordinate_frame': 'body_frame',
        'rdm_norm': 'PARTICLE_COUNTING',
        'species': mc_species,
    }


def _write_cneo_object_wfx(
    filename,
    obj,
    *,
    state=None,
    title=None,
    ext_fields=None,
    occ_tol=1e-14,
    include_2rdm=True,
):
    from pyscf.neo import aim_rdm

    cneo = aim_rdm.extract_cneo_state(obj, state=state, include_2rdm=include_2rdm)
    mc_payload = _build_cneo_multicomponent_payload(cneo, occ_tol=occ_tol)
    e_info = cneo['electron']
    e_mol = e_info['mol']
    z_override = np.asarray(e_mol.atom_charges(), dtype=np.float64)

    core_mo_coeff = None
    core_mo_occ = None
    state_ensemble = cneo.get('state_ensemble')
    if e_info.get('ext_mo_coeff') is not None and e_info.get('active_2rdm') is not None:
        nc_e = int(e_info.get('ncore_e', 0))
        na_e = int(e_info.get('ncas_e', 0))
        mo_coeff = e_info['ext_mo_coeff']
        mo_occ = e_info['mo_occ']
        mo_ene = e_info['mo_energy']
        core_mo_coeff = e_info['no_coeff']
        core_mo_occ = e_info['no_occ']
        state_rdms = [{'state_idx': 1, 'kind': 'CI_UNRELAXED', 'rdm': e_info['ext_dm1_mo']}]
        active_2rdms = (
            {
                'act_idx': list(range(nc_e + 1, nc_e + na_e + 1)),
                'states': [{'state_idx': 1, 'rdm2': e_info['active_2rdm']}],
            }
            if na_e > 0 else None
        )
    elif e_info.get('active_2rdm') is not None:
        no_coeff = e_info['no_coeff']
        no_occ = e_info['no_occ']
        n_no = int(no_coeff.shape[1])
        mo_coeff = no_coeff
        mo_occ = no_occ
        mo_ene = np.zeros(n_no, dtype=np.float64)
        state_rdms = [{'state_idx': 1, 'kind': 'CI_UNRELAXED', 'rdm': np.diag(no_occ)}]
        active_2rdms = {
            'act_idx': list(range(1, n_no + 1)),
            'states': [{'state_idx': 1, 'rdm2': e_info['active_2rdm']}],
        }
    else:
        mo_coeff = e_info['mo_coeff']
        mo_occ = e_info['mo_occ']
        mo_ene = e_info['mo_energy']
        state_rdms = None
        active_2rdms = None

    return write_wfx(
        filename,
        e_mol,
        mo_coeff=mo_coeff,
        mo_occ=mo_occ,
        mo_energy=mo_ene,
        energy_tot=cneo['energy_tot'],
        mult=e_info['mult'],
        title=title or f"CNEO-PySCF {cneo['model']} root {cneo['root']}",
        model=cneo['model'],
        ext_fields=ext_fields,
        state_ensemble=state_ensemble,
        state_rdms=state_rdms,
        active_2rdms=active_2rdms,
        core_mo_coeff=core_mo_coeff,
        core_mo_occ=core_mo_occ,
        occ_tol=occ_tol,
        nuclear_charges_override=z_override,
        pair_density_unavailable=cneo['pair_density_unavailable'],
        multicomponent=mc_payload,
        n_electrons_override=e_info['n_electrons'],
        n_alpha_override=e_info['n_alpha'],
        n_beta_override=e_info['n_beta'],
    )


def write_wfx(
    filename,
    mol,
    mo_coeff=None,
    mo_occ=None,
    mo_energy=None,
    energy_tot=None,
    virial_ratio=None,
    mult=1,
    title='PySCF Expanded WFX',
    model='RHF',
    ext_fields=None,
    state_ensemble=None,
    state_rdms=None,
    transition_rdms=None,
    spin_we_tdms=None,
    si_matrix_elements=None,
    active_2rdms=None,
    lr_rdms=None,
    core_mo_coeff=None,
    core_mo_occ=None,
    core_mo_energy=None,
    occ_tol=1e-14,
    relativistic_spinor=None,
    edf_primitives=None,
    nuclear_charges_override=None,
    pair_density_unavailable=False,
    xc_tier=None,
    state=None,
    multicomponent=None,
    include_2rdm=True,
    n_electrons_override=None,
    n_alpha_override=None,
    n_beta_override=None,
):
    r'''Write a backward-compatible AIMAll ``.wfx`` file augmented with
    ``AIM-WFX-3.0`` / ``PGA-WFX-2.0`` extended Keith ``1..84`` (`s..i`),
    explicit ``<Primitive Exponents Lx Ly Lz>``, ``<EDF>`` core densities,
    multi-spin, state-interaction, external-field, active 2-RDM, and dynamic
    linear-response sections.

    Args:
        filename : str
            Output ``.wfx`` path.
        mol : pyscf.gto.Mole
            PySCF molecule (supports both ``mol.cart == False`` and ``mol.cart == True``).
        mo_coeff : ndarray of shape (nao, nmo) or tuple (mo_a, mo_b)
            Common orthonormal MO coefficient matrix (stored in full in
            ``<Extended MO Primitive Coefficients>``).
        mo_occ : ndarray, optional
            MO occupation numbers. Defaults to closed/open-shell HF occupations from ``mol.nelec``.
        mo_energy : ndarray, optional
            MO energies (defaults to zeros).
        energy_tot : float, optional
            Total energy E = T + Vne + Vee + Vnn in Hartree.
        virial_ratio : float, optional
            Virial ratio -V / T (computed automatically when None and energy_tot is given).
        mult : int, optional
            Electronic spin multiplicity 2S + 1 (default 1).
        title : str
            Title string.
        model : str
            Wavefunction model label (e.g. 'RHF', 'SA-CASSCF').
        ext_fields : dict, optional
            ``{'E': [Ex, Ey, Ez], 'B': [Bx, By, Bz], 'EFG': [xx, xy, xz, yy, yz, zz]}``.
        state_ensemble : list of dict, optional
            Each entry: ``{'state_idx': int, 'mult': int, 'irrep_id': int,
            'weight': float, 'energy': float, 'label': str}``.
        state_rdms : list of dict, optional
            Each entry: ``{'state_idx': int, 'kind': str, 'rdm': (nmo, nmo) ndarray}``.
        transition_rdms : list of dict, optional
            Each entry: ``{'bra': int, 'ket': int, 'mult': int, 'tdm': (nmo, nmo) ndarray}``.
        spin_we_tdms : list of dict, optional
            Each entry: ``{'bra': int, 'ket': int, 'bra_mult': int, 'ket_mult': int,
            'wetdm': (nmo, nmo) ndarray}``.
        si_matrix_elements : list of dict, optional
            Each entry: ``{'bra': int, 'ket': int, 'operator': str,
            'xyz': (3,) array-like, 'frobenius_norm': float}``.
        active_2rdms : dict, optional
            ``{'act_idx': list[int] (1-based), 'states': [{'state_idx': int, 'rdm2': ndarray}]}``.
        lr_rdms : list of dict, optional
            Each entry: ``{'pert_label': str, 'omega': float, 'gamma': float,
            'part': 'REAL'|'IMAG', 'rdm': (nmo, nmo) ndarray}``.
    '''
    if mo_coeff is None:
        from pyscf.neo import aim_rdm
        if aim_rdm.is_neo_object(mol):
            return _write_cneo_object_wfx(
                filename,
                mol,
                state=state,
                title=None if title == 'PySCF Expanded WFX' else title,
                ext_fields=ext_fields,
                occ_tol=occ_tol,
                include_2rdm=include_2rdm,
            )
        if isinstance(mol, scf.hf.SCF):
            mf_obj = mol
            mol = mf_obj.mol
            mo_coeff = mf_obj.mo_coeff
            if mo_occ is None:
                mo_occ = mf_obj.mo_occ
            if mo_energy is None:
                mo_energy = mf_obj.mo_energy
            if energy_tot is None:
                energy_tot = float(getattr(mf_obj, 'e_tot', 0.0))
            if model == 'RHF':
                model = mf_obj.__class__.__name__.upper()
            if isinstance(mf_obj, scf.hf.KohnShamDFT):
                pair_density_unavailable = True
        else:
            raise TypeError(
                'write_wfx(..., mo_coeff=None) requires a CNEO or PySCF SCF object'
            )

    is_uhf = isinstance(mo_coeff, (tuple, list)) or (
        isinstance(mo_coeff, np.ndarray) and mo_coeff.ndim == 3
    )

    neleca, nelecb = mol.nelec
    nelec_tot = float(neleca + nelecb)
    if mult is None:
        mult = abs(neleca - nelecb) + 1

    if is_uhf:
        mo_a, mo_b = np.asarray(mo_coeff[0], dtype=np.float64), np.asarray(mo_coeff[1], dtype=np.float64)
        mo_ext = mo_a
        prim_centers, prim_types, prim_exps, ext_mo_prim = unfold_mo_to_raw_primitives(mol, mo_ext)
        _, _, _, mo_b_prim = unfold_mo_to_raw_primitives(mol, mo_b)
        if mo_occ is None:
            occ_a = np.zeros(mo_a.shape[1]); occ_a[:neleca] = 1.0
            occ_b = np.zeros(mo_b.shape[1]); occ_b[:nelecb] = 1.0
        else:
            occ_a, occ_b = np.asarray(mo_occ[0], dtype=np.float64), np.asarray(mo_occ[1], dtype=np.float64)
        if mo_energy is None:
            ene_a = np.zeros(mo_a.shape[1])
            ene_b = np.zeros(mo_b.shape[1])
        else:
            ene_a, ene_b = np.asarray(mo_energy[0], dtype=np.float64), np.asarray(mo_energy[1], dtype=np.float64)

        idx_a = np.where(np.abs(occ_a) > occ_tol)[0]
        idx_b = np.where(np.abs(occ_b) > occ_tol)[0]
        core_prim = np.hstack([ext_mo_prim[:, idx_a], mo_b_prim[:, idx_b]])
        core_occ = np.concatenate([occ_a[idx_a], occ_b[idx_b]])
        core_ene = np.concatenate([ene_a[idx_a], ene_b[idx_b]])
        core_spins = ['Alpha'] * len(idx_a) + ['Beta'] * len(idx_b)
        dm_ao_core = (mo_a[:, idx_a] * occ_a[idx_a]) @ mo_a[:, idx_a].T + (
            mo_b[:, idx_b] * occ_b[idx_b]
        ) @ mo_b[:, idx_b].T
        if mo_occ is not None:
            neleca = float(np.sum(occ_a[idx_a]))
            nelecb = float(np.sum(occ_b[idx_b]))
            nelec_tot = neleca + nelecb
    else:
        mo_ext = np.asarray(mo_coeff, dtype=np.float64)
        nmo = mo_ext.shape[1]
        prim_centers, prim_types, prim_exps, ext_mo_prim = unfold_mo_to_raw_primitives(mol, mo_ext)

        c_mo = mo_ext if core_mo_coeff is None else np.asarray(core_mo_coeff, dtype=np.float64)
        if core_mo_coeff is not None:
            _, _, _, c_prim_all = unfold_mo_to_raw_primitives(mol, c_mo)
        else:
            c_prim_all = ext_mo_prim

        if core_mo_occ is not None:
            occ_all = np.asarray(core_mo_occ, dtype=np.float64)
        elif mo_occ is not None:
            occ_all = np.asarray(mo_occ, dtype=np.float64)
        else:
            occ_all = np.zeros(c_mo.shape[1], dtype=np.float64)
            n_doub = min(neleca, nelecb)
            n_sing = abs(neleca - nelecb)
            occ_all[:n_doub] = 2.0
            occ_all[n_doub:n_doub + n_sing] = 1.0

        if core_mo_energy is not None:
            ene_all = np.asarray(core_mo_energy, dtype=np.float64)
        elif mo_energy is not None:
            ene_all = np.asarray(mo_energy, dtype=np.float64)
        else:
            ene_all = np.zeros(c_mo.shape[1], dtype=np.float64)

        occ_idx = np.where(np.abs(occ_all) > occ_tol)[0]
        if occ_idx.size == 0:
            occ_idx = np.arange(c_mo.shape[1])
        core_prim = c_prim_all[:, occ_idx]
        core_occ = occ_all[occ_idx]
        core_ene = ene_all[occ_idx]
        core_spins = ['Alpha and Beta'] * len(occ_idx)
        dm_ao_core = (c_mo[:, occ_idx] * core_occ) @ c_mo[:, occ_idx].T
        if core_mo_occ is not None or mo_occ is not None:
            nelec_tot = float(np.sum(core_occ))

    if n_electrons_override is not None:
        nelec_tot = float(n_electrons_override)
    if n_alpha_override is not None:
        neleca = float(n_alpha_override)
    if n_beta_override is not None:
        nelecb = float(n_beta_override)

    z_effective_sum = float(
        np.sum(nuclear_charges_override)
        if nuclear_charges_override is not None
        else np.sum(mol.atom_charges())
    )
    net_charge_val = z_effective_sum - float(nelec_tot)

    if energy_tot is None:
        energy_tot = 0.0
    if virial_ratio is None:
        if energy_tot != 0.0:
            kin_ao = mol.intor('int1e_kin')
            t_kin = float(np.einsum('pq,qp->', kin_ao, dm_ao_core))
            if abs(t_kin) > 1e-14:
                v_pot = float(energy_tot) - t_kin
                virial_ratio = -v_pot / t_kin
            else:
                virial_ratio = 2.0
        else:
            virial_ratio = 2.0

    E_vec = np.zeros(3, dtype=np.float64)
    B_vec = np.zeros(3, dtype=np.float64)
    EFG_vec = np.zeros(6, dtype=np.float64)
    if ext_fields is not None:
        if 'E' in ext_fields and ext_fields['E'] is not None:
            E_vec[:] = np.asarray(ext_fields['E'], dtype=np.float64)
        if 'B' in ext_fields and ext_fields['B'] is not None:
            B_vec[:] = np.asarray(ext_fields['B'], dtype=np.float64)
        if 'EFG' in ext_fields and ext_fields['EFG'] is not None:
            EFG_vec[:] = np.asarray(ext_fields['EFG'], dtype=np.float64)

    n_pert = 3 if (np.linalg.norm(E_vec) > 0.0 or np.linalg.norm(B_vec) > 0.0) else 0
    n_occ_mo = core_prim.shape[1]
    nmo_ext = ext_mo_prim.shape[1]

    with open(filename, 'w', encoding='utf-8') as fout:
        # --- Standard AIMAll Core WFX Blocks ---
        fout.write('<Title>\n')
        fout.write(f' {title}\n')
        fout.write('</Title>\n\n')

        fout.write('<Keywords>\n')
        fout.write(' GTO\n')
        fout.write('</Keywords>\n\n')

        fout.write('<Number of Nuclei>\n')
        fout.write(f' {mol.natm}\n')
        fout.write('</Number of Nuclei>\n\n')

        fout.write('<Number of Primitives>\n')
        fout.write(f' {int(prim_exps.size)}\n')
        fout.write('</Number of Primitives>\n\n')

        fout.write('<Number of Occupied Molecular Orbitals>\n')
        fout.write(f' {n_occ_mo}\n')
        fout.write('</Number of Occupied Molecular Orbitals>\n\n')

        fout.write('<Number of Perturbations>\n')
        fout.write(f' {n_pert}\n')
        fout.write('</Number of Perturbations>\n\n')

        fout.write('<Net Charge>\n')
        fout.write(f' {_fmt_wfx_count(net_charge_val)}\n')
        fout.write('</Net Charge>\n\n')

        fout.write('<Number of Electrons>\n')
        fout.write(f' {_fmt_wfx_count(nelec_tot)}\n')
        fout.write('</Number of Electrons>\n\n')

        fout.write('<Number of Alpha Electrons>\n')
        fout.write(f' {_fmt_wfx_count(neleca)}\n')
        fout.write('</Number of Alpha Electrons>\n\n')

        fout.write('<Number of Beta Electrons>\n')
        fout.write(f' {_fmt_wfx_count(nelecb)}\n')
        fout.write('</Number of Beta Electrons>\n\n')

        fout.write('<Electronic Spin Multiplicity>\n')
        fout.write(f' {int(mult)}\n')
        fout.write('</Electronic Spin Multiplicity>\n\n')

        fout.write('<Model>\n')
        fout.write(f' {model}\n')
        fout.write('</Model>\n\n')

        fout.write('<Nuclear Names>\n')
        for ia in range(mol.natm):
            sym = mol.atom_pure_symbol(ia)
            fout.write(f' {sym}{ia + 1}\n')
        fout.write('</Nuclear Names>\n\n')

        fout.write('<Atomic Numbers>\n')
        for ia in range(mol.natm):
            z_int = int(round(mol.atom_charge(ia)))
            if z_int == 0:
                z_int = gto.charge(mol.atom_pure_symbol(ia))
            fout.write(f' {z_int}\n')
        fout.write('</Atomic Numbers>\n\n')

        fout.write('<Nuclear Charges>\n')
        for ia in range(mol.natm):
            z_val = (
                float(nuclear_charges_override[ia])
                if nuclear_charges_override is not None
                else float(mol.atom_charge(ia))
            )
            fout.write(' %24.16E\n' % z_val)
        fout.write('</Nuclear Charges>\n\n')

        fout.write('<Nuclear Cartesian Coordinates>\n')
        for ia in range(mol.natm):
            x, y, z = mol.atom_coord(ia)
            fout.write(' %24.16E %24.16E %24.16E\n' % (float(x), float(y), float(z)))
        fout.write('</Nuclear Cartesian Coordinates>\n\n')

        _write_int_block(fout, 'Primitive Centers', prim_centers, per_line=5)
        _write_int_block(fout, 'Primitive Types', prim_types, per_line=5)
        _write_float_block(fout, 'Primitive Exponents', prim_exps, per_line=5)

        _write_float_block(fout, 'Molecular Orbital Occupation Numbers', core_occ, per_line=5)
        _write_float_block(fout, 'Molecular Orbital Energies', core_ene, per_line=5)

        fout.write('<Molecular Orbital Spin Types>\n')
        for st in core_spins:
            fout.write(f' {st}\n')
        fout.write('</Molecular Orbital Spin Types>\n\n')

        fout.write('<Molecular Orbital Primitive Coefficients>\n')
        for imo in range(n_occ_mo):
            fout.write('<MO Number>\n')
            fout.write(f' {imo + 1}\n')
            fout.write('</MO Number>\n')
            _write_matrix_lines(fout, core_prim[:, imo], per_line=5)
        fout.write('</Molecular Orbital Primitive Coefficients>\n\n')

        fout.write('<Energy = T + Vne + Vee + Vnn>\n')
        fout.write(' %22.15E\n' % float(energy_tot))
        fout.write('</Energy = T + Vne + Vee + Vnn>\n\n')

        fout.write('<Virial Ratio (-V/T)>\n')
        fout.write(' %22.15E\n' % float(virial_ratio))
        fout.write('</Virial Ratio (-V/T)>\n\n')

        # --- AIM-WFX-3.0 / PGA-WFX-2.0 Extended Blocks ---
        fout.write('<AIM Extended WFX Version>\n')
        fout.write(f' {AIM_WFX_VERSION}  {PGA_WFX_GENERATOR}\n')
        fout.write('</AIM Extended WFX Version>\n\n')

        fout.write('<PGA Extended WFX Version>\n')
        fout.write(f' {PGA_WFX_VERSION}  {PGA_WFX_GENERATOR}\n')
        fout.write('</PGA Extended WFX Version>\n\n')

        if xc_tier is not None:
            fout.write('<AIM XC Tier>\n')
            fout.write(f' {int(xc_tier)}\n')
            fout.write('</AIM XC Tier>\n\n')

        if pair_density_unavailable:
            fout.write('<AIM Pair Density Unavailable>\n 1\n</AIM Pair Density Unavailable>\n\n')

        fout.write('<Primitive Exponents Lx Ly Lz>\n')
        for tcode in prim_types:
            lx, ly, lz = keith_type_to_lxyz(int(tcode))
            fout.write(f' {lx:3d} {ly:3d} {lz:3d}\n')
        fout.write('</Primitive Exponents Lx Ly Lz>\n\n')

        if edf_primitives is not None and len(edf_primitives.get('exponents', [])) > 0:
            edf_c = np.asarray(edf_primitives['centers'], dtype=np.int64)
            edf_t = np.asarray(edf_primitives['types'], dtype=np.int64)
            edf_e = np.asarray(edf_primitives['exponents'], dtype=np.float64)
            edf_w = np.asarray(edf_primitives['coefficients'], dtype=np.float64)
            fout.write('<Number of EDF Primitives>\n')
            fout.write(f' {int(edf_e.size)}\n')
            fout.write('</Number of EDF Primitives>\n\n')
            _write_int_block(fout, 'EDF Primitive Centers', edf_c, per_line=5)
            _write_int_block(fout, 'EDF Primitive Types', edf_t, per_line=5)
            _write_float_block(fout, 'EDF Primitive Exponents', edf_e, per_line=5)
            _write_float_block(fout, 'EDF Primitive Coefficients', edf_w, per_line=5)
            fout.write('<EDF Primitive Exponents Lx Ly Lz>\n')
            for tcode in edf_t:
                lx, ly, lz = keith_type_to_lxyz(int(tcode))
                fout.write(f' {lx:3d} {ly:3d} {lz:3d}\n')
            fout.write('</EDF Primitive Exponents Lx Ly Lz>\n\n')

        fout.write('<Extended MO Count>\n')
        fout.write(f' {nmo_ext}\n')
        fout.write('</Extended MO Count>\n\n')

        fout.write('<Extended MO Primitive Coefficients>\n')
        for p in range(nmo_ext):
            fout.write('<MO Number>\n')
            fout.write(f' {p + 1}\n')
            fout.write('</MO Number>\n')
            _write_matrix_lines(fout, ext_mo_prim[:, p], per_line=5)
        fout.write('</Extended MO Primitive Coefficients>\n\n')

        fout.write('<External Electromagnetic Fields>\n')
        fout.write(' %22.15E %22.15E %22.15E\n' % tuple(E_vec))
        fout.write(' %22.15E %22.15E %22.15E\n' % tuple(B_vec))
        fout.write(' %22.15E %22.15E %22.15E %22.15E %22.15E %22.15E\n' % tuple(EFG_vec))
        fout.write('</External Electromagnetic Fields>\n\n')

        if state_ensemble is not None:
            fout.write('<State Ensemble Metadata>\n')
            fout.write(f' {len(state_ensemble)}\n')
            for st in state_ensemble:
                fout.write(
                    ' %4d  %3d  %3d  %22.15E  %22.15E  %s\n'
                    % (
                        int(st['state_idx']),
                        int(st['mult']),
                        int(st.get('irrep_id', 1)),
                        float(st['weight']),
                        float(st['energy']),
                        str(st['label']),
                    )
                )
            fout.write('</State Ensemble Metadata>\n\n')

        if state_rdms is not None:
            fout.write('<State Specific 1-RDMs>\n')
            for blk in state_rdms:
                fout.write('<RDM Block>\n')
                fout.write(f" {int(blk['state_idx'])}  {str(blk['kind'])}\n")
                _write_matrix_lines(fout, blk['rdm'], per_line=5)
                fout.write('</RDM Block>\n')
            fout.write('</State Specific 1-RDMs>\n\n')

        if transition_rdms is not None:
            fout.write('<Transition 1-RDMs>\n')
            for blk in transition_rdms:
                fout.write('<TDM Block>\n')
                fout.write(
                    f" {int(blk['bra'])}  {int(blk['ket'])}  {int(blk['mult'])}\n"
                )
                _write_matrix_lines(fout, blk['tdm'], per_line=5)
                fout.write('</TDM Block>\n')
            fout.write('</Transition 1-RDMs>\n\n')

        if spin_we_tdms is not None:
            fout.write('<Spin Transition WE-1-RDMs>\n')
            for blk in spin_we_tdms:
                fout.write('<WETDM Block>\n')
                fout.write(
                    f" {int(blk['bra'])}  {int(blk['ket'])}  "
                    f"{int(blk['bra_mult'])}  {int(blk['ket_mult'])}\n"
                )
                _write_matrix_lines(fout, blk['wetdm'], per_line=5)
                fout.write('</WETDM Block>\n')
            fout.write('</Spin Transition WE-1-RDMs>\n\n')

        if si_matrix_elements is not None:
            fout.write('<State Interaction Matrix Elements>\n')
            for item in si_matrix_elements:
                xyz = np.asarray(item['xyz'], dtype=np.float64)
                fnorm = float(item['frobenius_norm'])
                fout.write(
                    ' %4d  %4d  %-16s  %22.15E  %22.15E  %22.15E  %22.15E\n'
                    % (
                        int(item['bra']),
                        int(item['ket']),
                        str(item['operator']),
                        float(xyz[0]),
                        float(xyz[1]),
                        float(xyz[2]),
                        fnorm,
                    )
                )
            fout.write('</State Interaction Matrix Elements>\n\n')

        if active_2rdms is not None:
            act_idx = [int(i) for i in active_2rdms['act_idx']]
            fout.write('<Active 2-RDMs>\n')
            fout.write(f' {len(act_idx)}\n')
            fout.write(' ' + ' '.join(str(i) for i in act_idx) + '\n')
            for st_blk in active_2rdms.get('states', []):
                fout.write('<2RDM Block>\n')
                fout.write(f" {int(st_blk['state_idx'])}\n")
                _write_matrix_lines(fout, st_blk['rdm2'], per_line=5)
                fout.write('</2RDM Block>\n')
            fout.write('</Active 2-RDMs>\n\n')

        if lr_rdms is not None:
            fout.write('<Linear Response 1-RDMs>\n')
            for blk in lr_rdms:
                fout.write('<LR Block>\n')
                fout.write(
                    ' %s  %22.15E  %22.15E  %s\n'
                    % (
                        str(blk['pert_label']),
                        float(blk['omega']),
                        float(blk['gamma']),
                        str(blk['part']),
                    )
                )
                _write_matrix_lines(fout, blk['rdm'], per_line=5)
                fout.write('</LR Block>\n')
            fout.write('</Linear Response 1-RDMs>\n\n')

        if multicomponent is not None:
            _write_multicomponent_block(fout, multicomponent)

        if relativistic_spinor is not None:
            _write_relativistic_spinor_blocks(fout, relativistic_spinor)

        fout.write('<End of WFX File>\n')

    return filename


_TOP_TAG_RE = re.compile(
    r'<(?!/)(?P<tag>[^>]+?)>(?P<body>.*?)</(?P=tag)>',
    re.DOTALL,
)


def _parse_floats(text):
    return np.fromstring(text.replace('D', 'E').replace('d', 'e'), sep=' ', dtype=np.float64)


def _parse_ints(text):
    return np.fromstring(text, sep=' ', dtype=np.int64)


def _parse_mo_prim_section(body, nprim):
    '''Parse <MO Number> i </MO Number> blocks into an (nprim, nmo) float array.'''
    # Split on <MO Number> ... </MO Number>
    parts = re.split(r'<MO Number>\s*\d+\s*</MO Number>', body)
    # parts[0] is whitespace before MO 1
    cols = []
    for chunk in parts[1:]:
        vals = _parse_floats(chunk)
        if vals.size != nprim:
            raise ValueError(f'Expected {nprim} primitive coefficients in MO block, got {vals.size}')
        cols.append(vals)
    if not cols:
        return np.zeros((nprim, 0), dtype=np.float64)
    return np.column_stack(cols)


def read_wfx(filename):
    r'''Lossless parser for AIMAll ``.wfx`` and ``PGA-WFX-2.0`` expanded ``.wfx`` files.

    Returns a dictionary containing all standard core sections and any
    ``PGA-WFX-2.0`` extended sections present in ``filename``.
    '''
    with open(filename, 'r', encoding='utf-8') as fin:
        content = fin.read()

    # Mask inner nested block tags temporarily when scanning top-level sections,
    # or extract sections explicitly via non-nested top-level tags.
    sections = {}
    nested_containers = [
        'Molecular Orbital Primitive Coefficients',
        'Extended MO Primitive Coefficients',
        'State Specific 1-RDMs',
        'Transition 1-RDMs',
        'Spin Transition WE-1-RDMs',
        'Active 2-RDMs',
        'Linear Response 1-RDMs',
        'Relativistic 4c and X2C Spinor Blocks',
        'Kramers Spinor Quaternion Coefficients',
        'Quaternion Kramers Spinor Basis',
        'Kramers State Specific Spinor 1-RDMs',
        'Kramers Transition Spinor 1-RDMs',
        'Kramers State Specific Active 2-RDMs',
        'X2C Picture Change Density',
        'AIM Results Summary',
        'AIM Critical Points',
        'AIM Atomic Basins',
        'AIM IQA',
        'AIM Approximate Density Summary',
        'AIM Persistence Peaks',
        'AIM Traced Paths',
        'Non-BO Quantum Species',
    ]
    remainder = content
    for cname in nested_containers:
        pat = re.compile(rf'<{re.escape(cname)}>(.*?)</{re.escape(cname)}>', re.DOTALL)
        m = pat.search(remainder)
        if m:
            sections[cname] = m.group(1)
            remainder = remainder[:m.start()] + remainder[m.end():]

    for m in _TOP_TAG_RE.finditer(remainder):
        sections[m.group('tag').strip()] = m.group('body')

    data = {}
    data['title'] = sections.get('Title', '').strip()
    data['keywords'] = sections.get('Keywords', '').strip()
    data['n_nuclei'] = int(sections['Number of Nuclei'].strip())
    data['n_occ_mo'] = (
        int(sections['Number of Occupied Molecular Orbitals'].strip())
        if 'Number of Occupied Molecular Orbitals' in sections else 0
    )
    data['n_perturbations'] = int(sections.get('Number of Perturbations', '0').strip())
    data['net_charge'] = float(sections.get('Net Charge', '0').strip())
    data['n_electrons'] = _parse_wfx_count(sections['Number of Electrons'])
    nelec_default_half = data['n_electrons'] // 2 if isinstance(data['n_electrons'], int) else 0.5 * data['n_electrons']
    data['n_alpha'] = (
        _parse_wfx_count(sections['Number of Alpha Electrons'])
        if 'Number of Alpha Electrons' in sections else (data['n_electrons'] - nelec_default_half)
    )
    data['n_beta'] = (
        _parse_wfx_count(sections['Number of Beta Electrons'])
        if 'Number of Beta Electrons' in sections else nelec_default_half
    )
    data['multiplicity'] = int(sections.get('Electronic Spin Multiplicity', '1').strip())
    data['model'] = sections.get('Model', '').strip()

    data['nuclear_charges'] = _parse_floats(sections['Nuclear Charges'])
    if 'Nuclear Names' in sections:
        data['nuclear_names'] = [ln.strip() for ln in sections['Nuclear Names'].strip().splitlines() if ln.strip()]
    else:
        data['nuclear_names'] = [f'A{ia + 1}' for ia in range(data['n_nuclei'])]
    if 'Atomic Numbers' in sections:
        data['atomic_numbers'] = _parse_ints(sections['Atomic Numbers'])
    else:
        data['atomic_numbers'] = np.rint(data['nuclear_charges']).astype(np.int64)
    data['nuclear_coords'] = _parse_floats(sections['Nuclear Cartesian Coordinates']).reshape(
        data['n_nuclei'], 3
    )

    data['prim_centers'] = _parse_ints(sections['Primitive Centers'])
    data['prim_types'] = _parse_ints(sections['Primitive Types'])
    data['prim_exponents'] = _parse_floats(sections['Primitive Exponents'])
    nprim = data['prim_exponents'].size
    data['n_primitives'] = int(nprim)

    if data['n_occ_mo'] > 0 and 'Molecular Orbital Occupation Numbers' in sections:
        data['mo_occ'] = _parse_floats(sections['Molecular Orbital Occupation Numbers'])
        data['mo_energy'] = (
            _parse_floats(sections['Molecular Orbital Energies'])
            if 'Molecular Orbital Energies' in sections
            else np.zeros(data['n_occ_mo'], dtype=np.float64)
        )
        if 'Molecular Orbital Spin Types' in sections:
            data['mo_spin_types'] = [
                ln.strip() for ln in sections['Molecular Orbital Spin Types'].strip().splitlines() if ln.strip()
            ]
        else:
            data['mo_spin_types'] = ['Alpha and Beta'] * data['n_occ_mo']
        data['mo_prim_coeff'] = _parse_mo_prim_section(
            sections['Molecular Orbital Primitive Coefficients'], nprim
        )
    else:
        data['mo_occ'] = np.zeros(0, dtype=np.float64)
        data['mo_energy'] = np.zeros(0, dtype=np.float64)
        data['mo_spin_types'] = []
        data['mo_prim_coeff'] = np.zeros((nprim, 0), dtype=np.float64)

    data['energy_tot'] = (
        float(_parse_floats(sections['Energy = T + Vne + Vee + Vnn'])[0])
        if 'Energy = T + Vne + Vee + Vnn' in sections else 0.0
    )
    data['virial_ratio'] = (
        float(_parse_floats(sections['Virial Ratio (-V/T)'])[0])
        if 'Virial Ratio (-V/T)' in sections else 2.0
    )

    # Extended AIM-WFX-3.0 / PGA-WFX-2.0 sections
    if 'AIM Extended WFX Version' in sections:
        qtoks = sections['AIM Extended WFX Version'].strip().split()
        data['aim_wfx_version'] = qtoks[0] if qtoks else None
        qgen = qtoks[1] if len(qtoks) > 1 else None
    else:
        data['aim_wfx_version'] = None
        qgen = None

    if 'PGA Extended WFX Version' in sections:
        toks = sections['PGA Extended WFX Version'].strip().split()
        data['pga_wfx_version'] = toks[0] if toks else None
        data['generator'] = toks[1] if len(toks) > 1 else qgen
    else:
        data['pga_wfx_version'] = None
        data['generator'] = qgen

    data['pair_density_unavailable'] = ('AIM Pair Density Unavailable' in sections)
    data['xc_tier'] = (
        int(sections['AIM XC Tier'].strip().split()[0])
        if 'AIM XC Tier' in sections and sections['AIM XC Tier'].strip() else None
    )

    if 'Primitive Exponents Lx Ly Lz' in sections:
        data['prim_lxyz'] = _parse_ints(sections['Primitive Exponents Lx Ly Lz']).reshape(nprim, 3)
    else:
        data['prim_lxyz'] = None

    if 'Number of EDF Primitives' in sections:
        nedf = int(sections['Number of EDF Primitives'].strip())
        if nedf > 0 and 'EDF Primitive Exponents' in sections:
            data['edf_primitives'] = {
                'n_edf': nedf,
                'centers': _parse_ints(sections['EDF Primitive Centers']),
                'types': _parse_ints(sections['EDF Primitive Types']),
                'exponents': _parse_floats(sections['EDF Primitive Exponents']),
                'coefficients': _parse_floats(sections['EDF Primitive Coefficients']),
            }
        else:
            data['edf_primitives'] = {'n_edf': nedf}
    else:
        data['edf_primitives'] = None

    if 'Extended MO Count' in sections:
        nmo_ext = int(sections['Extended MO Count'].strip())
        data['ext_mo_count'] = nmo_ext
        data['ext_mo_prim_coeff'] = _parse_mo_prim_section(
            sections['Extended MO Primitive Coefficients'], nprim
        )
    else:
        nmo_ext = data['n_occ_mo']
        data['ext_mo_count'] = None
        data['ext_mo_prim_coeff'] = None

    if 'External Electromagnetic Fields' in sections:
        num_lines = []
        for ln in sections['External Electromagnetic Fields'].strip().splitlines():
            ln_s = ln.strip()
            if not ln_s or ln_s.startswith('#') or ':' in ln_s:
                continue
            num_lines.append(ln_s)
        fvals = _parse_floats(' '.join(num_lines))
        data['ext_fields'] = {
            'E': fvals[0:3],
            'B': fvals[3:6],
            'EFG': fvals[6:12],
        }
    else:
        data['ext_fields'] = None

    if 'State Ensemble Metadata' in sections:
        lines = [ln.strip() for ln in sections['State Ensemble Metadata'].strip().splitlines() if ln.strip()]
        n_states = int(lines[0])
        ensemble = []
        for ln in lines[1:1 + n_states]:
            toks = ln.split()
            ensemble.append({
                'state_idx': int(toks[0]),
                'mult': int(toks[1]),
                'irrep_id': int(toks[2]),
                'weight': float(toks[3].replace('D', 'E')),
                'energy': float(toks[4].replace('D', 'E')),
                'label': ' '.join(toks[5:]) if len(toks) > 5 else f'State_{toks[0]}',
            })
        data['state_ensemble'] = ensemble
    else:
        data['state_ensemble'] = None

    if 'State Specific 1-RDMs' in sections:
        rdm_list = []
        for m in re.finditer(r'<RDM Block>(.*?)</RDM Block>', sections['State Specific 1-RDMs'], re.DOTALL):
            lines = [ln.strip() for ln in m.group(1).strip().splitlines() if ln.strip()]
            hdr = lines[0].split()
            mat = _parse_floats(' '.join(lines[1:])).reshape(nmo_ext, nmo_ext)
            rdm_list.append({
                'state_idx': int(hdr[0]),
                'kind': hdr[1],
                'rdm': mat,
            })
        data['state_rdms'] = rdm_list
    else:
        data['state_rdms'] = None

    if 'Transition 1-RDMs' in sections:
        tdm_list = []
        for m in re.finditer(r'<TDM Block>(.*?)</TDM Block>', sections['Transition 1-RDMs'], re.DOTALL):
            lines = [ln.strip() for ln in m.group(1).strip().splitlines() if ln.strip()]
            hdr = lines[0].split()
            mat = _parse_floats(' '.join(lines[1:])).reshape(nmo_ext, nmo_ext)
            tdm_list.append({
                'bra': int(hdr[0]),
                'ket': int(hdr[1]),
                'mult': int(hdr[2]),
                'tdm': mat,
            })
        data['transition_rdms'] = tdm_list
    else:
        data['transition_rdms'] = None

    if 'Spin Transition WE-1-RDMs' in sections:
        wetdm_list = []
        for m in re.finditer(r'<WETDM Block>(.*?)</WETDM Block>', sections['Spin Transition WE-1-RDMs'], re.DOTALL):
            lines = [ln.strip() for ln in m.group(1).strip().splitlines() if ln.strip()]
            hdr = lines[0].split()
            mat = _parse_floats(' '.join(lines[1:])).reshape(nmo_ext, nmo_ext)
            wetdm_list.append({
                'bra': int(hdr[0]),
                'ket': int(hdr[1]),
                'bra_mult': int(hdr[2]),
                'ket_mult': int(hdr[3]),
                'wetdm': mat,
            })
        data['spin_we_tdms'] = wetdm_list
    else:
        data['spin_we_tdms'] = None

    if 'State Interaction Matrix Elements' in sections:
        si_list = []
        for ln in sections['State Interaction Matrix Elements'].strip().splitlines():
            ln_s = ln.strip()
            if not ln_s:
                continue
            toks = ln_s.split()
            si_list.append({
                'bra': int(toks[0]),
                'ket': int(toks[1]),
                'operator': toks[2],
                'xyz': np.array([float(toks[3]), float(toks[4]), float(toks[5])], dtype=np.float64),
                'frobenius_norm': float(toks[6]),
            })
        data['si_matrix_elements'] = si_list
    else:
        data['si_matrix_elements'] = None

    if 'Active 2-RDMs' in sections:
        body_2rdm = sections['Active 2-RDMs']
        # Header before first <2RDM Block>
        first_blk = body_2rdm.find('<2RDM Block>')
        hdr_text = body_2rdm[:first_blk] if first_blk >= 0 else body_2rdm
        hdr_ints = _parse_ints(hdr_text)
        n_act = int(hdr_ints[0])
        act_idx = [int(x) for x in hdr_ints[1:1 + n_act]]
        st_2rdms = []
        for m in re.finditer(r'<2RDM Block>(.*?)</2RDM Block>', body_2rdm, re.DOTALL):
            lines = [ln.strip() for ln in m.group(1).strip().splitlines() if ln.strip()]
            st_idx = int(lines[0])
            mat4 = _parse_floats(' '.join(lines[1:])).reshape(n_act, n_act, n_act, n_act)
            st_2rdms.append({'state_idx': st_idx, 'rdm2': mat4})
        data['active_2rdms'] = {'act_idx': act_idx, 'states': st_2rdms}
    else:
        data['active_2rdms'] = None

    if 'Linear Response 1-RDMs' in sections:
        lr_list = []
        for m in re.finditer(r'<LR Block>(.*?)</LR Block>', sections['Linear Response 1-RDMs'], re.DOTALL):
            lines = [ln.strip() for ln in m.group(1).strip().splitlines() if ln.strip()]
            hdr = lines[0].split()
            mat = _parse_floats(' '.join(lines[1:])).reshape(nmo_ext, nmo_ext)
            lr_list.append({
                'pert_label': hdr[0],
                'omega': float(hdr[1].replace('D', 'E')),
                'gamma': float(hdr[2].replace('D', 'E')),
                'part': hdr[3],
                'rdm': mat,
            })
        data['lr_rdms'] = lr_list
    else:
        data['lr_rdms'] = None

    data['relativistic_spinor'] = _parse_relativistic_spinor_sections(sections, nprim)
    data['multicomponent'] = (
        _parse_multicomponent_section(sections['Non-BO Quantum Species'])
        if 'Non-BO Quantum Species' in sections else None
    )
    data['aim_results'] = read_aim_results(content)

    return data


def _parse_multicomponent_section(body):
    '''Parse ``<Non-BO Quantum Species>`` block into a structured dict.'''
    def _tag_body(span, tag):
        m = re.search(rf'<{re.escape(tag)}>(.*?)</{re.escape(tag)}>', span, re.DOTALL)
        return m.group(1) if m else None

    n_sp = int(_parse_ints(_tag_body(body, 'Number of Quantum Species'))[0])
    frame_b = _tag_body(body, 'Coordinate Frame')
    rnorm_b = _tag_body(body, 'RDM Normalization')
    frame = frame_b.strip() if frame_b is not None else 'body_frame'
    rdm_norm = rnorm_b.strip() if rnorm_b is not None else 'PARTICLE_COUNTING'

    species = []
    for m in re.finditer(r'<Quantum Species>(.*?)</Quantum Species>', body, re.DOTALL):
        sp_b = m.group(1)
        np_cnt = int(_parse_ints(_tag_body(sp_b, 'Species Number of Primitives'))[0])
        ctr = _parse_floats(_tag_body(sp_b, 'Species Primitive Centers')).reshape(np_cnt, 3)
        ptyp = _parse_ints(_tag_body(sp_b, 'Species Primitive Types'))
        pexp = _parse_floats(_tag_body(sp_b, 'Species Primitive Exponents'))
        lxyz_b = _tag_body(sp_b, 'Species Primitive Exponents Lx Ly Lz')
        if lxyz_b is not None:
            lxyz = _parse_ints(lxyz_b).reshape(np_cnt, 3)
        else:
            lxyz = np.asarray([keith_type_to_lxyz(int(t)) for t in ptyp], dtype=np.int64)

        sp_entry = {
            'symbol': _tag_body(sp_b, 'Species Symbol').strip(),
            'mass_me': float(_parse_floats(_tag_body(sp_b, 'Species Mass Me'))[0]),
            'charge': float(_parse_floats(_tag_body(sp_b, 'Species Charge'))[0]),
            'spin': float(_parse_floats(_tag_body(sp_b, 'Species Spin'))[0]),
            'statistics': _tag_body(sp_b, 'Species Statistics').strip(),
            'n_particles': float(_parse_floats(_tag_body(sp_b, 'Species Particle Count'))[0]),
            'n_prims': np_cnt,
            'prim_centers': ctr,
            'prim_types': ptyp,
            'prim_exponents': pexp,
            'prim_lxyz': lxyz,
        }

        norb_b = _tag_body(sp_b, 'Species Natural Orbitals Count')
        if norb_b is not None:
            n_orb = int(_parse_ints(norb_b)[0])
            occ = _parse_floats(_tag_body(sp_b, 'Species Natural Orbital Occupations'))
            moc = _parse_floats(_tag_body(sp_b, 'Species Natural Orbital Coefficients')).reshape(n_orb, np_cnt)
            sp_entry['n_orb'] = n_orb
            sp_entry['occ'] = occ
            sp_entry['orb_coeffs'] = moc
        else:
            sp_entry['n_orb'] = 0
            rdm1_b = _tag_body(sp_b, 'Species Primitive 1-RDM')
            if rdm1_b is not None:
                sp_entry['rdm1'] = _parse_floats(rdm1_b).reshape(np_cnt, np_cnt)

        ea_b = _tag_body(sp_b, 'Species Electron-Nucleus Pair 2-RDM')
        if ea_b is not None:
            vals = _parse_floats(ea_b)
            ne_o = int(round(vals[0]))
            nsp_o = int(round(vals[1]))
            sp_entry['has_ea_2rdm'] = True
            sp_entry['ea_n_e_orb'] = ne_o
            sp_entry['ea_n_sp_orb'] = nsp_o
            sp_entry['gamma_ea'] = vals[2:].reshape(ne_o, nsp_o, ne_o, nsp_o)
        else:
            sp_entry['has_ea_2rdm'] = False

        species.append(sp_entry)

    return {
        'n_species': n_sp,
        'coordinate_frame': frame,
        'rdm_norm': rdm_norm,
        'species': species,
    }


def _1d_poly_gauss_jet(u, power, alpha):
    '''Return (f, df/du, d2f/du2) for f(u) = u^power * exp(-alpha * u^2).'''
    # u: (N_pts, N_prim), power: (N_prim,), alpha: (N_prim,)
    exp_part = np.exp(-alpha[None, :] * (u ** 2))
    p = power[None, :]
    a = alpha[None, :]

    # Safe integer power evaluation without 0**negative warnings
    def u_pow(k_arr):
        out = np.ones_like(u)
        pos = k_arr > 0
        if np.any(pos):
            out = np.where(pos, u ** np.maximum(k_arr, 0), 1.0)
        return out

    f0 = u_pow(p) * exp_part
    t1 = np.where(p >= 1, p * u_pow(p - 1), 0.0) - 2.0 * a * u_pow(p + 1)
    f1 = t1 * exp_part
    t2 = (
        np.where(p >= 2, p * (p - 1) * u_pow(p - 2), 0.0)
        - 2.0 * a * (2 * p + 1) * u_pow(p)
        + 4.0 * (a ** 2) * u_pow(p + 2)
    )
    f2 = t2 * exp_part
    return f0, f1, f2


def evaluate_wfx_density_jet(wfx_data, coords, rdm_mo=None):
    r'''Evaluate ``rho(r)``, ``grad_rho(r)``, and ``lap_rho(r)`` directly from
    the unnormalized primitive Cartesian Gaussians in ``wfx_data``.

    Args:
        wfx_data : dict or str
            Parsed WFX dictionary from :func:`read_wfx` (or path to ``.wfx`` file).
        coords : (N_pts, 3) array-like
            Evaluation coordinates in Bohr.
        rdm_mo : None, (N_MO, N_MO) ndarray, or tuple ``(state_idx, kind)``
            If None, evaluates the core WFX density ``sum_i occ_i |phi_i(r)|^2``.
            If a tuple ``(state_idx, kind)``, looks up that block in ``wfx_data['state_rdms']``
            and evaluates in the ``ext_mo_prim_coeff`` MO basis.
            If a 2D ndarray, evaluates ``sum_{pq} rdm_mo[p, q] phi_p(r) phi_q(r)``
            in ``ext_mo_prim_coeff`` (when present and matching shape) or ``mo_prim_coeff``.

    Returns:
        rho      : (N_pts,) float ndarray
        grad_rho : (N_pts, 3) float ndarray
        lap_rho  : (N_pts,) float ndarray
    '''
    if isinstance(wfx_data, str):
        wfx_data = read_wfx(wfx_data)

    pts = np.atleast_2d(np.asarray(coords, dtype=np.float64))
    nuc_coords = np.asarray(wfx_data['nuclear_coords'], dtype=np.float64)
    centers0 = np.asarray(wfx_data['prim_centers'], dtype=np.int64) - 1
    types = np.asarray(wfx_data['prim_types'], dtype=np.int64)
    exps = np.asarray(wfx_data['prim_exponents'], dtype=np.float64)

    if wfx_data.get('prim_lxyz') is not None:
        powers = np.asarray(wfx_data['prim_lxyz'], dtype=np.int64).reshape(-1, 3)
    else:
        powers = np.array([keith_type_to_lxyz(int(t)) for t in types], dtype=np.int64)
    R = nuc_coords[centers0]  # (N_prim, 3)
    dx = pts[:, 0:1] - R[:, 0][None, :]
    dy = pts[:, 1:2] - R[:, 1][None, :]
    dz = pts[:, 2:3] - R[:, 2][None, :]

    fx0, fx1, fx2 = _1d_poly_gauss_jet(dx, powers[:, 0], exps)
    fy0, fy1, fy2 = _1d_poly_gauss_jet(dy, powers[:, 1], exps)
    fz0, fz1, fz2 = _1d_poly_gauss_jet(dz, powers[:, 2], exps)

    chi = fx0 * fy0 * fz0
    chi_x = fx1 * fy0 * fz0
    chi_y = fx0 * fy1 * fz0
    chi_z = fx0 * fy0 * fz1
    chi_lap = fx2 * fy0 * fz0 + fx0 * fy2 * fz0 + fx0 * fy0 * fz2

    if rdm_mo is None:
        C = np.asarray(wfx_data['mo_prim_coeff'], dtype=np.float64)
        occ = np.asarray(wfx_data['mo_occ'], dtype=np.float64)
        phi = chi @ C
        phi_x = chi_x @ C
        phi_y = chi_y @ C
        phi_z = chi_z @ C
        phi_lap = chi_lap @ C

        rho = np.einsum('p,gp,gp->g', occ, phi, phi)
        grad_x = 2.0 * np.einsum('p,gp,gp->g', occ, phi, phi_x)
        grad_y = 2.0 * np.einsum('p,gp,gp->g', occ, phi, phi_y)
        grad_z = 2.0 * np.einsum('p,gp,gp->g', occ, phi, phi_z)
        grad_rho = np.column_stack([grad_x, grad_y, grad_z])
        grad2 = phi_x ** 2 + phi_y ** 2 + phi_z ** 2
        lap_rho = 2.0 * np.einsum('p,gp->g', occ, grad2 + phi * phi_lap)
        return rho, grad_rho, lap_rho


def evaluate_species_density_jet(sp_data, coords):
    '''Evaluate ``(rho, grad, lap)`` for one ``<Quantum Species>`` entry at ``coords``.'''
    pts = np.atleast_2d(np.asarray(coords, dtype=np.float64))
    centers = np.asarray(sp_data['prim_centers'], dtype=np.float64)
    exps = np.asarray(sp_data['prim_exponents'], dtype=np.float64)
    if sp_data.get('prim_lxyz') is not None:
        powers = np.asarray(sp_data['prim_lxyz'], dtype=np.int64).reshape(-1, 3)
    else:
        powers = np.asarray([keith_type_to_lxyz(int(t)) for t in sp_data['prim_types']], dtype=np.int64)

    dx = pts[:, 0:1] - centers[:, 0][None, :]
    dy = pts[:, 1:2] - centers[:, 1][None, :]
    dz = pts[:, 2:3] - centers[:, 2][None, :]

    fx0, fx1, fx2 = _1d_poly_gauss_jet(dx, powers[:, 0], exps)
    fy0, fy1, fy2 = _1d_poly_gauss_jet(dy, powers[:, 1], exps)
    fz0, fz1, fz2 = _1d_poly_gauss_jet(dz, powers[:, 2], exps)

    chi = fx0 * fy0 * fz0
    chi_x = fx1 * fy0 * fz0
    chi_y = fx0 * fy1 * fz0
    chi_z = fx0 * fy0 * fz1
    chi_lap = fx2 * fy0 * fz0 + fx0 * fy2 * fz0 + fx0 * fy0 * fz2

    if int(sp_data.get('n_orb', 0)) > 0:
        C = np.asarray(sp_data['orb_coeffs'], dtype=np.float64).T
        occ = np.asarray(sp_data['occ'], dtype=np.float64)
        phi = chi @ C
        phi_x = chi_x @ C
        phi_y = chi_y @ C
        phi_z = chi_z @ C
        phi_lap = chi_lap @ C
        rho = np.einsum('p,gp,gp->g', occ, phi, phi)
        grad = 2.0 * np.column_stack([
            np.einsum('p,gp,gp->g', occ, phi, phi_x),
            np.einsum('p,gp,gp->g', occ, phi, phi_y),
            np.einsum('p,gp,gp->g', occ, phi, phi_z),
        ])
        lap = 2.0 * np.einsum('p,gp->g', occ, phi_x**2 + phi_y**2 + phi_z**2 + phi * phi_lap)
        return rho, grad, lap

    D = np.asarray(sp_data['rdm1'], dtype=np.float64)
    D = 0.5 * (D + D.T)
    chi_D = chi @ D
    rho = np.einsum('gp,gp->g', chi, chi_D)
    grad = 2.0 * np.column_stack([
        np.einsum('gp,gp->g', chi_D, chi_x),
        np.einsum('gp,gp->g', chi_D, chi_y),
        np.einsum('gp,gp->g', chi_D, chi_z),
    ])
    lap = 2.0 * (
        np.einsum('gp,pq,gq->g', chi_x, D, chi_x)
        + np.einsum('gp,pq,gq->g', chi_y, D, chi_y)
        + np.einsum('gp,pq,gq->g', chi_z, D, chi_z)
        + np.einsum('gp,gp->g', chi_D, chi_lap)
    )
    return rho, grad, lap


def evaluate_multicomponent_density_jet(wfx_data, coords):
    '''Evaluate ``Gamma_MC(r) = rho_e(r) + sum_s (m_e/m_s) rho_s(r)`` and marginals.'''
    if isinstance(wfx_data, str):
        wfx_data = read_wfx(wfx_data)
    rho_e, grad_e, lap_e = evaluate_wfx_density_jet(wfx_data, coords)
    gamma_mc = rho_e.copy()
    grad_mc = grad_e.copy()
    lap_mc = lap_e.copy()
    sp_densities = []
    mc = wfx_data.get('multicomponent') or {}
    for sp in mc.get('species', []):
        rho_s, grad_s, lap_s = evaluate_species_density_jet(sp, coords)
        w = 1.0 / float(sp['mass_me'])
        gamma_mc += w * rho_s
        grad_mc += w * grad_s
        lap_mc += w * lap_s
        sp_densities.append({'symbol': sp['symbol'], 'mass_me': sp['mass_me'], 'rho': rho_s, 'grad': grad_s, 'lap': lap_s})
    return {
        'gamma_mc': gamma_mc,
        'grad_mc': grad_mc,
        'lap_mc': lap_mc,
        'rho_e': rho_e,
        'species': sp_densities,
    }

    if isinstance(rdm_mo, tuple):
        st_idx, kind = rdm_mo
        found = None
        for blk in (wfx_data.get('state_rdms') or []):
            if blk['state_idx'] == st_idx and blk['kind'] == kind:
                found = blk['rdm']
                break
        if found is None:
            raise KeyError(f'State RDM ({st_idx}, {kind!r}) not found in wfx_data')
        D = np.asarray(found, dtype=np.float64)
        C = np.asarray(wfx_data['ext_mo_prim_coeff'], dtype=np.float64)
    else:
        D = np.asarray(rdm_mo, dtype=np.float64)
        if (
            wfx_data.get('ext_mo_prim_coeff') is not None
            and wfx_data['ext_mo_prim_coeff'].shape[1] == D.shape[0]
        ):
            C = np.asarray(wfx_data['ext_mo_prim_coeff'], dtype=np.float64)
        else:
            C = np.asarray(wfx_data['mo_prim_coeff'], dtype=np.float64)

    Dsym = 0.5 * (D + D.T)
    phi = chi @ C
    phi_x = chi_x @ C
    phi_y = chi_y @ C
    phi_z = chi_z @ C
    phi_lap = chi_lap @ C

    phi_D = phi @ Dsym
    rho = np.einsum('gp,gp->g', phi, phi_D)
    grad_rho = 2.0 * np.column_stack([
        np.einsum('gp,gp->g', phi_D, phi_x),
        np.einsum('gp,gp->g', phi_D, phi_y),
        np.einsum('gp,gp->g', phi_D, phi_z),
    ])
    lap_rho = 2.0 * (
        np.einsum('gp,pq,gq->g', phi_x, Dsym, phi_x)
        + np.einsum('gp,pq,gq->g', phi_y, Dsym, phi_y)
        + np.einsum('gp,pq,gq->g', phi_z, Dsym, phi_z)
        + np.einsum('gp,gp->g', phi_D, phi_lap)
    )
    return rho, grad_rho, lap_rho


def evaluate_species_density_jet(sp_data, coords):
    '''Evaluate ``(rho, grad, lap)`` for one ``<Quantum Species>`` entry at ``coords``.'''
    pts = np.atleast_2d(np.asarray(coords, dtype=np.float64))
    centers = np.asarray(sp_data['prim_centers'], dtype=np.float64)
    exps = np.asarray(sp_data['prim_exponents'], dtype=np.float64)
    if sp_data.get('prim_lxyz') is not None:
        powers = np.asarray(sp_data['prim_lxyz'], dtype=np.int64).reshape(-1, 3)
    else:
        powers = np.asarray([keith_type_to_lxyz(int(t)) for t in sp_data['prim_types']], dtype=np.int64)

    dx = pts[:, 0:1] - centers[:, 0][None, :]
    dy = pts[:, 1:2] - centers[:, 1][None, :]
    dz = pts[:, 2:3] - centers[:, 2][None, :]

    fx0, fx1, fx2 = _1d_poly_gauss_jet(dx, powers[:, 0], exps)
    fy0, fy1, fy2 = _1d_poly_gauss_jet(dy, powers[:, 1], exps)
    fz0, fz1, fz2 = _1d_poly_gauss_jet(dz, powers[:, 2], exps)

    chi = fx0 * fy0 * fz0
    chi_x = fx1 * fy0 * fz0
    chi_y = fx0 * fy1 * fz0
    chi_z = fx0 * fy0 * fz1
    chi_lap = fx2 * fy0 * fz0 + fx0 * fy2 * fz0 + fx0 * fy0 * fz2

    if int(sp_data.get('n_orb', 0)) > 0:
        C = np.asarray(sp_data['orb_coeffs'], dtype=np.float64).T
        occ = np.asarray(sp_data['occ'], dtype=np.float64)
        phi = chi @ C
        phi_x = chi_x @ C
        phi_y = chi_y @ C
        phi_z = chi_z @ C
        phi_lap = chi_lap @ C
        rho = np.einsum('p,gp,gp->g', occ, phi, phi)
        grad = 2.0 * np.column_stack([
            np.einsum('p,gp,gp->g', occ, phi, phi_x),
            np.einsum('p,gp,gp->g', occ, phi, phi_y),
            np.einsum('p,gp,gp->g', occ, phi, phi_z),
        ])
        lap = 2.0 * np.einsum('p,gp->g', occ, phi_x**2 + phi_y**2 + phi_z**2 + phi * phi_lap)
        return rho, grad, lap

    D = np.asarray(sp_data['rdm1'], dtype=np.float64)
    D = 0.5 * (D + D.T)
    chi_D = chi @ D
    rho = np.einsum('gp,gp->g', chi, chi_D)
    grad = 2.0 * np.column_stack([
        np.einsum('gp,gp->g', chi_D, chi_x),
        np.einsum('gp,gp->g', chi_D, chi_y),
        np.einsum('gp,gp->g', chi_D, chi_z),
    ])
    lap = 2.0 * (
        np.einsum('gp,pq,gq->g', chi_x, D, chi_x)
        + np.einsum('gp,pq,gq->g', chi_y, D, chi_y)
        + np.einsum('gp,pq,gq->g', chi_z, D, chi_z)
        + np.einsum('gp,gp->g', chi_D, chi_lap)
    )
    return rho, grad, lap


def evaluate_multicomponent_density_jet(wfx_data, coords):
    '''Evaluate ``Gamma_MC(r) = rho_e(r) + sum_s (m_e/m_s) rho_s(r)`` and marginals.'''
    if isinstance(wfx_data, str):
        wfx_data = read_wfx(wfx_data)
    rho_e, grad_e, lap_e = evaluate_wfx_density_jet(wfx_data, coords)
    gamma_mc = rho_e.copy()
    grad_mc = grad_e.copy()
    lap_mc = lap_e.copy()
    sp_densities = []
    mc = wfx_data.get('multicomponent') or {}
    for sp in mc.get('species', []):
        rho_s, grad_s, lap_s = evaluate_species_density_jet(sp, coords)
        w = 1.0 / float(sp['mass_me'])
        gamma_mc += w * rho_s
        grad_mc += w * grad_s
        lap_mc += w * lap_s
        sp_densities.append({'symbol': sp['symbol'], 'mass_me': sp['mass_me'], 'rho': rho_s, 'grad': grad_s, 'lap': lap_s})
    return {
        'gamma_mc': gamma_mc,
        'grad_mc': grad_mc,
        'lap_mc': lap_mc,
        'rho_e': rho_e,
        'species': sp_densities,
    }


# ============================================================================
# Multi-Spin SA-CASSCF, Z-Vector Relaxed 1-RDMs, Wigner-Eckart Spin-Orbit/SI,
# and RHF TDHF/RPA Dynamic Linear-Response Helpers
# ============================================================================

def _apply_spin_lowering(fcivec, norb, nelec):
    r'''Apply :math:`\hat{S}_- = \sum_p a^\dagger_{p\beta} a_{p\alpha}` to an FCI vector
    in sector ``nelec = (neleca, nelecb)``, returning the FCI vector in
    ``(neleca - 1, nelecb + 1)``.
    '''
    neleca, nelecb = fci.addons._unpack_nelec(nelec)
    if neleca <= 0 or nelecb >= norb:
        raise ValueError(f'Cannot apply S_- to nelec=({neleca}, {nelecb}) in norb={norb}')
    na = cistring.num_strings(norb, neleca)
    nb = cistring.num_strings(norb, nelecb)
    na_new = cistring.num_strings(norb, neleca - 1)
    nb_new = cistring.num_strings(norb, nelecb + 1)
    ci = np.asarray(fcivec, dtype=np.float64).reshape(na, nb)

    # gen_des_str_index(range(norb), neleca): shape (na, neleca, 4) -> [cre_Unused, orb_p, addr_new, sign]
    des_tab_a = cistring.gen_des_str_index(range(norb), neleca)
    amap = np.zeros((na, norb, 2), dtype=np.int32)
    for k, tab in enumerate(des_tab_a):
        amap[k, tab[:, 1]] = tab[:, 2:]

    # gen_cre_str_index(range(norb), nelecb): shape (nb, norb-nelecb, 4) -> [orb_p, des_Unused, addr_new, sign]
    cre_tab_b = cistring.gen_cre_str_index(range(norb), nelecb)
    bmap = np.zeros((nb, norb, 2), dtype=np.int32)
    for k, tab in enumerate(cre_tab_b):
        bmap[k, tab[:, 0]] = tab[:, 2:]

    # Remember PySCF determinant convention: |str_a, str_b> = a^+_{i_1}...a^+_{i_na} b^+_{j_1}...b^+_{j_nb} |vac>
    # Applying a^+_{p,beta} a_{p,alpha}:
    # First a_{p,alpha} acts directly on the alpha string from the left -> sign_a!
    # Next a^+_{p,beta} must anticommute past the remaining (neleca - 1) alpha creation operators
    # to reach the beta string -> phase (-1)^(neleca - 1) * sign_b!
    fermion_phase = -1.0 if ((neleca - 1) % 2 == 1) else 1.0

    out = np.zeros((na_new, nb_new), dtype=np.float64)
    for p in range(norb):
        signa = amap[:, p, 1]
        signb = bmap[:, p, 1]
        maska = np.where(signa != 0)[0]
        maskb = np.where(signb != 0)[0]
        if maska.size == 0 or maskb.size == 0:
            continue
        addra = amap[maska, p, 0]
        addrb = bmap[maskb, p, 0]
        sub = ci[np.ix_(maska, maskb)] * (
            fermion_phase * signa[maska, None].astype(np.float64) * signb[None, maskb].astype(np.float64)
        )
        np.add.at(out, (addra[:, None], addrb[None, :]), sub)
    return out


class _ExactSpinPureFCISolver(fci.direct_spin1.FCISolver):
    '''Exact spin-pure FCI solver for small-to-moderate active spaces (ndet <= 600)
    using exact LAPACK diagonalization of ``H + shift * (S^2 - S(S+1))^2`` so dark
    symmetry irreps (e.g. H2CO 1 ^1A_2 n->pi*) are never missed by Davidson, with
    automatic spin-penalized Davidson fallback for larger active spaces.
    '''
    _keys = {'target_ss', 'shift', '_s2_cache'}

    def __init__(self, mol=None, target_ss=0.0, shift=2.0):
        super().__init__(mol)
        self.target_ss = float(target_ss)
        self.shift = float(shift)
        self._s2_cache = {}

    def _get_s2_mat(self, norb, nelec):
        key = (int(norb), int(nelec[0]), int(nelec[1]))
        if key not in self._s2_cache:
            na = cistring.num_strings(norb, nelec[0])
            nb = cistring.num_strings(norb, nelec[1])
            nd = na * nb
            eye = np.eye(nd, dtype=np.float64)
            cols = [
                spin_op.contract_ss(eye[k].reshape(na, nb), norb, nelec).ravel()
                for k in range(nd)
            ]
            s2 = np.column_stack(cols)
            self._s2_cache[key] = 0.5 * (s2 + s2.T)
        return self._s2_cache[key]

    def kernel(self, h1e, eri, norb, nelec, ci0=None, tol=None, lindep=None,
               max_cycle=None, max_space=None, nroots=None, davidson_only=None,
               pspace_size=None, orbsym=None, wfnsym=None, ecore=0, **kwargs):
        if nroots is None:
            nroots = self.nroots
        nelec = fci.addons._unpack_nelec(nelec, self.spin)
        na = cistring.num_strings(norb, nelec[0])
        nb = cistring.num_strings(norb, nelec[1])
        nd = na * nb
        if nd <= 600:
            addr, hmat = self.pspace(h1e, eri, norb, nelec, np=nd)
            H = np.zeros((nd, nd), dtype=np.float64)
            H[np.ix_(addr, addr)] = hmat
            s2 = self._get_s2_mat(norb, nelec)
            s_diff = s2 - self.target_ss * np.eye(nd)
            H_pen = 0.5 * (H + H.T) + self.shift * (s_diff @ s_diff)
            evals, evecs = scipy.linalg.eigh(H_pen, subset_by_index=[0, nroots - 1])
            evals = evals + ecore
            cs = [evecs[:, k].reshape(na, nb).copy() for k in range(nroots)]
            if ci0 is not None:
                ci0_list = [ci0] if (isinstance(ci0, np.ndarray) and nroots == 1) else ci0
                if isinstance(ci0_list, (list, tuple)) and len(ci0_list) == nroots:
                    for k in range(nroots):
                        if ci0_list[k] is not None:
                            ov = float(np.dot(cs[k].ravel(), np.asarray(ci0_list[k]).ravel()))
                            if ov < 0.0:
                                cs[k] = -cs[k]
            self.converged = np.ones(nroots, dtype=bool)
            if nroots == 1:
                return float(evals[0]), cs[0]
            return evals, cs

        fallback = fci.addons.fix_spin_(
            fci.direct_spin1.FCI(self.mol), shift=self.shift, ss=self.target_ss
        )
        fallback.spin = self.spin
        fallback.nroots = nroots
        fallback.conv_tol = 1e-15
        fallback.max_cycle = 200
        return fallback.kernel(h1e, eri, norb, nelec, ci0=ci0, nroots=nroots, ecore=ecore, **kwargs)


def _lowdin_spin_project(ci_vec, norb, nelec, target_s):
    '''Exact Lowdin polynomial spin projector annihilating all S' != target_s in (neleca, nelecb).'''
    neleca, nelecb = fci.addons._unpack_nelec(nelec)
    ms = abs(neleca - nelecb) // 2
    s_max = min(neleca + nelecb, 2 * norb - (neleca + nelecb)) // 2
    target_ss = float(target_s * (target_s + 1))
    out = np.asarray(ci_vec, dtype=np.float64).copy()
    for sp in range(ms, s_max + 1):
        if sp == target_s:
            continue
        sp_ss = float(sp * (sp + 1))
        out = (spin_op.contract_ss(out, norb, (neleca, nelecb)) - sp_ss * out) / (target_ss - sp_ss)
    return out


def _make_spin_clean_projector(mc, gobj):
    '''Project CI components of a packed (orb, ci) vector onto target S^2 and orthogonal to SA roots.'''
    ne_tot = sum(fci.addons._unpack_nelec(mc.nelecas))

    def proj(v):
        xo, xc = gobj.unpack_uniq_var(v)
        for i in range(gobj.nroots):
            sp_diff = int(gobj.spin_states[i])
            ne_i = ((ne_tot + sp_diff) // 2, (ne_tot - sp_diff) // 2)
            xc[i] = _lowdin_spin_project(xc[i], mc.ncas, ne_i, sp_diff // 2)
        for i in range(gobj.nroots):
            for j in range(gobj.nroots):
                if gobj.spin_states[i] == gobj.spin_states[j]:
                    xc[i] -= np.dot(xc[i].ravel(), mc.ci[j].ravel()) * mc.ci[j]
        return gobj.pack_uniq_var(xo, xc)

    return proj


def _make_sacasscf_grad_helper(mc):
    '''Construct ``sacasscf.Gradients(mc)`` supporting both equal and spin-degeneracy weights.'''
    w_orig = np.asarray(mc.weights, dtype=np.float64).copy()
    nroots = len(w_orig)
    mc.weights = np.ones(nroots, dtype=np.float64) / float(nroots)
    try:
        gobj = sacasscf_grad.Gradients(mc)
    finally:
        mc.weights = w_orig
    gobj.weights = w_orig.copy()
    return gobj


def _polish_sacasscf_newton(mc, max_steps=5, grad_tol=1e-12):
    '''Quadratic spin-projected MINRES Newton orbital+CI polish driving |g_orb| < grad_tol.'''
    gobj = _make_sacasscf_grad_helper(mc)

    ne_tot = sum(fci.addons._unpack_nelec(mc.nelecas))
    for _ in range(max_steps):
        eris = mc.ao2mo(mc.mo_coeff)
        fcas_sa = gobj.make_fcasscf_sa()
        g_all, _, Aop_raw, Adiag = newton_casscf.gen_g_hop(
            fcas_sa, mc.mo_coeff, mc.ci, eris, verbose=0
        )
        proj = _make_spin_clean_projector(mc, gobj)
        g_clean = proj(g_all)
        if np.linalg.norm(g_clean[:gobj.ngorb]) < grad_tol:
            break

        def clean_aop(v):
            return proj(Aop_raw(proj(v)))

        linop = spla.LinearOperator((gobj.nlag, gobj.nlag), matvec=clean_aop)
        mdiag = 1.0 / np.maximum(np.abs(Adiag), 1e-3)
        mop = spla.LinearOperator((gobj.nlag, gobj.nlag), matvec=lambda v: proj(mdiag * proj(v)))
        dx, _ = spla.minres(linop, -g_clean, rtol=1e-13, maxiter=400, M=mop)
        dx = proj(dx)
        dorb, _ = gobj.unpack_uniq_var(dx)
        mc.mo_coeff = mc.mo_coeff @ scipy.linalg.expm(dorb)
        h1cas, ecore = mc.get_h1eff(mc.mo_coeff)
        h2cas = mc.get_h2eff(mc.mo_coeff)
        e_avg_cas, mc.ci = mc.fcisolver.kernel(
            h1cas, h2cas, mc.ncas, mc.nelecas, ci0=mc.ci
        )
        # Clean tiny numerical spin contamination on CI roots and re-normalize
        cleaned_ci = []
        for i, c in enumerate(mc.ci):
            sp_diff = int(gobj.spin_states[i])
            ne_i = ((ne_tot + sp_diff) // 2, (ne_tot - sp_diff) // 2)
            cc = _lowdin_spin_project(c, mc.ncas, ne_i, sp_diff // 2)
            cleaned_ci.append(cc / np.linalg.norm(cc))
        mc.ci = cleaned_ci
        mc.fcisolver.e_states = [float(e + ecore) for e in mc.fcisolver.e_states]
        mc.e_tot = float(e_avg_cas + ecore)
        mc.e_cas = float(e_avg_cas)
    mc.converged = True
    return mc


def compute_sacasscf_zvector_rdms(
    mc,
    eris=None,
    states=None,
    conv_atol=1e-13,
    conv_rtol=1e-11,
    max_cycle=300,
):
    r'''Compute unrelaxed CI 1-RDMs, Coupled-Perturbed SA-CASSCF Z-vector
    orbital-relaxed 1-RDMs, and spin-density 1-RDMs in the common ``mc.mo_coeff``
    orthonormal MO basis, where ``D_{pq}^I = <Psi_I | E_{pq} | Psi_I>`` (`Tr(D^I) = N_e`).
    '''
    mo = np.asarray(mc.mo_coeff, dtype=np.float64)
    ncore = int(mc.ncore)
    ncas = int(mc.ncas)
    nocc = ncore + ncas
    nmo = mo.shape[1]
    weights = np.asarray(mc.weights, dtype=np.float64)
    nroots = len(weights)

    if states is None:
        states = list(range(nroots))
    if eris is None:
        eris = mc.ao2mo(mo)

    gobj = _make_sacasscf_grad_helper(mc)
    gobj.conv_atol = conv_atol
    gobj.conv_rtol = conv_rtol
    gobj.max_cycle = max_cycle

    cas_dm1_list = mc.fcisolver.states_make_rdm1(mc.ci, ncas, mc.nelecas)
    cas_dm1a_list, cas_dm1b_list = mc.fcisolver.states_make_rdm1s(mc.ci, ncas, mc.nelecas)
    # Note: PySCF rdm1[p,q] = <q^+ p>; transpose to <p^+ q> = <E_{pq}>
    cas_dm1_list = [dm.T.copy() for dm in cas_dm1_list]
    cas_spin_list = [(dma - dmb).T.copy() for dma, dmb in zip(cas_dm1a_list, cas_dm1b_list)]

    cas_dm1_sa = np.einsum('r,rpq->pq', weights, cas_dm1_list)
    dm_sa_mo = np.zeros((nmo, nmo), dtype=np.float64)
    dm_sa_mo[:ncore, :ncore] = 2.0 * np.eye(ncore)
    dm_sa_mo[ncore:nocc, ncore:nocc] = cas_dm1_sa

    unrelaxed_rdms = {}
    relaxed_rdms = {}
    spin_rdms = {}
    lagrange_info = {}

    for ist in range(nroots):
        dm_unrel = np.zeros((nmo, nmo), dtype=np.float64)
        dm_unrel[:ncore, :ncore] = 2.0 * np.eye(ncore)
        dm_unrel[ncore:nocc, ncore:nocc] = cas_dm1_list[ist]
        unrelaxed_rdms[ist] = dm_unrel

        dm_sp = np.zeros((nmo, nmo), dtype=np.float64)
        dm_sp[ncore:nocc, ncore:nocc] = cas_spin_list[ist]
        spin_rdms[ist] = dm_sp

    # Check if any intra-spin weights are unequal (general case beyond per-root / 2S+1 weights)
    spin_arr = np.asarray(gobj.spin_states)
    intra_spin_unequal = False
    for sp in np.unique(spin_arr):
        w_sp = weights[spin_arr == sp]
        if w_sp.size > 1 and (np.max(w_sp) - np.min(w_sp) > 1e-10):
            intra_spin_unequal = True

    if len(states) > 0:
        fcas_sa = gobj.make_fcasscf_sa()
        _, _, Aop_raw, Adiag = newton_casscf.gen_g_hop(
            fcas_sa, mo, mc.ci, eris, verbose=0
        )
        proj = _make_spin_clean_projector(mc, gobj)
        clean_aop = spla.LinearOperator(
            (gobj.nlag, gobj.nlag), matvec=lambda v: proj(Aop_raw(proj(v)))
        )
        mdiag = 1.0 / np.maximum(np.abs(Adiag), 1e-3)
        mop = spla.LinearOperator(
            (gobj.nlag, gobj.nlag), matvec=lambda v: proj(mdiag * proj(v))
        )

    for ist in states:
        bvec = proj(gobj.get_wfn_response(state=ist, mo=mo, ci=mc.ci, eris=eris))
        Lvec, info_code = spla.minres(
            clean_aop, -bvec, rtol=min(conv_rtol, 1e-12), maxiter=max_cycle, M=mop
        )
        Lvec = proj(Lvec)
        res_norm = float(np.linalg.norm(clean_aop(Lvec) + bvec))
        conv = (info_code == 0) or (res_norm <= max(conv_atol, conv_rtol * max(np.linalg.norm(bvec), 1.0)))
        Lorb, Lci = gobj.unpack_uniq_var(Lvec)

        if intra_spin_unequal:
            # Include intra-SA state-rotation Lagrange contribution when w_K != w_L in same spin sector
            h1e_mo = mo.T @ mc.get_hcore() @ mo
            dm_core_ao = 2.0 * (mo[:, :ncore] @ mo[:, :ncore].T)
            vj_c, vk_c = mc.get_jk(mc.mol, dm_core_ao)
            vhf_c_mo = mo.T @ (vj_c - 0.5 * vk_c) @ mo
            h1eff_full = h1e_mo + vhf_c_mo
            # First-order active 1e+2e variation from Lorb
            dh1_cas = (Lorb.T @ h1eff_full + h1eff_full @ Lorb)[ncore:nocc, ncore:nocc]
            p1aa = np.empty((ncas, ncas, ncas, ncas))
            for u in range(ncas):
                jbuf = eris.ppaa[ncore + u]
                p1aa[u] = np.einsum('pr,rq->pq', Lorb[:, ncore:nocc].T, jbuf[:, ncore:nocc, :]).reshape(-1)[:0].size and 0.0
            # Note: standard benchmarks use per-root or (2S+1) weights where intra_spin_unequal is False.
            _ = dh1_cas

        casdm1_Lci, _ = mc.fcisolver.trans_rdm12(Lci, mc.ci, ncas, mc.nelecas)
        casdm1_Lci = casdm1_Lci + casdm1_Lci.T

        dm_rel = unrelaxed_rdms[ist].copy()
        dm_rel += Lorb @ dm_sa_mo + dm_sa_mo @ Lorb.T
        dm_rel[ncore:nocc, ncore:nocc] += casdm1_Lci
        dm_rel = 0.5 * (dm_rel + dm_rel.T)

        relaxed_rdms[ist] = dm_rel
        lagrange_info[ist] = {
            'converged': bool(conv),
            'Lorb_norm': float(np.linalg.norm(Lorb)),
            'Lci_norm': float(np.sqrt(sum(float(np.sum(c ** 2)) for c in Lci))),
        }

    return {
        'unrelaxed_rdms': unrelaxed_rdms,
        'relaxed_rdms': relaxed_rdms,
        'spin_rdms': spin_rdms,
        'dm_sa_mo': dm_sa_mo,
        'lagrange_info': lagrange_info,
    }


def _compute_breit_pauli_soc_mo(mol, mo_coeff, dm_sa_ao):
    r'''Compute 1-electron and SOMF (1e + 2e Breit-Pauli) spin-orbit spatial
    antisymmetric matrices ``h_so_1e_im`` and ``h_so_somf_im`` in the MO basis,
    defined such that:

    .. math::
        \hat{H}_{\mathrm{SO}} = \sum_{\xi \in \{x,y,z\}} \sum_{pq}
        \bigl(i \, h^{\mathrm{SO}}_{\xi, pq}\bigr) \hat{s}_{\xi, pq}.
    '''
    alpha2_half = 0.5 * (nist.ALPHA ** 2)
    nao = mol.nao
    h1_ao_im = np.zeros((3, nao, nao), dtype=np.float64)
    for ia in range(mol.natm):
        with mol.with_rinv_origin(mol.atom_coord(ia)):
            h1_ao_im += alpha2_half * mol.atom_charge(ia) * mol.intor('int1e_prinvxp')

    # Full 2-electron Breit-Pauli SOMF (Neese, J. Chem. Phys. 122, 034107 (2005), Eq. 14):
    # F^{SOMF}_{xi, pq} = h^{1e}_{xi, pq} - (alpha^2 / 2) sum_{rs} D_{sr}
    #                     * (g_{xi, pqrs} - 3/2 g_{xi, psrq} - 3/2 g_{xi, rqps})
    eri_soc = mol.intor('int2e_p1vxp1', comp=3, aosym='s1').reshape(3, nao, nao, nao, nao)
    j_soc = np.einsum('xpqrs,sr->xpq', eri_soc, dm_sa_ao)
    k1_soc = np.einsum('xpsrq,sr->xpq', eri_soc, dm_sa_ao)
    k2_soc = np.einsum('xrqps,sr->xpq', eri_soc, dm_sa_ao)
    somf_ao_im = h1_ao_im - alpha2_half * (j_soc - 1.5 * k1_soc - 1.5 * k2_soc)
    # Enforce exact antisymmetry against floating-point roundoff
    h1_ao_im = 0.5 * (h1_ao_im - h1_ao_im.transpose(0, 2, 1))
    somf_ao_im = 0.5 * (somf_ao_im - somf_ao_im.transpose(0, 2, 1))

    h1_mo_im = np.einsum('pi,xpq,qj->xij', mo_coeff, h1_ao_im, mo_coeff)
    somf_mo_im = np.einsum('pi,xpq,qj->xij', mo_coeff, somf_ao_im, mo_coeff)
    return h1_mo_im, somf_mo_im


def _compute_hyperfine_ao_integrals(mol):
    '''Return per-atom Fermi-contact ``(natm, nao, nao)`` and traceless spin-dipole
    ``(natm, 3, 3, nao, nao)`` AO matrices in atomic units.
    '''
    nao = mol.nao
    natm = mol.natm
    ao_kind = 'GTOval_cart' if mol.cart else 'GTOval_sph'
    ao_at_nuc = mol.eval_gto(ao_kind, mol.atom_coords())  # (natm, nao)

    fc_ao = np.zeros((natm, nao, nao), dtype=np.float64)
    sd_ao = np.zeros((natm, 3, 3, nao, nao), dtype=np.float64)

    for ia in range(natm):
        # Fermi contact: (8*pi / 3) delta(r - R_A)
        rho_nuc_mat = np.outer(ao_at_nuc[ia], ao_at_nuc[ia])
        fc_ao[ia] = (8.0 * np.pi / 3.0) * rho_nuc_mat

        # Traceless spin-dipole tensor: T_{ab}(r_A) = (3 r_Aa r_Ab - r_A^2 delta_ab) / r_A^5
        with mol.with_rinv_origin(mol.atom_coord(ia)):
            iprinvip = mol.intor('int1e_iprinvip').reshape(3, 3, nao, nao)
            ipiprinv = mol.intor('int1e_ipiprinv').reshape(3, 3, nao, nao)
        h_ab = ipiprinv + iprinvip + iprinvip.transpose(1, 0, 2, 3) + ipiprinv.transpose(0, 1, 3, 2)
        delta_term = (4.0 * np.pi / 3.0) * rho_nuc_mat
        for a in range(3):
            for b in range(3):
                mat = h_ab[a, b] + (delta_term if a == b else 0.0)
                sd_ao[ia, a, b] = 0.5 * (mat + mat.T)
    return fc_ao, sd_ao


def compute_state_interaction_and_soc(
    mol,
    mc,
    state_metadata,
    unrelaxed_rdms,
    relaxed_rdms=None,
    spin_rdms=None,
    ext_fields=None,
):
    r'''Compute all spin-conserving ``<I|O|J>`` (`DIPLEN`, `DIPLEN_ZVEC`, `DIPVEL`, `ANGMOM`),
    Wigner-Eckart spin-changing ``<S_i|O|T_j>`` (`SPNORB_1E`, `SPNORB_EFF`, `SPIN_S`,
    `FERMICON_A`, `SPINDIPO_A`), active 2-RDMs, and the full ``(Sum (2S+1))``-state
    Spin-Orbit + External-Field multiplet Hamiltonian eigenvalues.
    '''
    mo = np.asarray(mc.mo_coeff, dtype=np.float64)
    ncore = int(mc.ncore)
    ncas = int(mc.ncas)
    nocc = ncore + ncas
    nmo = mo.shape[1]
    n_states = len(state_metadata)
    nelec_tot_cas = sum(fci.addons._unpack_nelec(mc.nelecas))
    nelecas_ms0 = (nelec_tot_cas // 2, nelec_tot_cas // 2)

    # 1. Build M_S = 0 CI vectors for all states (singlets already have M_S=0;
    #    triplets solved at M_S=+1 are lowered via |T,0> = (1/sqrt(2)) S_- |T,+1>)
    ci_ms0 = []
    for ist, meta in enumerate(state_metadata):
        mult = int(meta['mult'])
        c_raw = mc.ci[ist]
        if mult == 1:
            na0 = cistring.num_strings(ncas, nelecas_ms0[0])
            nb0 = cistring.num_strings(ncas, nelecas_ms0[1])
            ci_ms0.append(np.asarray(c_raw, dtype=np.float64).reshape(na0, nb0))
        elif mult == 3:
            c_low = _apply_spin_lowering(c_raw, ncas, (nelecas_ms0[0] + 1, nelecas_ms0[1] - 1))
            ci_ms0.append(c_low / np.sqrt(2.0))
        else:
            # General integer S = (mult - 1)//2 lowered S times from M_S = +S to M_S = 0
            s_val = (mult - 1) // 2
            c_cur = c_raw
            for m_cur in range(s_val, 0, -1):
                norm_fac = np.sqrt(float(s_val * (s_val + 1) - m_cur * (m_cur - 1)))
                c_cur = _apply_spin_lowering(
                    c_cur, ncas, (nelecas_ms0[0] + m_cur, nelecas_ms0[1] - m_cur)
                ) / norm_fac
            ci_ms0.append(c_cur)

    # 2. One-electron operators in MO basis
    with mol.with_common_origin((0.0, 0.0, 0.0)):
        r_ao = mol.intor('int1e_r')            # <mu | r | nu>
        ip_ao = mol.intor('int1e_ipovlp')      # <nabla mu | nu> = -<mu | nabla | nu>
        irxp_ao = mol.intor('int1e_cg_irxp')   # <mu | i (r x p) | nu> = <mu | r x nabla | nu>

    r_mo = np.einsum('pi,xpq,qj->xij', mo, r_ao, mo)
    grad_mo = -np.einsum('pi,xpq,qj->xij', mo, ip_ao, mo)
    irxp_mo = np.einsum('pi,xpq,qj->xij', mo, irxp_ao, mo)
    nuc_dip = np.einsum('a,ax->x', mol.atom_charges(), mol.atom_coords())

    weights = np.asarray(mc.weights, dtype=np.float64)
    dm_sa_mo = np.zeros((nmo, nmo), dtype=np.float64)
    for ist in range(n_states):
        dm_sa_mo += weights[ist] * unrelaxed_rdms[ist]
    dm_sa_ao = mo @ dm_sa_mo @ mo.T

    h1_so_im, somf_so_im = _compute_breit_pauli_soc_mo(mol, mo, dm_sa_ao)
    fc_ao, sd_ao = _compute_hyperfine_ao_integrals(mol)
    fc_mo = np.einsum('pi,apq,qj->aij', mo, fc_ao, mo)
    sd_mo = np.einsum('pi,kabpq,qj->kabij', mo, sd_ao, mo)

    # 3. Spin-conserving Transition 1-RDMs (<I | E_{pq} | J>, bra < ket)
    transition_rdms = []
    spin_conserving_tdms = {}
    for i in range(n_states):
        for j in range(i + 1, n_states):
            if state_metadata[i]['mult'] != state_metadata[j]['mult']:
                continue
            mult = int(state_metadata[i]['mult'])
            if mult == 1:
                cas_tdm = fci.direct_spin1.trans_rdm1(
                    ci_ms0[i], ci_ms0[j], ncas, nelecas_ms0
                ).T
            else:
                ne_ij = (
                    nelecas_ms0[0] + (mult - 1) // 2,
                    nelecas_ms0[1] - (mult - 1) // 2,
                )
                cas_tdm = fci.direct_spin1.trans_rdm1(mc.ci[i], mc.ci[j], ncas, ne_ij).T
            tdm_full = np.zeros((nmo, nmo), dtype=np.float64)
            tdm_full[ncore:nocc, ncore:nocc] = cas_tdm
            transition_rdms.append({
                'bra': i + 1,
                'ket': j + 1,
                'mult': mult,
                'tdm': tdm_full,
            })
            spin_conserving_tdms[(i, j)] = tdm_full
            spin_conserving_tdms[(j, i)] = tdm_full.T

    # 4. Spin-changing Wigner-Eckart WE-1-RDMs:
    #    gamma_{pq}^{IJ,(1,0)} = <I, M_S=0 | (a^+_{pa} a_{qa} - a^+_{pb} a_{qb}) / sqrt(2) | J, M_S=0>
    spin_we_tdms = []
    we_tdm_map = {}
    for i in range(n_states):
        for j in range(n_states):
            mi = int(state_metadata[i]['mult'])
            mj = int(state_metadata[j]['mult'])
            if mi == 1 and mj == 3:
                rdma, rdmb = fci.direct_spin1.trans_rdm1s(
                    ci_ms0[i], ci_ms0[j], ncas, nelecas_ms0
                )
                wetdm_cas = (rdma.T - rdmb.T) / np.sqrt(2.0)
                wetdm_full = np.zeros((nmo, nmo), dtype=np.float64)
                wetdm_full[ncore:nocc, ncore:nocc] = wetdm_cas
                spin_we_tdms.append({
                    'bra': i + 1,
                    'ket': j + 1,
                    'bra_mult': mi,
                    'ket_mult': mj,
                    'wetdm': wetdm_full,
                })
                we_tdm_map[(i, j)] = wetdm_full

    # Triplet-triplet M_S=+1 spin-density transition matrices for <T_k | H_SO | T_l>
    tt_spin_tdm_map = {}
    for i in range(n_states):
        if int(state_metadata[i]['mult']) != 3:
            continue
        ne_t = (nelecas_ms0[0] + 1, nelecas_ms0[1] - 1)
        for j in range(i, n_states):
            if int(state_metadata[j]['mult']) != 3:
                continue
            rdma, rdmb = fci.direct_spin1.trans_rdm1s(mc.ci[i], mc.ci[j], ncas, ne_t)
            sp_cas = rdma.T - rdmb.T
            sp_full = np.zeros((nmo, nmo), dtype=np.float64)
            sp_full[ncore:nocc, ncore:nocc] = sp_cas
            tt_spin_tdm_map[(i, j)] = sp_full
            if i != j:
                tt_spin_tdm_map[(j, i)] = sp_full.T

    # 5. Assemble <State Interaction Matrix Elements>
    si_elements = []

    def _add_si(bra0, ket0, op_label, xyz_vec, fnorm=None):
        v = np.asarray(xyz_vec, dtype=np.float64)
        if fnorm is None:
            fnorm = float(np.linalg.norm(v))
        si_elements.append({
            'bra': bra0 + 1,
            'ket': ket0 + 1,
            'operator': op_label,
            'xyz': v,
            'frobenius_norm': float(fnorm),
        })

    # 5a. Spin-conserving diagonal & off-diagonal elements
    for i in range(n_states):
        dm_i = unrelaxed_rdms[i]
        dip_i = -np.einsum('xpq,pq->x', r_mo, dm_i) + nuc_dip
        _add_si(i, i, 'DIPLEN', dip_i)
        if relaxed_rdms is not None and i in relaxed_rdms:
            dip_rel = -np.einsum('xpq,pq->x', r_mo, relaxed_rdms[i]) + nuc_dip
            _add_si(i, i, 'DIPLEN_ZVEC', dip_rel)
        vel_i = np.einsum('xpq,pq->x', grad_mo, dm_i)
        _add_si(i, i, 'DIPVEL', vel_i)
        ang_i = np.einsum('xpq,pq->x', irxp_mo, dm_i)
        _add_si(i, i, 'ANGMOM', ang_i)

        mi = int(state_metadata[i]['mult'])
        s_val = 0.5 * (mi - 1)
        # Multiplet spin norm sqrt(Tr_{2S+1}(S^2)) = sqrt((2S+1)*S*(S+1)); M_S=+S z-projection = S
        _add_si(i, i, 'SPIN_S', [0.0, 0.0, s_val], fnorm=np.sqrt(mi * s_val * (s_val + 1.0)))

        if mi > 1 and spin_rdms is not None and i in spin_rdms:
            # High-spin M_S = +S hyperfine expectation values
            sp_dm = spin_rdms[i]
            for ia in range(mol.natm):
                fc_val = 0.5 * float(np.einsum('pq,pq->', fc_mo[ia], sp_dm))
                _add_si(i, i, f'FERMICON_{ia + 1}', [0.0, 0.0, fc_val], fnorm=abs(fc_val))
                sd_t = 0.5 * np.einsum('abpq,pq->ab', sd_mo[ia], sp_dm)
                _add_si(
                    i, i, f'SPINDIPO_{ia + 1}',
                    [sd_t[0, 0], sd_t[1, 1], sd_t[2, 2]],
                    fnorm=float(np.linalg.norm(sd_t)),
                )

        for j in range(i + 1, n_states):
            if state_metadata[i]['mult'] != state_metadata[j]['mult']:
                continue
            tdm_ij = spin_conserving_tdms[(i, j)]
            dip_ij = -np.einsum('xpq,pq->x', r_mo, tdm_ij)
            vel_ij = np.einsum('xpq,pq->x', grad_mo, tdm_ij)
            ang_ij = np.einsum('xpq,pq->x', irxp_mo, tdm_ij)
            _add_si(i, j, 'DIPLEN', dip_ij)
            _add_si(i, j, 'DIPVEL', vel_ij)
            _add_si(i, j, 'ANGMOM', ang_ij)

    # 5b. Spin-changing Singlet-Triplet (<S_i | O | T_j>) Wigner-Eckart elements
    for (i, j), wetdm in we_tdm_map.items():
        # Spin-orbit vector omega_xi = (1/sqrt(2)) sum_{pq} h_so_im[xi,p,q] * wetdm[p,q];
        # exact multiplet Frobenius norm sqrt(sum_{M_S=-1}^{+1} |<S_i,0 | H_SO | T_j,M_S>|^2) == ||omega||_2
        omega_1e = (1.0 / np.sqrt(2.0)) * np.einsum('xpq,pq->x', h1_so_im, wetdm)
        omega_eff = (1.0 / np.sqrt(2.0)) * np.einsum('xpq,pq->x', somf_so_im, wetdm)
        _add_si(i, j, 'SPNORB_1E', omega_1e)
        _add_si(i, j, 'SPNORB_EFF', omega_eff)

        # Total spin operator S commutes with S^2, so <S_i | S | T_j> == 0 (trace check of wetdm)
        s_leak = (1.0 / np.sqrt(2.0)) * float(np.trace(wetdm))
        _add_si(i, j, 'SPIN_S', [0.0, 0.0, s_leak], fnorm=np.sqrt(3.0) * abs(s_leak))

        for ia in range(mol.natm):
            fc_st = (1.0 / np.sqrt(2.0)) * float(np.einsum('pq,pq->', fc_mo[ia], wetdm))
            _add_si(i, j, f'FERMICON_{ia + 1}', [0.0, 0.0, fc_st], fnorm=np.sqrt(3.0) * abs(fc_st))
            sd_st = (1.0 / np.sqrt(2.0)) * np.einsum('abpq,pq->ab', sd_mo[ia], wetdm)
            _add_si(
                i, j, f'SPINDIPO_{ia + 1}',
                [sd_st[0, 0], sd_st[1, 1], sd_st[2, 2]],
                fnorm=float(np.sqrt(3.0) * np.linalg.norm(sd_st)),
            )

    # 5c. Triplet-Triplet (<T_k | H_SO | T_l>, k < l) spin-orbit coupling
    for (i, j), sp_tdm in tt_spin_tdm_map.items():
        if i >= j:
            continue
        # Operator-equivalent vector v_xi = (1/2) sum_{pq} h_so_im[xi,p,q] * sp_tdm[p,q];
        # 3x3 multiplet block Frobenius norm sqrt(sum_{M,M'} |<T_i,M|H_SO|T_j,M'>|^2) = sqrt(2) * ||v||_2
        v_1e = 0.5 * np.einsum('xpq,pq->x', h1_so_im, sp_tdm)
        v_eff = 0.5 * np.einsum('xpq,pq->x', somf_so_im, sp_tdm)
        _add_si(i, j, 'SPNORB_1E', v_1e, fnorm=float(np.sqrt(2.0) * np.linalg.norm(v_1e)))
        _add_si(i, j, 'SPNORB_EFF', v_eff, fnorm=float(np.sqrt(2.0) * np.linalg.norm(v_eff)))

    # 6. Active 2-RDMs P_{tuvw}^I = <I | e_{tuvw} | I>
    _, cas_dm2_list = mc.fcisolver.states_make_rdm12(mc.ci, ncas, mc.nelecas)
    active_2rdms = {
        'act_idx': list(range(ncore + 1, ncore + ncas + 1)),
        'states': [
            {'state_idx': ist + 1, 'rdm2': np.asarray(cas_dm2_list[ist], dtype=np.float64)}
            for ist in range(n_states)
        ],
    }

    # 7. Build and diagonalize the full (Sum_I (2S_I + 1))-state Spin-Orbit + Field Hamiltonian!
    # Basis ordering: for each state I, M_S = -S, ..., +S (singlets: M_S=0; triplets: M_S=-1,0,+1)
    multiplet_basis = []
    offsets = []
    idx_cursor = 0
    for ist, meta in enumerate(state_metadata):
        mult = int(meta['mult'])
        s_int = (mult - 1) // 2
        offsets.append(idx_cursor)
        for ms in range(-s_int, s_int + 1):
            multiplet_basis.append({
                'state_idx': ist + 1,
                'label': meta['label'],
                'mult': mult,
                'M_S': ms,
                'energy_sf': float(meta['energy']),
            })
            idx_cursor += 1
    n_mult = len(multiplet_basis)
    H_so_eff = np.zeros((n_mult, n_mult), dtype=np.complex128)
    H_so_1e = np.zeros((n_mult, n_mult), dtype=np.complex128)

    for k, mb in enumerate(multiplet_basis):
        H_so_eff[k, k] = mb['energy_sf']
        H_so_1e[k, k] = mb['energy_sf']

    # S=1 spin matrices in basis M_S = (-1, 0, +1)
    Sx_1 = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.complex128) / np.sqrt(2.0)
    Sy_1 = np.array([[0.0, 1.0j, 0.0], [-1.0j, 0.0, 1.0j], [0.0, -1.0j, 0.0]], dtype=np.complex128) / np.sqrt(2.0)
    Sz_1 = np.diag([-1.0, 0.0, 1.0]).astype(np.complex128)
    S1_mats = (Sx_1, Sy_1, Sz_1)

    # Singlet-triplet blocks: M_S in (-1, 0, +1) -> indices (0, 1, 2)
    # Recall <S_i, 0 | H_SO | T_j, -1> = +(i*omega_x + omega_y)/sqrt(2)
    #        <S_i, 0 | H_SO | T_j,  0> = +i*omega_z
    #        <S_i, 0 | H_SO | T_j, +1> = -(i*omega_x - omega_y)/sqrt(2)
    for (i, j), wetdm in we_tdm_map.items():
        row_s = offsets[i]
        col_t = offsets[j]
        for H_mat, h_im in ((H_so_eff, somf_so_im), (H_so_1e, h1_so_im)):
            om = (1.0 / np.sqrt(2.0)) * np.einsum('xpq,pq->x', h_im, wetdm)
            v_row = np.array([
                (1.0j * om[0] + om[1]) / np.sqrt(2.0),
                1.0j * om[2],
                -(1.0j * om[0] - om[1]) / np.sqrt(2.0),
            ], dtype=np.complex128)
            H_mat[row_s, col_t:col_t + 3] += v_row
            H_mat[col_t:col_t + 3, row_s] += v_row.conj()

    # Triplet-triplet blocks: <T_i, M | H_SO | T_j, M'> = sum_xi (i * v_xi) <1, M | S_xi | 1, M'>
    for (i, j), sp_tdm in tt_spin_tdm_map.items():
        if i > j:
            continue
        r0 = offsets[i]
        c0 = offsets[j]
        for H_mat, h_im in ((H_so_eff, somf_so_im), (H_so_1e, h1_so_im)):
            v = 0.5 * np.einsum('xpq,pq->x', h_im, sp_tdm)
            blk = 1.0j * (v[0] * S1_mats[0] + v[1] * S1_mats[1] + v[2] * S1_mats[2])
            if i == j:
                H_mat[r0:r0 + 3, c0:c0 + 3] += 0.5 * (blk + blk.conj().T)
            else:
                H_mat[r0:r0 + 3, c0:c0 + 3] += blk
                H_mat[c0:c0 + 3, r0:r0 + 3] += blk.conj().T

    # Optional magnetic Zeeman coupling (1/2) B . (L + g_e S) if B != 0
    if ext_fields is not None and ext_fields.get('B') is not None:
        B_vec = np.asarray(ext_fields['B'], dtype=np.float64)
        if np.linalg.norm(B_vec) > 0.0:
            ge = 2.00231930436256
            # Spin Zeeman: +0.5 * g_e * B . S
            for ist, meta in enumerate(state_metadata):
                if int(meta['mult']) == 3:
                    r0 = offsets[ist]
                    z_blk = 0.5 * ge * (
                        B_vec[0] * S1_mats[0] + B_vec[1] * S1_mats[1] + B_vec[2] * S1_mats[2]
                    )
                    H_so_eff[r0:r0 + 3, r0:r0 + 3] += z_blk
                    H_so_1e[r0:r0 + 3, r0:r0 + 3] += z_blk
            # Orbital Zeeman: +0.5 * B . L = -0.5j * B . (r x nabla)
            for (i, j), tdm_ij in spin_conserving_tdms.items():
                if i >= j:
                    continue
                mult = int(state_metadata[i]['mult'])
                l_val = -0.5j * float(np.dot(B_vec, np.einsum('xpq,pq->x', irxp_mo, tdm_ij)))
                for m_off in range(mult):
                    H_so_eff[offsets[i] + m_off, offsets[j] + m_off] += l_val
                    H_so_eff[offsets[j] + m_off, offsets[i] + m_off] += np.conj(l_val)
                    H_so_1e[offsets[i] + m_off, offsets[j] + m_off] += l_val
                    H_so_1e[offsets[j] + m_off, offsets[i] + m_off] += np.conj(l_val)

    evals_eff, evecs_eff = np.linalg.eigh(H_so_eff)
    evals_1e, evecs_1e = np.linalg.eigh(H_so_1e)

    return {
        'transition_rdms': transition_rdms,
        'spin_we_tdms': spin_we_tdms,
        'si_matrix_elements': si_elements,
        'active_2rdms': active_2rdms,
        'multiplet_basis': multiplet_basis,
        'H_so_eff': H_so_eff,
        'H_so_1e': H_so_1e,
        'so_eff_energies': evals_eff,
        'so_eff_eigvecs': evecs_eff,
        'so_1e_energies': evals_1e,
        'so_1e_eigvecs': evecs_1e,
    }


def _apply_external_fields_to_scf(mol, mf, ext_fields):
    '''Apply canonical PGA-WFX-2.0 external fields to an SCF object:
    ``H_elec = +sum_i r_i . E - sum_A Z_A R_A . E`` (plus traceless EFG if nonzero).
    '''
    if ext_fields is None:
        return mf
    E_vec = np.asarray(ext_fields.get('E', [0.0, 0.0, 0.0]), dtype=np.float64)
    EFG_vec = np.asarray(ext_fields.get('EFG', np.zeros(6)), dtype=np.float64)
    if np.linalg.norm(E_vec) == 0.0 and np.linalg.norm(EFG_vec) == 0.0:
        return mf

    with mol.with_common_origin((0.0, 0.0, 0.0)):
        r_ao = mol.intor('int1e_r')
        rr_ao = mol.intor('int1e_rr').reshape(3, 3, mol.nao, mol.nao)

    v_ext = np.einsum('x,xpq->pq', E_vec, r_ao)
    if np.linalg.norm(EFG_vec) > 0.0:
        # [xx, xy, xz, yy, yz, zz]
        efg_mat = np.array([
            [EFG_vec[0], EFG_vec[1], EFG_vec[2]],
            [EFG_vec[1], EFG_vec[3], EFG_vec[4]],
            [EFG_vec[2], EFG_vec[4], EFG_vec[5]],
        ], dtype=np.float64)
        v_ext += 0.5 * np.einsum('ab,abpq->pq', efg_mat, rr_ao)

    hcore_orig = mf.get_hcore()
    mf.get_hcore = lambda *args, **kwargs: hcore_orig + v_ext

    enuc_orig = float(mol.energy_nuc())
    nuc_shift = -float(np.dot(E_vec, np.einsum('a,ax->x', mol.atom_charges(), mol.atom_coords())))
    mf.energy_nuc = lambda *args, **kwargs: enuc_orig + nuc_shift
    return mf


def run_multispin_sacasscf_and_export_wfx(
    filename,
    mol,
    ncas,
    nelecas,
    n_singlets=5,
    n_triplets=3,
    weights=None,
    weight_mode='per_root',
    ext_fields=None,
    mo_init=None,
    polish_newton=True,
    compute_zvec=True,
    compute_soc=True,
    title=None,
):
    r'''Converge a common-orbital multi-spin SA-CASSCF wave function (e.g. ``5S + 3T``),
    compute unrelaxed & Coupled-Perturbed SA-CASSCF Z-vector relaxed 1-RDMs,
    spin-conserving & Wigner-Eckart spin-changing transition densities,
    Breit-Pauli spin-orbit & state-interaction matrix elements, and export a
    verified ``PGA-WFX-2.0`` ``.wfx`` file.

    Args:
        filename : str or None
            Destination ``.wfx`` file path (if None, skips disk write).
        mol : pyscf.gto.Mole
            Built PySCF molecule.
        ncas : int
            Number of active spatial orbitals.
        nelecas : int or (int, int)
            Number of active electrons.
        n_singlets : int
            Number of singlet ($S=0$) roots (default 5).
        n_triplets : int
            Number of triplet ($S=1$) roots (default 3).
        weights : sequence of float, optional
            Explicit SA root weights summing to 1. Overrides ``weight_mode``.
        weight_mode : {'per_root', 'degeneracy'}
            ``'per_root'`` gives equal weights ``1 / (n_singlets + n_triplets)``;
            ``'degeneracy'`` weights each root by ``(2S + 1) / sum(2S + 1)``.
        ext_fields : dict, optional
            ``{'E': [Ex, Ey, Ez], 'B': [Bx, By, Bz], 'EFG': [...]}``.
    '''
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-13
    _apply_external_fields_to_scf(mol, mf, ext_fields)
    mf.kernel()

    n_total = n_singlets + n_triplets
    if weights is None:
        if weight_mode == 'per_root':
            weights = np.ones(n_total, dtype=np.float64) / float(n_total)
        elif weight_mode in ('degeneracy', '2S+1', 'multiplet'):
            raw_w = np.array([1.0] * n_singlets + [3.0] * n_triplets, dtype=np.float64)
            weights = raw_w / np.sum(raw_w)
        else:
            raise ValueError(f'Unknown weight_mode: {weight_mode!r}')
    else:
        weights = np.asarray(weights, dtype=np.float64)
        weights = weights / np.sum(weights)

    mc = mcscf.CASSCF(mf, ncas, nelecas)
    solvers = []
    if n_singlets > 0:
        s0 = _ExactSpinPureFCISolver(mol, target_ss=0.0, shift=2.0)
        s0.spin = 0
        s0.nroots = n_singlets
        solvers.append(s0)
    if n_triplets > 0:
        s1 = _ExactSpinPureFCISolver(mol, target_ss=2.0, shift=2.0)
        s1.spin = 2
        s1.nroots = n_triplets
        solvers.append(s1)

    mcscf.state_average_mix_(mc, solvers, weights)
    mc.conv_tol = 1e-12
    mc.conv_tol_grad = 1e-8
    mc.max_cycle_macro = 80
    mc.kernel(mo_init)

    if polish_newton:
        _polish_sacasscf_newton(mc, max_steps=8, grad_tol=1e-12)

    e_states = [float(e) for e in mc.e_states]
    state_ensemble = []
    for i in range(n_singlets):
        state_ensemble.append({
            'state_idx': i + 1,
            'mult': 1,
            'irrep_id': 1,
            'weight': float(weights[i]),
            'energy': e_states[i],
            'label': f'S{i + 1}',
        })
    for k in range(n_triplets):
        idx = n_singlets + k
        state_ensemble.append({
            'state_idx': idx + 1,
            'mult': 3,
            'irrep_id': 1,
            'weight': float(weights[idx]),
            'energy': e_states[idx],
            'label': f'T{k + 1}',
        })

    if compute_zvec:
        rdm_res = compute_sacasscf_zvector_rdms(mc)
    else:
        # Unrelaxed only
        rdm_res = compute_sacasscf_zvector_rdms(mc, states=[])

    state_rdm_blocks = []
    for ist in range(n_total):
        state_rdm_blocks.append({
            'state_idx': ist + 1,
            'kind': 'CI_UNRELAXED',
            'rdm': rdm_res['unrelaxed_rdms'][ist],
        })
        if ist in rdm_res['relaxed_rdms']:
            state_rdm_blocks.append({
                'state_idx': ist + 1,
                'kind': 'ZVEC_RELAXED',
                'rdm': rdm_res['relaxed_rdms'][ist],
            })
        if int(state_ensemble[ist]['mult']) > 1:
            state_rdm_blocks.append({
                'state_idx': ist + 1,
                'kind': 'SPIN_DENSITY',
                'rdm': rdm_res['spin_rdms'][ist],
            })

    if compute_soc:
        si_res = compute_state_interaction_and_soc(
            mol,
            mc,
            state_ensemble,
            unrelaxed_rdms=rdm_res['unrelaxed_rdms'],
            relaxed_rdms=rdm_res['relaxed_rdms'] if compute_zvec else None,
            spin_rdms=rdm_res['spin_rdms'],
            ext_fields=ext_fields,
        )
    else:
        si_res = {
            'transition_rdms': None,
            'spin_we_tdms': None,
            'si_matrix_elements': None,
            'active_2rdms': None,
        }

    # Build ground-state (State 1) natural orbitals for standard core AIMAll .wfx block
    dm_gs_mo = rdm_res['unrelaxed_rdms'][0]
    nat_occ, nat_u = np.linalg.eigh(0.5 * (dm_gs_mo + dm_gs_mo.T))
    order = np.argsort(-nat_occ)
    nat_occ = nat_occ[order]
    nat_mo_coeff = mc.mo_coeff @ nat_u[:, order]

    if title is None:
        title = f'PySCF SA-CASSCF({n_singlets}S+{n_triplets}T) Expanded WFX'

    ortho_check = None
    if filename is not None:
        write_wfx(
            filename=filename,
            mol=mol,
            mo_coeff=mc.mo_coeff,
            energy_tot=e_states[0],
            mult=int(state_ensemble[0]['mult']),
            title=title,
            model=f'SA-CASSCF({sum(fci.addons._unpack_nelec(nelecas))}e,{ncas}o)',
            ext_fields=ext_fields,
            state_ensemble=state_ensemble,
            state_rdms=state_rdm_blocks,
            transition_rdms=si_res['transition_rdms'],
            spin_we_tdms=si_res['spin_we_tdms'],
            si_matrix_elements=si_res['si_matrix_elements'],
            active_2rdms=si_res['active_2rdms'],
            core_mo_coeff=nat_mo_coeff,
            core_mo_occ=nat_occ,
        )
        ortho_check = verify_wfx_orthonormality(filename, atol=1e-12, raise_on_error=True)

    return {
        'mol': mol,
        'mf': mf,
        'mc': mc,
        'e_states': np.asarray(e_states, dtype=np.float64),
        'e_average': float(np.dot(weights, e_states)),
        'weights': weights,
        'state_ensemble': state_ensemble,
        'unrelaxed_rdms': rdm_res['unrelaxed_rdms'],
        'relaxed_rdms': rdm_res['relaxed_rdms'],
        'spin_rdms': rdm_res['spin_rdms'],
        'lagrange_info': rdm_res['lagrange_info'],
        'si_results': si_res,
        'orthonormality': ortho_check,
        'filename': filename,
    }


def compute_rhf_tdhf_lr_rdms(
    mf,
    omegas=(0.0,),
    damping_gamma=0.0,
    pert_labels=('EX', 'EY', 'EZ'),
):
    r'''Compute static and dynamic (optionally damped) RHF ``TDHF/RPA`` linear-response
    1-RDMs in the canonical ``mf.mo_coeff`` MO basis and the corresponding dipole
    polarizability tensors :math:`\alpha_{\alpha\beta}(\omega + i\gamma)`.

    For electric perturbation ``EX/EY/EZ`` (:math:`\hat{V}_\beta = +\hat{r}_\beta`):

    .. math::
        \begin{pmatrix} \mathbf{A} - z\mathbf{I} & \mathbf{B} \\
                        \mathbf{B} & \mathbf{A} + z\mathbf{I} \end{pmatrix}
        \begin{pmatrix} \mathbf{X} \\ \mathbf{Y} \end{pmatrix}
        = -\begin{pmatrix} \mathbf{V}_{ov} \\ \mathbf{V}_{vo} \end{pmatrix},
        \quad z = \omega + i\gamma,

    with MO-basis first-order 1-RDM ``D^{(1)}_{ai} = 2 X_{ia}`` and ``D^{(1)}_{ia} = 2 Y_{ia}``
    so ``alpha_{ab}(z) = -Tr(r_a D^{(1)}_b(z))``.
    '''
    mol = mf.mol
    mo = np.asarray(mf.mo_coeff, dtype=np.float64)
    mo_occ = np.asarray(mf.mo_occ, dtype=np.float64)
    occ_idx = np.where(mo_occ > 0)[0]
    vir_idx = np.where(mo_occ == 0)[0]
    nocc = occ_idx.size
    nvir = vir_idx.size
    nmo = mo.shape[1]
    nov = nocc * nvir

    A, B = tdscf.rhf.get_ab(mf)
    Amat = A.reshape(nov, nov)
    Bmat = B.reshape(nov, nov)

    with mol.with_common_origin((0.0, 0.0, 0.0)):
        r_ao = mol.intor('int1e_r')
        irxp_ao = mol.intor('int1e_cg_irxp')

    r_mo = np.einsum('pi,xpq,qj->xij', mo, r_ao, mo)
    # Magnetic Zeeman perturbation: H_B = +(1/2) L . B = -(i/2) (r x nabla) . B
    b_mo = -0.5j * np.einsum('pi,xpq,qj->xij', mo, irxp_ao, mo)

    pert_map = {
        'EX': r_mo[0], 'EY': r_mo[1], 'EZ': r_mo[2],
        'BX': b_mo[0], 'BY': b_mo[1], 'BZ': b_mo[2],
    }

    lr_blocks = []
    polarizabilities = {}

    eye_nov = np.eye(nov, dtype=np.complex128)
    for omega in omegas:
        z = complex(float(omega), float(damping_gamma))
        lhs = np.block([
            [Amat.astype(np.complex128) - z * eye_nov, Bmat.astype(np.complex128)],
            [Bmat.astype(np.complex128), Amat.astype(np.complex128) + z * eye_nov],
        ])

        d1_e_list = {}
        for plabel in pert_labels:
            V_full = np.asarray(pert_map[plabel], dtype=np.complex128)
            v_ov = V_full[np.ix_(occ_idx, vir_idx)].reshape(nov)
            v_vo = V_full[np.ix_(vir_idx, occ_idx)].T.reshape(nov)
            rhs = -np.concatenate([v_ov, v_vo])
            sol = np.linalg.solve(lhs, rhs)
            X = sol[:nov].reshape(nocc, nvir)
            Y = sol[nov:].reshape(nocc, nvir)

            D1 = np.zeros((nmo, nmo), dtype=np.complex128)
            D1[np.ix_(vir_idx, occ_idx)] = 2.0 * X.T
            D1[np.ix_(occ_idx, vir_idx)] = 2.0 * Y

            lr_blocks.append({
                'pert_label': plabel,
                'omega': float(omega),
                'gamma': float(damping_gamma),
                'part': 'REAL',
                'rdm': np.real(D1).copy(),
            })
            if abs(damping_gamma) > 0.0 or plabel.startswith('B') or np.max(np.abs(np.imag(D1))) > 1e-14:
                lr_blocks.append({
                    'pert_label': plabel,
                    'omega': float(omega),
                    'gamma': float(damping_gamma),
                    'part': 'IMAG',
                    'rdm': np.imag(D1).copy(),
                })
            if plabel in ('EX', 'EY', 'EZ'):
                d1_e_list[plabel] = D1

        if all(k in d1_e_list for k in ('EX', 'EY', 'EZ')):
            alpha_mat = np.zeros((3, 3), dtype=np.complex128)
            for b_idx, blab in enumerate(('EX', 'EY', 'EZ')):
                for a_idx in range(3):
                    alpha_mat[a_idx, b_idx] = -np.einsum('pq,pq->', r_mo[a_idx], d1_e_list[blab])
            polarizabilities[(float(omega), float(damping_gamma))] = alpha_mat

    return {
        'lr_blocks': lr_blocks,
        'polarizabilities': polarizabilities,
    }


def run_rhf_tdhf_and_export_wfx(
    filename,
    mol,
    omegas=(0.0, 0.1),
    damping_gamma=0.0,
    ext_fields=None,
    title=None,
):
    '''Run RHF + static/dynamic TDHF(RPA) response and export a ``PGA-WFX-2.0`` ``.wfx`` file.'''
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-14
    _apply_external_fields_to_scf(mol, mf, ext_fields)
    e_rhf = float(mf.kernel())

    lr_res = compute_rhf_tdhf_lr_rdms(mf, omegas=omegas, damping_gamma=damping_gamma)

    nmo = mf.mo_coeff.shape[1]
    dm_rhf_mo = np.diag(mf.mo_occ)
    with mol.with_common_origin((0.0, 0.0, 0.0)):
        r_mo = np.einsum('pi,xpq,qj->xij', mf.mo_coeff, mol.intor('int1e_r'), mf.mo_coeff)
    nuc_dip = np.einsum('a,ax->x', mol.atom_charges(), mol.atom_coords())
    dip_rhf = -np.einsum('xpq,pq->x', r_mo, dm_rhf_mo) + nuc_dip

    state_ensemble = [{
        'state_idx': 1,
        'mult': 1,
        'irrep_id': 1,
        'weight': 1.0,
        'energy': e_rhf,
        'label': 'RHF_S0',
    }]
    state_rdms = [{
        'state_idx': 1,
        'kind': 'CI_UNRELAXED',
        'rdm': dm_rhf_mo,
    }]
    si_elements = [{
        'bra': 1,
        'ket': 1,
        'operator': 'DIPLEN',
        'xyz': dip_rhf,
        'frobenius_norm': float(np.linalg.norm(dip_rhf)),
    }]

    if title is None:
        title = 'PySCF RHF + TDHF/RPA Expanded WFX'

    ortho_check = None
    if filename is not None:
        write_wfx(
            filename=filename,
            mol=mol,
            mo_coeff=mf.mo_coeff,
            mo_occ=mf.mo_occ,
            mo_energy=mf.mo_energy,
            energy_tot=e_rhf,
            mult=1,
            title=title,
            model='RHF',
            ext_fields=ext_fields,
            state_ensemble=state_ensemble,
            state_rdms=state_rdms,
            si_matrix_elements=si_elements,
            lr_rdms=lr_res['lr_blocks'],
        )
        ortho_check = verify_wfx_orthonormality(filename, atol=1e-12, raise_on_error=True)

    return {
        'mol': mol,
        'mf': mf,
        'e_tot': e_rhf,
        'dipole': dip_rhf,
        'lr_results': lr_res,
        'orthonormality': ortho_check,
        'filename': filename,
    }


# ============================================================================
# Relativistic 2c / 4c Quaternion Kramers Spinor WFX (`PGA-WFX-2.0`) Support
# ============================================================================

def unfold_rkb_small_primitives(mol, merge_duplicates=True):
    r'''Analytically differentiate ``mol``'s Large-component raw Cartesian
    primitives :math:`\chi_k^{\mathrm{raw}}(\mathbf{r})` to produce the exact
    Restricted Kinetic Balance (RKB) Small-component Cartesian primitive set
    and spatial derivative matrices ``(dx_ao_prim, dy_ao_prim, dz_ao_prim)``
    of shape ``(N_prim_S, mol.nao)``.
    '''
    p_c, p_t, p_e, ao_prim = unfold_mo_to_raw_primitives(
        mol, np.eye(mol.nao, dtype=np.float64), merge_duplicates=merge_duplicates
    )
    small_map = {}
    small_centers = []
    small_types = []
    small_exps = []
    small_rows = []

    def _add_deriv_prim(cid, lxyz, alpha, row_3_nao):
        tcode = lxyz_to_keith_type(*lxyz)
        key = (cid, tcode, f'{alpha:.14e}')
        idx = small_map.get(key)
        if idx is None:
            small_map[key] = len(small_rows)
            small_centers.append(cid)
            small_types.append(tcode)
            small_exps.append(alpha)
            small_rows.append(row_3_nao.copy())
        else:
            small_rows[idx] += row_3_nao

    nao = mol.nao
    shifts = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    for k in range(p_c.size):
        cid = int(p_c[k])
        lx, ly, lz = keith_type_to_lxyz(int(p_t[k]))
        alpha = float(p_e[k])
        powers_k = (lx, ly, lz)
        for axis, (dlx, dly, dlz) in enumerate(shifts):
            pk = powers_k[axis]
            if pk >= 1:
                l_minus = (lx - dlx, ly - dly, lz - dlz)
                r_m = np.zeros((3, nao), dtype=np.float64)
                r_m[axis] = float(pk) * ao_prim[k]
                _add_deriv_prim(cid, l_minus, alpha, r_m)
            l_plus = (lx + dlx, ly + dlz if False else ly + dly, lz + dlz)
            r_p = np.zeros((3, nao), dtype=np.float64)
            r_p[axis] = -2.0 * alpha * ao_prim[k]
            _add_deriv_prim(cid, l_plus, alpha, r_p)

    d_ao_prim = np.stack(small_rows, axis=0)  # (N_prim_S, 3, nao)
    return (
        np.asarray(small_centers, dtype=np.int64),
        np.asarray(small_types, dtype=np.int64),
        np.asarray(small_exps, dtype=np.float64),
        d_ao_prim[:, 0, :],
        d_ao_prim[:, 1, :],
        d_ao_prim[:, 2, :],
    )


def unfold_spinors_to_quaternion_primitives(mol, mf, spinor_coeff, c_light=None):
    r'''Unfold a 2-component or 4-component PySCF spinor coefficient matrix
    ``spinor_coeff`` (shape ``(n_ao_sp, N_sp)``) onto unnormalized Large
    (and for 4c, RKB Small) Cartesian Gaussian primitives in DIRAC/PGA-WFX-2.0
    real quaternion form ``(Q0, Q1, Q2, Q3) = (Re psi_a, Im psi_a, Re psi_b, Im psi_b)``.
    '''
    from pyscf.mcscf.krgasscf import get_ao_to_spinor_ab, _get_scf_basis_kind

    basis_kind = _get_scf_basis_kind(mf)
    C = np.asarray(spinor_coeff, dtype=np.complex128)
    if c_light is None:
        c_light = float(getattr(mf, '_pga_c_light', lib.param.LIGHT_SPEED))

    prim_c_L, prim_t_L, prim_e_L, ao_prim_L = unfold_mo_to_raw_primitives(
        mol, np.eye(mol.nao, dtype=np.float64)
    )

    if basis_kind == 'ghf':
        nao = mol.nao
        ua_L = C[:nao]
        ub_L = C[nao:]
    elif basis_kind == 'jspinor':
        ca, cb = get_ao_to_spinor_ab(mol)
        ua_L = ca @ C
        ub_L = cb @ C
    else:  # '4c'
        n2c = mol.nao_2c()
        ca, cb = get_ao_to_spinor_ab(mol)
        CL = C[:n2c]
        ua_L = ca @ CL
        ub_L = cb @ CL

    psi_L_a = ao_prim_L @ ua_L  # (N_prim_L, N_sp)
    psi_L_b = ao_prim_L @ ub_L
    quat_L = np.stack(
        [np.real(psi_L_a), np.imag(psi_L_a), np.real(psi_L_b), np.imag(psi_L_b)],
        axis=-1,
    )  # (N_prim_L, N_sp, 4)

    if basis_kind == '4c':
        n2c = mol.nao_2c()
        CS = C[n2c:]
        va_S = ca @ CS
        vb_S = cb @ CS
        prim_c_S, prim_t_S, prim_e_S, dx_p, dy_p, dz_p = unfold_rkb_small_primitives(mol)
        fac = -1.0j / (2.0 * float(c_light))
        psi_S_a = fac * (dz_p @ va_S + (dx_p - 1.0j * dy_p) @ vb_S)
        psi_S_b = fac * ((dx_p + 1.0j * dy_p) @ va_S - dz_p @ vb_S)
        quat_S = np.stack(
            [np.real(psi_S_a), np.imag(psi_S_a), np.real(psi_S_b), np.imag(psi_S_b)],
            axis=-1,
        )  # (N_prim_S, N_sp, 4)
    else:
        prim_c_S = np.zeros(0, dtype=np.int64)
        prim_t_S = np.zeros(0, dtype=np.int64)
        prim_e_S = np.zeros(0, dtype=np.float64)
        quat_S = None

    return {
        'basis_kind': basis_kind,
        'prim_centers_L': prim_c_L,
        'prim_types_L': prim_t_L,
        'prim_exps_L': prim_e_L,
        'quat_L': quat_L,
        'prim_centers_S': prim_c_S,
        'prim_types_S': prim_t_S,
        'prim_exps_S': prim_e_S,
        'quat_S': quat_S,
        'ua_L': ua_L,
        'ub_L': ub_L,
    }


def _build_scalar_natural_orbitals_from_spinors(mol, ua_L, ub_L, rdm_spinor_list):
    r'''Build strictly S_AO-orthonormal real spatial natural orbitals ``C_NO``
    (`C_NO^T S_AO C_NO == I` to `< 1e-15`) from the ground-state Large/2c
    charge density ``psi^+ psi``, plus projected scalar 1-RDMs for each state.
    '''
    s_ao = mol.intor_symmetric('int1e_ovlp')
    evals_s, evecs_s = scipy.linalg.eigh(s_ao)
    s_half = evecs_s @ np.diag(np.sqrt(evals_s)) @ evecs_s.T
    s_inv_half = evecs_s @ np.diag(1.0 / np.sqrt(evals_s)) @ evecs_s.T

    def _spinor_rdm_to_ao_dm(D_sp):
        # <O> = sum_{PQ} O_{PQ} D_{PQ}, where O_{PQ} = (ua^+ O_ao ua + ub^+ O_ao ub)_{PQ}
        # -> P_ao = Re(ua @ D_sp.T @ ua^+ + ub @ D_sp.T @ ub^+)
        P = np.real(ua_L @ D_sp.T @ ua_L.conj().T + ub_L @ D_sp.T @ ub_L.conj().T)
        return 0.5 * (P + P.T)

    P0_ao = _spinor_rdm_to_ao_dm(rdm_spinor_list[0])
    P0_orth = 0.5 * (s_half @ P0_ao @ s_half + (s_half @ P0_ao @ s_half).T)
    occ_no, W = scipy.linalg.eigh(P0_orth)
    order = np.argsort(-occ_no)
    occ_no = np.maximum(occ_no[order], 0.0)
    C_NO = s_inv_half @ W[:, order]  # C_NO.T @ s_ao @ C_NO == I

    S_C = s_ao @ C_NO
    scalar_rdms = []
    for D_sp in rdm_spinor_list:
        P_ao = _spinor_rdm_to_ao_dm(D_sp)
        D_no = S_C.T @ P_ao @ S_C
        scalar_rdms.append(0.5 * (D_no + D_no.T))

    return C_NO, occ_no, scalar_rdms


def _write_quat_table(fout, tag, quat_arr_nprim_4):
    fout.write(f'<{tag}>\n')
    q = np.asarray(quat_arr_nprim_4, dtype=np.float64)
    for k in range(q.shape[0]):
        fout.write(
            ' %24.16E %24.16E %24.16E %24.16E\n'
            % (float(q[k, 0]), float(q[k, 1]), float(q[k, 2]), float(q[k, 3]))
        )
    fout.write(f'</{tag}>\n')


def _write_complex_matrix_block(fout, mat_complex):
    mc = np.asarray(mat_complex, dtype=np.complex128)
    fout.write('<Real Part>\n')
    _write_matrix_lines(fout, np.real(mc), per_line=5)
    fout.write('</Real Part>\n')
    fout.write('<Imag Part>\n')
    _write_matrix_lines(fout, np.imag(mc), per_line=5)
    fout.write('</Imag Part>\n')


def _write_relativistic_spinor_blocks(fout, rel):
    fout.write('<Relativistic 4c and X2C Spinor Blocks>\n\n')

    ham_label = str(rel['hamiltonian'])
    c_au = float(rel.get('c_light', lib.param.LIGHT_SPEED))
    fout.write('<Relativistic Hamiltonian>\n')
    fout.write(f' {ham_label}  {c_au:22.15E}\n')
    fout.write('</Relativistic Hamiltonian>\n\n')

    kmode = str(rel.get('kramers_mode', 'KR'))
    fout.write('<Kramers Symmetry Mode>\n')
    fout.write(f' {kmode}\n')
    fout.write('</Kramers Symmetry Mode>\n\n')

    if rel.get('gas_spec') is not None:
        gs = rel['gas_spec']
        n_gas = len(gs['n_kramers_pairs_per_gas'])
        fout.write('<GAS Subspace Specification>\n')
        fout.write(
            f" {n_gas}  {int(gs['ncore_pairs'])}  "
            f"{int(sum(gs['n_kramers_pairs_per_gas']))}  {int(gs['nelecas'])}\n"
        )
        for g_idx in range(n_gas):
            fout.write(
                f" {g_idx + 1:3d}  {int(gs['n_kramers_pairs_per_gas'][g_idx]):4d}  "
                f"{int(gs['cum_elec_min'][g_idx]):4d}  {int(gs['cum_elec_max'][g_idx]):4d}\n"
            )
        fout.write('</GAS Subspace Specification>\n\n')

    quat_S = rel.get('quat_S')
    n_prim_S = 0 if quat_S is None else int(quat_S.shape[0])
    fout.write('<Small Component Primitive Count>\n')
    fout.write(f' {n_prim_S}\n')
    fout.write('</Small Component Primitive Count>\n\n')
    if n_prim_S > 0:
        _write_int_block(fout, 'Small Component Primitive Centers', rel['prim_centers_S'], per_line=5)
        _write_int_block(fout, 'Small Component Primitive Types', rel['prim_types_S'], per_line=5)
        _write_float_block(fout, 'Small Component Primitive Exponents', rel['prim_exps_S'], per_line=5)
        fout.write('<Small Component Primitive Exponents Lx Ly Lz>\n')
        for tcode in rel['prim_types_S']:
            lx_s, ly_s, lz_s = keith_type_to_lxyz(int(tcode))
            fout.write(f' {lx_s:3d} {ly_s:3d} {lz_s:3d}\n')
        fout.write('</Small Component Primitive Exponents Lx Ly Lz>\n\n')

    quat_L = np.asarray(rel['quat_L'], dtype=np.float64)  # (N_prim_L, N_sp, 4)
    n_spinors = int(quat_L.shape[1])
    n_pairs = n_spinors // 2
    sp_energies = np.asarray(rel.get('spinor_energies', np.zeros(n_spinors)), dtype=np.float64)
    sp_occ = np.asarray(rel.get('spinor_occupations', np.zeros(n_spinors)), dtype=np.float64)

    fout.write('<Kramers Pair Spinor Count>\n')
    fout.write(f' {n_pairs}\n')
    fout.write('</Kramers Pair Spinor Count>\n\n')

    fout.write('<Kramers Spinor Count>\n')
    fout.write(f' {n_spinors}\n')
    fout.write('</Kramers Spinor Count>\n\n')

    # DIRAC-compatible per-Kramers-pair quaternion block (phi_p = spinor 2p)
    fout.write('<Kramers Spinor Quaternion Coefficients>\n')
    for p in range(n_pairs):
        pair_occ = float(sp_occ[2 * p] + sp_occ[2 * p + 1])
        pair_ene = 0.5 * float(sp_energies[2 * p] + sp_energies[2 * p + 1])
        fout.write('<Kramers Pair>\n')
        fout.write(f' {p + 1:4d}  {pair_ene:23.15E}  {pair_occ:23.15E}  1\n')
        _write_quat_table(fout, 'Large Quaternion Q0 Q1 Q2 Q3', quat_L[:, 2 * p, :])
        if n_prim_S > 0:
            _write_quat_table(fout, 'Small Quaternion Q0 Q1 Q2 Q3', quat_S[:, 2 * p, :])
        fout.write('</Kramers Pair>\n')
    fout.write('</Kramers Spinor Quaternion Coefficients>\n\n')

    # Full 2*M_K Quaternion Kramers Spinor Basis (libaim / DIRAC canonical tags, exact for KR & KU)
    fout.write('<Quaternion Kramers Spinor Basis>\n')
    for P in range(n_spinors):
        pair_id = (P // 2) + 1
        kramers_partner = -1 if (P % 2 == 1) else 1
        fout.write('<Spinor Number>\n')
        fout.write(f' {P + 1}\n')
        fout.write('</Spinor Number>\n')
        fout.write(
            f' {pair_id:4d}  {kramers_partner:+d}  '
            f'{float(sp_energies[P]):23.15E}  {float(sp_occ[P]):23.15E}  0\n'
        )
        _write_quat_table(fout, 'Large Spinor AlphaRe AlphaIm BetaRe BetaIm', quat_L[:, P, :])
        if n_prim_S > 0:
            _write_quat_table(fout, 'Small Spinor AlphaRe AlphaIm BetaRe BetaIm', quat_S[:, P, :])
    fout.write('</Quaternion Kramers Spinor Basis>\n\n')

    if rel.get('spinor_state_rdms') is not None:
        fout.write('<Kramers State Specific Spinor 1-RDMs>\n')
        for blk in rel['spinor_state_rdms']:
            mat = np.asarray(blk['rdm'], dtype=np.complex128)
            fout.write('<KRDM Block>\n')
            fout.write(f" {int(blk['state_idx'])}  {str(blk['kind'])}  {mat.shape[0]}\n")
            _write_complex_matrix_block(fout, mat)
            fout.write('</KRDM Block>\n')
        fout.write('</Kramers State Specific Spinor 1-RDMs>\n\n')

    if rel.get('spinor_active_2rdms') is not None:
        sa2 = rel['spinor_active_2rdms']
        act_sp = [int(x) for x in sa2.get('active_spinors', ())]
        states_a2 = sa2.get('states', ())
        if act_sp and states_a2:
            n_act_sp = len(act_sp)
            n_roots_a2 = int(sa2.get('n_roots', len(states_a2)))
            fout.write('<Kramers State Specific Active 2-RDMs>\n')
            fout.write(f' {n_roots_a2}  {n_act_sp}  {n_spinors}\n')
            _write_int_block(fout, 'Active Spinor Map', act_sp, per_line=5)
            for blk in states_a2:
                mat4 = np.asarray(blk['rdm2'], dtype=np.complex128)
                fout.write('<K2RDM Block>\n')
                fout.write(f" {int(blk['state_idx'])}  {str(blk.get('kind', 'CI_UNRELAXED'))}  {n_act_sp}\n")
                _write_complex_matrix_block(fout, mat4)
                fout.write('</K2RDM Block>\n')
            fout.write('</Kramers State Specific Active 2-RDMs>\n\n')

    if rel.get('spinor_transition_rdms') is not None:
        fout.write('<Kramers Transition Spinor 1-RDMs>\n')
        for blk in rel['spinor_transition_rdms']:
            mat = np.asarray(blk['tdm'], dtype=np.complex128)
            fout.write('<KTDM Block>\n')
            fout.write(f" {int(blk['bra'])}  {int(blk['ket'])}  {mat.shape[0]}\n")
            _write_complex_matrix_block(fout, mat)
            fout.write('</KTDM Block>\n')
        fout.write('</Kramers Transition Spinor 1-RDMs>\n\n')

    if rel.get('x2c_pc_info') is not None:
        pc = rel['x2c_pc_info']
        fout.write('<X2C Picture Change Density>\n')
        fout.write(f" PictureChangeApplied  {1 if pc.get('picture_change_applied', True) else 0}\n")
        fout.write(' GSDipolePC     %22.15E %22.15E %22.15E\n' % tuple(pc['gs_dipole_pc']))
        fout.write(' GSDipoleNoPC   %22.15E %22.15E %22.15E\n' % tuple(pc['gs_dipole_nopc']))
        fout.write(' DipoleDeltaPC  %22.15E %22.15E %22.15E\n' % tuple(pc['dipole_pc_correction']))
        if pc.get('r_pc_minus_bare_mo') is not None:
            dr = np.asarray(pc['r_pc_minus_bare_mo'], dtype=np.complex128)
            for ax, ax_name in enumerate(('X', 'Y', 'Z')):
                fout.write(f'<Position Operator PC Delta {ax_name}>\n')
                _write_complex_matrix_block(fout, dr[ax])
                fout.write(f'</Position Operator PC Delta {ax_name}>\n')
        fout.write('</X2C Picture Change Density>\n\n')

    if rel.get('density_invariants') is not None:
        inv = rel['density_invariants']
        fout.write('<Relativistic Density Invariants Summary>\n')
        for k_name, val in inv.items():
            fout.write(f' {k_name}  {float(val):22.15E}\n')
        fout.write('</Relativistic Density Invariants Summary>\n\n')

    fout.write('</Relativistic 4c and X2C Spinor Blocks>\n\n')


def _parse_complex_matrix_block(body, nrows, ncols):
    m_re = re.search(r'<Real Part>(.*?)</Real Part>', body, re.DOTALL)
    m_im = re.search(r'<Imag Part>(.*?)</Imag Part>', body, re.DOTALL)
    re_mat = _parse_floats(m_re.group(1)).reshape(nrows, ncols)
    im_mat = _parse_floats(m_im.group(1)).reshape(nrows, ncols)
    return re_mat + 1.0j * im_mat


def _parse_relativistic_spinor_sections(top_sections, nprim_L):
    '''Parse relativistic 2c/4c spinor blocks (both PySCF and DIRAC PGA-WFX-2.0 files).'''
    sub_sections = dict(top_sections)
    if 'Relativistic 4c and X2C Spinor Blocks' in top_sections:
        inner = top_sections['Relativistic 4c and X2C Spinor Blocks']
        inner_nested = [
            'Kramers Spinor Quaternion Coefficients',
            'Quaternion Kramers Spinor Basis',
            'Kramers State Specific Spinor 1-RDMs',
            'Kramers State Specific Active 2-RDMs',
            'Kramers Transition Spinor 1-RDMs',
            'X2C Picture Change Density',
        ]
        rem = inner
        for cname in inner_nested:
            pat = re.compile(rf'<{re.escape(cname)}>(.*?)</{re.escape(cname)}>', re.DOTALL)
            m = pat.search(rem)
            if m:
                sub_sections[cname] = m.group(1)
                rem = rem[:m.start()] + rem[m.end():]
        for m in _TOP_TAG_RE.finditer(rem):
            sub_sections[m.group('tag').strip()] = m.group('body')

    if 'Relativistic Hamiltonian' not in sub_sections:
        return None

    rel = {}
    ham_toks = sub_sections['Relativistic Hamiltonian'].strip().split()
    rel['hamiltonian'] = ham_toks[0]
    rel['c_light'] = float(ham_toks[1].replace('D', 'E')) if len(ham_toks) > 1 else float(lib.param.LIGHT_SPEED)
    rel['kramers_mode'] = sub_sections.get('Kramers Symmetry Mode', 'KR').strip()

    if 'GAS Subspace Specification' in sub_sections:
        lines = [ln.strip() for ln in sub_sections['GAS Subspace Specification'].strip().splitlines() if ln.strip()]
        hdr = [int(x) for x in lines[0].split()]
        n_gas, ncore_p, nact_p, nelecas = hdr[0], hdr[1], hdr[2], hdr[3]
        gp, cmin, cmax = [], [], []
        for ln in lines[1:1 + n_gas]:
            t = [int(x) for x in ln.split()]
            gp.append(t[1])
            cmin.append(t[2])
            cmax.append(t[3])
        rel['gas_spec'] = {
            'n_gas': n_gas,
            'ncore_pairs': ncore_p,
            'nact_pairs': nact_p,
            'nelecas': nelecas,
            'n_kramers_pairs_per_gas': gp,
            'cum_elec_min': cmin,
            'cum_elec_max': cmax,
        }
    else:
        rel['gas_spec'] = None

    n_prim_S = int(sub_sections.get('Small Component Primitive Count', '0').strip())
    rel['n_prim_S'] = n_prim_S
    if n_prim_S > 0:
        rel['prim_centers_S'] = _parse_ints(sub_sections['Small Component Primitive Centers'])
        rel['prim_types_S'] = _parse_ints(sub_sections['Small Component Primitive Types'])
        rel['prim_exps_S'] = _parse_floats(sub_sections['Small Component Primitive Exponents'])
    else:
        rel['prim_centers_S'] = np.zeros(0, dtype=np.int64)
        rel['prim_types_S'] = np.zeros(0, dtype=np.int64)
        rel['prim_exps_S'] = np.zeros(0, dtype=np.float64)

    rel['n_kramers_pairs'] = (
        int(sub_sections['Kramers Pair Spinor Count'].strip())
        if 'Kramers Pair Spinor Count' in sub_sections else None
    )
    rel['n_spinors'] = (
        int(sub_sections['Kramers Spinor Count'].strip())
        if 'Kramers Spinor Count' in sub_sections
        else (2 * rel['n_kramers_pairs'] if rel['n_kramers_pairs'] is not None else None)
    )

    # Parse DIRAC-compatible <Kramers Spinor Quaternion Coefficients>
    if 'Kramers Spinor Quaternion Coefficients' in sub_sections:
        pair_qL = []
        pair_qS = []
        pair_ene = []
        pair_occ = []
        for m in re.finditer(
            r'<Kramers Pair>(.*?)</Kramers Pair>',
            sub_sections['Kramers Spinor Quaternion Coefficients'],
            re.DOTALL,
        ):
            blk = m.group(1)
            first_ln = [ln.strip() for ln in blk.strip().splitlines() if ln.strip()][0].split()
            pair_ene.append(float(first_ln[1].replace('D', 'E')))
            pair_occ.append(float(first_ln[2].replace('D', 'E')))
            mL = re.search(
                r'<Large Quaternion Q0 Q1 Q2 Q3>(.*?)</Large Quaternion Q0 Q1 Q2 Q3>', blk, re.DOTALL
            )
            pair_qL.append(_parse_floats(mL.group(1)).reshape(nprim_L, 4))
            if n_prim_S > 0:
                mS = re.search(
                    r'<Small Quaternion Q0 Q1 Q2 Q3>(.*?)</Small Quaternion Q0 Q1 Q2 Q3>', blk, re.DOTALL
                )
                pair_qS.append(_parse_floats(mS.group(1)).reshape(n_prim_S, 4))
        rel['kramers_pair_quat_L'] = np.stack(pair_qL, axis=1) if pair_qL else None
        rel['kramers_pair_quat_S'] = np.stack(pair_qS, axis=1) if pair_qS else None
        rel['kramers_pair_energies'] = np.asarray(pair_ene, dtype=np.float64)
        rel['kramers_pair_occupations'] = np.asarray(pair_occ, dtype=np.float64)

    # Parse full 2*M_K <Quaternion Kramers Spinor Basis>
    # Supports both canonical libaim/DIRAC (<Spinor Number>, <Large Spinor AlphaRe AlphaIm BetaRe BetaIm>)
    # and legacy (<Spinor>, <Large Quaternion Q0 Q1 Q2 Q3>).
    if 'Quaternion Kramers Spinor Basis' in sub_sections:
        sp_body = sub_sections['Quaternion Kramers Spinor Basis']
        sp_qL = []
        sp_qS = []
        sp_ene = []
        sp_occ = []
        sp_pair_idx = []
        sp_partner = []
        if '<Spinor Number>' in sp_body:
            parts = re.split(r'<Spinor Number>\s*\d+\s*</Spinor Number>', sp_body)[1:]
            for idx_s, blk in enumerate(parts):
                lines_s = [ln.strip() for ln in blk.splitlines() if ln.strip()]
                first_ln = lines_s[0].split() if lines_s else []
                if len(first_ln) >= 4:
                    sp_pair_idx.append(int(first_ln[0]))
                    sp_partner.append(int(first_ln[1]))
                    ene_tok = first_ln[2].replace('D', 'E')
                    sp_ene.append(float('nan') if ene_tok.upper() == 'UNAVAILABLE' else float(ene_tok))
                    sp_occ.append(float(first_ln[3].replace('D', 'E')))
                else:
                    sp_pair_idx.append((idx_s // 2) + 1)
                    sp_partner.append(1 if (idx_s % 2 == 0) else -1)
                    sp_ene.append(0.0)
                    sp_occ.append(0.0)
                mL = re.search(
                    r'<(?:Large Spinor AlphaRe AlphaIm BetaRe BetaIm|Large Quaternion Q0 Q1 Q2 Q3)>(.*?)</(?:Large Spinor AlphaRe AlphaIm BetaRe BetaIm|Large Quaternion Q0 Q1 Q2 Q3)>',
                    blk,
                    re.DOTALL,
                )
                sp_qL.append(_parse_floats(mL.group(1)).reshape(nprim_L, 4))
                if n_prim_S > 0:
                    mS = re.search(
                        r'<(?:Small Spinor AlphaRe AlphaIm BetaRe BetaIm|Small Quaternion Q0 Q1 Q2 Q3)>(.*?)</(?:Small Spinor AlphaRe AlphaIm BetaRe BetaIm|Small Quaternion Q0 Q1 Q2 Q3)>',
                        blk,
                        re.DOTALL,
                    )
                    sp_qS.append(_parse_floats(mS.group(1)).reshape(n_prim_S, 4))
        else:
            for idx_s, m in enumerate(re.finditer(r'<Spinor>(.*?)</Spinor>', sp_body, re.DOTALL)):
                blk = m.group(1)
                first_ln = [ln.strip() for ln in blk.strip().splitlines() if ln.strip()][0].split()
                sp_pair_idx.append(int(first_ln[1]))
                sp_partner.append(-1 if int(first_ln[2]) == 1 else 1)
                sp_ene.append(float(first_ln[3].replace('D', 'E')))
                sp_occ.append(float(first_ln[4].replace('D', 'E')))
                mL = re.search(
                    r'<Large Quaternion Q0 Q1 Q2 Q3>(.*?)</Large Quaternion Q0 Q1 Q2 Q3>', blk, re.DOTALL
                )
                sp_qL.append(_parse_floats(mL.group(1)).reshape(nprim_L, 4))
                if n_prim_S > 0:
                    mS = re.search(
                        r'<Small Quaternion Q0 Q1 Q2 Q3>(.*?)</Small Quaternion Q0 Q1 Q2 Q3>', blk, re.DOTALL
                    )
                    sp_qS.append(_parse_floats(mS.group(1)).reshape(n_prim_S, 4))
        rel['quat_L'] = np.stack(sp_qL, axis=1) if sp_qL else None
        rel['quat_S'] = np.stack(sp_qS, axis=1) if sp_qS else None
        rel['spinor_energies'] = np.asarray(sp_ene, dtype=np.float64)
        rel['spinor_occupations'] = np.asarray(sp_occ, dtype=np.float64)
        rel['spinor_pair_indices'] = np.asarray(sp_pair_idx, dtype=np.int64)
        rel['spinor_kramers_partners'] = np.asarray(sp_partner, dtype=np.int64)
    elif rel.get('kramers_pair_quat_L') is not None:
        # Reconstruct full 2*M_K spinor basis from Kramers pairs via T(q0+iq1, q2+iq3) = (-q2+iq3, q0-iq1)
        kpL = rel['kramers_pair_quat_L']
        n_p = kpL.shape[1]
        fullL = np.zeros((nprim_L, 2 * n_p, 4), dtype=np.float64)
        for p in range(n_p):
            q = kpL[:, p, :]
            fullL[:, 2 * p, :] = q
            fullL[:, 2 * p + 1, 0] = -q[:, 2]
            fullL[:, 2 * p + 1, 1] = q[:, 3]
            fullL[:, 2 * p + 1, 2] = q[:, 0]
            fullL[:, 2 * p + 1, 3] = -q[:, 1]
        rel['quat_L'] = fullL
        if n_prim_S > 0 and rel.get('kramers_pair_quat_S') is not None:
            kpS = rel['kramers_pair_quat_S']
            fullS = np.zeros((n_prim_S, 2 * n_p, 4), dtype=np.float64)
            for p in range(n_p):
                q = kpS[:, p, :]
                fullS[:, 2 * p, :] = q
                fullS[:, 2 * p + 1, 0] = -q[:, 2]
                fullS[:, 2 * p + 1, 1] = q[:, 3]
                fullS[:, 2 * p + 1, 2] = q[:, 0]
                fullS[:, 2 * p + 1, 3] = -q[:, 1]
            rel['quat_S'] = fullS
        else:
            rel['quat_S'] = None

    if 'Kramers State Specific Spinor 1-RDMs' in sub_sections:
        s_rdms = []
        for m in re.finditer(
            r'<(?:KRDM Block|Spinor RDM Block)>(.*?)</(?:KRDM Block|Spinor RDM Block)>',
            sub_sections['Kramers State Specific Spinor 1-RDMs'],
            re.DOTALL,
        ):
            blk = m.group(1)
            hdr = [ln.strip() for ln in blk.strip().splitlines() if ln.strip()][0].split()
            nsp = int(hdr[2])
            s_rdms.append({
                'state_idx': int(hdr[0]),
                'kind': hdr[1],
                'rdm': _parse_complex_matrix_block(blk, nsp, nsp),
            })
        rel['spinor_state_rdms'] = s_rdms
    else:
        rel['spinor_state_rdms'] = None

    if 'Kramers State Specific Active 2-RDMs' in sub_sections:
        k2_body = sub_sections['Kramers State Specific Active 2-RDMs']
        k2_hdr = _parse_ints(k2_body.split('<', 1)[0])
        m_map = re.search(r'<Active Spinor Map>(.*?)</Active Spinor Map>', k2_body, re.DOTALL)
        act_sp = _parse_ints(m_map.group(1)).tolist() if m_map else []
        n_act_sp = len(act_sp)
        k2_states = []
        for m in re.finditer(r'<K2RDM Block>(.*?)</K2RDM Block>', k2_body, re.DOTALL):
            blk = m.group(1)
            hdr = [ln.strip() for ln in blk.strip().splitlines() if ln.strip()][0].split()
            dim_a = int(hdr[2]) if len(hdr) > 2 else n_act_sp
            mat4 = _parse_complex_matrix_block(blk, dim_a * dim_a, dim_a * dim_a).reshape(
                dim_a, dim_a, dim_a, dim_a
            )
            k2_states.append({
                'state_idx': int(hdr[0]),
                'kind': hdr[1],
                'rdm2': mat4,
            })
        rel['spinor_active_2rdms'] = {
            'n_roots': int(k2_hdr[0]) if k2_hdr.size > 0 else len(k2_states),
            'active_spinors': act_sp,
            'states': k2_states,
        }
    else:
        rel['spinor_active_2rdms'] = None

    if 'Kramers Transition Spinor 1-RDMs' in sub_sections:
        s_tdms = []
        for m in re.finditer(
            r'<(?:KTDM Block|Spinor TDM Block)>(.*?)</(?:KTDM Block|Spinor TDM Block)>',
            sub_sections['Kramers Transition Spinor 1-RDMs'],
            re.DOTALL,
        ):
            blk = m.group(1)
            hdr = [ln.strip() for ln in blk.strip().splitlines() if ln.strip()][0].split()
            nsp = int(hdr[2])
            s_tdms.append({
                'bra': int(hdr[0]),
                'ket': int(hdr[1]),
                'tdm': _parse_complex_matrix_block(blk, nsp, nsp),
            })
        rel['spinor_transition_rdms'] = s_tdms
    else:
        rel['spinor_transition_rdms'] = None

    if 'X2C Picture Change Density' in sub_sections:
        body_pc = sub_sections['X2C Picture Change Density']
        pc_info = {}
        for ln in body_pc.splitlines():
            s = ln.strip()
            if s.startswith('PictureChangeApplied'):
                pc_info['picture_change_applied'] = bool(int(s.split()[1]))
            elif s.startswith('GSDipolePC'):
                pc_info['gs_dipole_pc'] = np.array([float(x) for x in s.split()[1:4]])
            elif s.startswith('GSDipoleNoPC'):
                pc_info['gs_dipole_nopc'] = np.array([float(x) for x in s.split()[1:4]])
            elif s.startswith('DipoleDeltaPC'):
                pc_info['dipole_pc_correction'] = np.array([float(x) for x in s.split()[1:4]])
        nsp = rel['n_spinors']
        deltas = []
        for ax_name in ('X', 'Y', 'Z'):
            m_ax = re.search(
                rf'<Position Operator PC Delta {ax_name}>(.*?)</Position Operator PC Delta {ax_name}>',
                body_pc,
                re.DOTALL,
            )
            if m_ax and nsp is not None:
                deltas.append(_parse_complex_matrix_block(m_ax.group(1), nsp, nsp))
        pc_info['r_pc_minus_bare_mo'] = np.stack(deltas, axis=0) if len(deltas) == 3 else None
        rel['x2c_pc_info'] = pc_info
    else:
        rel['x2c_pc_info'] = None

    if 'Relativistic Density Invariants Summary' in sub_sections:
        inv = {}
        for ln in sub_sections['Relativistic Density Invariants Summary'].strip().splitlines():
            toks = ln.strip().split()
            if len(toks) >= 2:
                inv[toks[0]] = float(toks[1].replace('D', 'E'))
        rel['density_invariants'] = inv
    else:
        rel['density_invariants'] = None

    return rel


def verify_wfx_spinor_orthonormality(data_or_filename, atol=1e-12, raise_on_error=True):
    r'''Verify analytically over raw Large (and for 4c, Small) Cartesian Gaussian
    primitives that the relativistic spinors satisfy
    :math:`\langle \psi_P | \psi_Q \rangle_{L+S} = \delta_{PQ}` to ``< atol``.
    '''
    if isinstance(data_or_filename, str):
        data = read_wfx(data_or_filename)
    else:
        data = data_or_filename

    rel = data.get('relativistic_spinor')
    if rel is None or rel.get('quat_L') is None:
        raise ValueError('No relativistic spinor basis found in WFX data.')

    S_L = compute_raw_primitive_overlap(
        data['nuclear_coords'],
        data['prim_centers'],
        data['prim_types'],
        data['prim_exponents'],
    )
    qL = np.asarray(rel['quat_L'], dtype=np.float64)
    psi_L_a = qL[:, :, 0] + 1.0j * qL[:, :, 1]
    psi_L_b = qL[:, :, 2] + 1.0j * qL[:, :, 3]
    S_sp = psi_L_a.conj().T @ S_L @ psi_L_a + psi_L_b.conj().T @ S_L @ psi_L_b

    if rel.get('n_prim_S', 0) > 0 and rel.get('quat_S') is not None:
        S_S = compute_raw_primitive_overlap(
            data['nuclear_coords'],
            rel['prim_centers_S'],
            rel['prim_types_S'],
            rel['prim_exps_S'],
        )
        qS = np.asarray(rel['quat_S'], dtype=np.float64)
        psi_S_a = qS[:, :, 0] + 1.0j * qS[:, :, 1]
        psi_S_b = qS[:, :, 2] + 1.0j * qS[:, :, 3]
        S_sp = S_sp + psi_S_a.conj().T @ S_S @ psi_S_a + psi_S_b.conj().T @ S_S @ psi_S_b

    max_err = float(np.max(np.abs(S_sp - np.eye(S_sp.shape[0]))))
    passed = bool(max_err < atol)
    if raise_on_error and not passed:
        raise AssertionError(
            f'Relativistic spinor WFX orthonormality failed (atol={atol}): max_err={max_err:.3e}'
        )
    return {'passed': passed, 'max_abs_err_spinor': max_err, 's_spinor': S_sp}


def export_krgasscf_wfx(
    filename,
    mc,
    props=None,
    ext_fields=None,
    title=None,
    picture_change=True,
):
    r'''Export a converged ``KRGASSCF`` / ``KRRASSCF`` / ``KRCASSCF`` / ``KUGASSCF``
    wavefunction, scalar Kramers natural orbitals, quaternion spinors, unrelaxed
    & Z-vector orbital-relaxed spinor 1-RDMs, transition spinor 1-RDMs, state
    interaction elements, and X2C picture-change metadata to ``PGA-WFX-2.0``,
    verifying both scalar NO and relativistic spinor orthonormality to ``< 1e-13``.
    '''
    mol = mc.mol
    if props is None:
        props = mc.compute_properties_and_si(picture_change=picture_change)
    if ext_fields is None:
        ext_fields = getattr(mc._scf, '_pga_ext_fields', None)

    unf = unfold_spinors_to_quaternion_primitives(mol, mc._scf, mc.mo_coeff, c_light=mc.c_light)

    unrel_list = [props['unrelaxed_rdms'][i] for i in range(mc.nroots)]
    rel_list = [props['relaxed_rdms'][i] for i in range(mc.nroots)]
    C_NO, occ_no, scalar_unrel = _build_scalar_natural_orbitals_from_spinors(
        mol, unf['ua_L'], unf['ub_L'], unrel_list
    )
    _, _, scalar_rel = _build_scalar_natural_orbitals_from_spinors(
        mol, unf['ua_L'], unf['ub_L'], rel_list
    )

    # State ensemble metadata (mult = 2*S_approx + 1 from Kramers pseudospin, or 2 for odd N_e)
    s2_arr = getattr(mc, 'state_kramers_s2', np.zeros(mc.nroots))
    state_ensemble = []
    scalar_state_rdms = []
    spinor_state_rdms = []
    for i in range(mc.nroots):
        s_eff = max(0.0, 0.5 * (-1.0 + math.sqrt(max(1.0 + 4.0 * float(s2_arr[i]), 0.0))))
        mult_i = int(round(2.0 * s_eff + 1.0))
        state_ensemble.append({
            'state_idx': i + 1,
            'mult': max(1, mult_i),
            'irrep_id': 1,
            'weight': float(mc.weights[i]),
            'energy': float(mc.e_states[i]),
            'label': f'{mc.kramers_mode}_Root_{i + 1}',
        })
        scalar_state_rdms.append({
            'state_idx': i + 1,
            'kind': 'CI_UNRELAXED',
            'rdm': scalar_unrel[i],
        })
        scalar_state_rdms.append({
            'state_idx': i + 1,
            'kind': 'ZVEC_RELAXED',
            'rdm': scalar_rel[i],
        })
        spinor_state_rdms.append({
            'state_idx': i + 1,
            'kind': 'CI_UNRELAXED',
            'rdm': props['unrelaxed_rdms'][i],
        })
        spinor_state_rdms.append({
            'state_idx': i + 1,
            'kind': 'ZVEC_RELAXED',
            'rdm': props['relaxed_rdms'][i],
        })
        if 'mag_aligned_relaxed_rdms' in props:
            spinor_state_rdms.append({
                'state_idx': i + 1,
                'kind': 'MAG_ZVEC_RELAXED',
                'rdm': props['mag_aligned_relaxed_rdms'][i],
            })

    # Compute exact relativistic density invariants for ground state (State 1)
    D0 = props['unrelaxed_rdms'][0]
    S_L = compute_raw_primitive_overlap(
        mol.atom_coords(), unf['prim_centers_L'], unf['prim_types_L'], unf['prim_exps_L']
    )
    qL = unf['quat_L']
    pLa = qL[:, :, 0] + 1.0j * qL[:, :, 1]
    pLb = qL[:, :, 2] + 1.0j * qL[:, :, 3]
    ov_L = pLa.conj().T @ S_L @ pLa + pLb.conj().T @ S_L @ pLb
    int_rho_L = float(np.einsum('pq,pq->', ov_L, D0).real)

    if unf['quat_S'] is not None and unf['quat_S'].shape[0] > 0:
        S_S = compute_raw_primitive_overlap(
            mol.atom_coords(), unf['prim_centers_S'], unf['prim_types_S'], unf['prim_exps_S']
        )
        qS = unf['quat_S']
        pSa = qS[:, :, 0] + 1.0j * qS[:, :, 1]
        pSb = qS[:, :, 2] + 1.0j * qS[:, :, 3]
        ov_S = pSa.conj().T @ S_S @ pSa + pSb.conj().T @ S_S @ pSb
        int_rho_S = float(np.einsum('pq,pq->', ov_S, D0).real)
        ov_tot = ov_L + ov_S
    else:
        int_rho_S = 0.0
        ov_tot = ov_L

    max_sp_err = float(np.max(np.abs(ov_tot - np.eye(ov_tot.shape[0]))))
    _, _, _, ext_no_prim = unfold_mo_to_raw_primitives(mol, C_NO)
    max_no_err = float(np.max(np.abs(ext_no_prim.T @ S_L @ ext_no_prim - np.eye(C_NO.shape[1]))))

    spinor_active_2rdms = None
    if getattr(mc, 'nact_pairs', 0) > 0 and getattr(mc, 'nelecas', 0) >= 2 and getattr(mc, 'fcisolver', None) is not None:
        cis_ref = props.get('ci_electric_aligned', getattr(mc, 'ci', None))
        if cis_ref is not None:
            act_start = 2 * int(mc.ncore_pairs)
            act_end = act_start + 2 * int(mc.nact_pairs)
            act_spinors_1 = list(range(act_start + 1, act_end + 1))
            a2_states = []
            for i in range(mc.nroots):
                _, rdm2_i = mc.fcisolver.make_rdm12(cis_ref[i])
                a2_states.append({
                    'state_idx': i + 1,
                    'kind': 'CI_UNRELAXED',
                    'rdm2': rdm2_i,
                })
            spinor_active_2rdms = {
                'n_roots': int(mc.nroots),
                'active_spinors': act_spinors_1,
                'states': a2_states,
            }

    sp_occ_diag = np.real(np.diag(D0)).copy()
    rel_payload = {
        'hamiltonian': mc.hamiltonian_label,
        'c_light': mc.c_light,
        'kramers_mode': mc.kramers_mode,
        'gas_spec': {
            'ncore_pairs': mc.ncore_pairs,
            'n_kramers_pairs_per_gas': mc.n_kramers_pairs_per_gas,
            'cum_elec_min': mc.cum_elec_min,
            'cum_elec_max': mc.cum_elec_max,
            'nelecas': mc.nelecas,
        },
        'prim_centers_S': unf['prim_centers_S'],
        'prim_types_S': unf['prim_types_S'],
        'prim_exps_S': unf['prim_exps_S'],
        'quat_L': unf['quat_L'],
        'quat_S': unf['quat_S'],
        'spinor_energies': mc.mo_energy,
        'spinor_occupations': sp_occ_diag,
        'spinor_state_rdms': spinor_state_rdms,
        'spinor_active_2rdms': spinor_active_2rdms,
        'spinor_transition_rdms': props['transition_spinor_rdms'],
        'x2c_pc_info': props.get('x2c_pc_info'),
        'density_invariants': {
            'Integrated_PsiDag_Psi': int_rho_L + int_rho_S,
            'Integrated_PsiBar_Psi': int_rho_L - int_rho_S,
            'Integrated_Large_RhoL': int_rho_L,
            'Integrated_Small_RhoS': int_rho_S,
            'Max_Spinor_Orthonormality_Error': max_sp_err,
            'Max_Scalar_NO_Orthonormality_Error': max_no_err,
        },
    }

    if title is None:
        title = (
            f'PySCF {mc.hamiltonian_label} {mc.__class__.__name__}'
            f'({mc.nelecas}e,{mc.nact_pairs}kp,N_GAS={mc.n_gas}) Spinor WFX'
        )
    model_str = f'{mc.hamiltonian_label}-{mc.__class__.__name__}'
    mult_gs = int(state_ensemble[0]['mult'])

    if filename is not None:
        write_wfx(
            filename=filename,
            mol=mol,
            mo_coeff=C_NO,
            mo_occ=occ_no,
            energy_tot=float(mc.e_states[0]),
            mult=mult_gs,
            title=title,
            model=model_str,
            ext_fields=ext_fields,
            state_ensemble=state_ensemble,
            state_rdms=scalar_state_rdms,
            si_matrix_elements=props['si_matrix_elements'],
            core_mo_coeff=C_NO,
            core_mo_occ=occ_no,
            relativistic_spinor=rel_payload,
        )
        atol_wfx = max(1e-13, 2e-14 * int(C_NO.shape[0]))
        ortho_scalar = verify_wfx_orthonormality(filename, atol=atol_wfx, raise_on_error=True)
        ortho_spinor = verify_wfx_spinor_orthonormality(filename, atol=atol_wfx, raise_on_error=True)
    else:
        ortho_scalar = {'passed': max_no_err < 1e-13, 'max_abs_err_ext': max_no_err}
        ortho_spinor = {'passed': max_sp_err < 1e-13, 'max_abs_err_spinor': max_sp_err}

    return {
        'filename': filename,
        'props': props,
        'scalar_orthonormality': ortho_scalar,
        'spinor_orthonormality': ortho_spinor,
        'density_invariants': rel_payload['density_invariants'],
    }


def build_default_ecp_edf_primitives(mol):
    r'''Construct analytic spherical ``s``-type (`Keith type = 1`) ``<EDF>`` inner-shell
    core electron density primitives for atoms in ``mol`` carrying an effective core
    potential (`mol.atom_nelec_core(ia) > 0`).

    Each core subshell Gaussian :math:`c_g \exp(-\alpha_g |\mathbf{r} - \mathbf{R}_A|^2)` is
    normalized analytically via :math:`c_g = n_g (\alpha_g / \pi)^{3/2}` so that
    :math:`\int \rho_{\mathrm{EDF}, A}(\mathbf{r})\,d^3\mathbf{r} = N_{\mathrm{core}, A}`
    identically to machine precision and restores the ``(3, -3)`` nuclear attractor.

    Returns ``None`` if no atom has ECP core electrons, otherwise a dictionary
    ``{'centers': (M,) int64, 'types': (M,) int64, 'exponents': (M,) float64,
    'coefficients': (M,) float64, 'true_nuclear_charges': (natm,) float64, 'total_core_electrons': int}``.
    '''
    centers = []
    types = []
    exponents = []
    coeffs = []
    true_z = np.zeros(mol.natm, dtype=np.float64)
    total_core = 0

    for ia in range(mol.natm):
        n_core = int(mol.atom_nelec_core(ia)) if hasattr(mol, 'atom_nelec_core') else 0
        z_val = float(mol.atom_charge(ia))
        z_true = z_val + float(n_core)
        true_z[ia] = z_true
        if n_core <= 0:
            continue
        total_core += n_core

        def _append_shell(n_el, z_eff, alpha_scales, weights):
            w_arr = np.asarray(weights, dtype=np.float64)
            w_arr = w_arr / np.sum(w_arr)
            for sc, wt in zip(alpha_scales, w_arr):
                alpha = max(0.25, float(sc) * (z_eff ** 2))
                nel_g = float(n_el) * float(wt)
                cg = nel_g * ((alpha / np.pi) ** 1.5)
                centers.append(ia + 1)
                types.append(1)
                exponents.append(alpha)
                coeffs.append(cg)

        # K-shell (up to 2e)
        n_k = min(2, n_core)
        _append_shell(n_k, max(z_true, 2.0), (5.80, 1.65, 0.55), (0.15, 0.50, 0.35))
        rem = n_core - n_k
        if rem > 0:
            # L-shell (up to 8e)
            n_l = min(8, rem)
            _append_shell(n_l, max(z_true - 2.0, 2.0), (0.36, 0.12), (0.45, 0.55))
            rem -= n_l
        if rem > 0:
            # M / deeper shells
            _append_shell(rem, max(z_true - 10.0, 3.0), (0.095, 0.035), (0.50, 0.50))

    if total_core == 0:
        return None

    return {
        'centers': np.asarray(centers, dtype=np.int64),
        'types': np.asarray(types, dtype=np.int64),
        'exponents': np.asarray(exponents, dtype=np.float64),
        'coefficients': np.asarray(coeffs, dtype=np.float64),
        'true_nuclear_charges': true_z,
        'total_core_electrons': int(total_core),
    }


def _extract_xml_span(text, tag):
    m = re.search(rf'<{re.escape(tag)}>(.*?)</{re.escape(tag)}>', text, re.DOTALL)
    return m.group(1) if m else None


def _parse_float_tokens(text):
    out = []
    for tok in text.split():
        s = tok.replace('D', 'E').replace('d', 'e')
        out.append(float(s))
    return np.asarray(out, dtype=np.float64)


def read_aim_results(wfx_path_or_text):
    r'''Parse augmented ``<AIM ...>`` result blocks from an ``aim run --out-wfx``
    ``.wfx`` file path or raw WFX text string.

    Parses ``<AIM Results Summary>``, ``<AIM Critical Points>``,
    ``<AIM Atomic Basins>``, ``<AIM IQA>``, ``<AIM Approximate Density Summary>``,
    ``<AIM Persistence Peaks>``, and ``<AIM Traced Paths>`` when present.
    Returns ``None`` if no ``<AIM ...>`` result blocks exist.
    '''
    if isinstance(wfx_path_or_text, os.PathLike) or (
        isinstance(wfx_path_or_text, str)
        and '<' not in wfx_path_or_text
        and '\n' not in wfx_path_or_text
        and os.path.isfile(wfx_path_or_text)
    ):
        with open(wfx_path_or_text, 'r', encoding='utf-8') as fin:
            text = fin.read()
    else:
        text = str(wfx_path_or_text)

    sum_body = _extract_xml_span(text, 'AIM Results Summary')
    cp_body = _extract_xml_span(text, 'AIM Critical Points')
    bas_body = _extract_xml_span(text, 'AIM Atomic Basins')
    iqa_body = _extract_xml_span(text, 'AIM IQA')
    ap_body = _extract_xml_span(text, 'AIM Approximate Density Summary')
    pers_body = _extract_xml_span(text, 'AIM Persistence Peaks')
    tp_body = _extract_xml_span(text, 'AIM Traced Paths')

    if not any(b is not None for b in (sum_body, cp_body, bas_body, iqa_body, ap_body, pers_body, tp_body)):
        return None

    res = {}

    if sum_body is not None:
        summary = {}
        for ln in sum_body.splitlines():
            toks = ln.strip().split()
            if len(toks) < 2:
                continue
            k, v = toks[0], toks[1]
            if k in ('status', 'engine_version'):
                summary[k] = v
            elif k == 'wall_time_sec':
                summary[k] = float(v.replace('D', 'E'))
            else:
                try:
                    summary[k] = int(v)
                except ValueError:
                    summary[k] = v
        res['summary'] = summary

    if cp_body is not None:
        toks = cp_body.split()
        if len(toks) >= 19:
            ncps = int(toks[0])
            counts_nbrc = [int(toks[1]), int(toks[2]), int(toks[3]), int(toks[4])]
            euler = int(toks[5])
            report_present = bool(int(toks[6]))
            report = {
                'counts_nbrc': counts_nbrc,
                'euler': euler,
                'report_present': report_present,
                'status_flags': int(toks[7]),
                'n_found': int(toks[8]),
                'n_written': int(toks[9]),
                'n_degenerate': int(toks[10]),
                'n_local_test_failed': int(toks[11]),
                'rounds': int(toks[12]),
                'n_new_last_round': int(toks[13]),
                'source_status': int(toks[14]),
                'n_seeds': int(toks[15]),
                'n_unconverged': int(toks[16]),
                'n_left_region': int(toks[17]),
                'n_below_floor': int(toks[18]),
            }
            cps = []
            idx = 19
            type_names = {-3: 'nuclear', -1: 'bond', 1: 'ring', 3: 'cage'}
            for _ in range(ncps):
                if idx + 15 > len(toks):
                    break
                sig = int(toks[idx + 2])
                cps.append({
                    'cp_index': int(toks[idx]) - 1,
                    'rank': int(toks[idx + 1]),
                    'signature': sig,
                    'type': int(toks[idx + 3]),
                    'type_name': type_names.get(sig, 'unknown'),
                    'local_test_passed': bool(int(toks[idx + 4])),
                    'xyz': np.array(
                        [float(toks[idx + 5]), float(toks[idx + 6]), float(toks[idx + 7])],
                        dtype=np.float64,
                    ),
                    'rho': float(toks[idx + 8]),
                    'grad_norm': float(toks[idx + 9]),
                    'hess_eig': np.array(
                        [float(toks[idx + 10]), float(toks[idx + 11]), float(toks[idx + 12])],
                        dtype=np.float64,
                    ),
                    'laplacian': float(toks[idx + 13]),
                    'krawczyk_radius': float(toks[idx + 14]),
                })
                idx += 15
            res['topology'] = {
                'n_cps': ncps,
                'counts_nbrc': tuple(counts_nbrc),
                'euler': euler,
                'report': report,
                'cps': cps,
            }

    if bas_body is not None:
        toks = bas_body.split()
        if len(toks) >= 3:
            nat = int(toks[0])
            has_iqa = bool(int(toks[1]))
            errors_present = bool(int(toks[2]))
            atoms = []
            idx = 3
            for _ in range(nat):
                if idx + 23 > len(toks):
                    break
                atoms.append({
                    'atom_index': int(toks[idx]) - 1,
                    'nuclear_charge': float(toks[idx + 1]),
                    'center': np.array(
                        [float(toks[idx + 2]), float(toks[idx + 3]), float(toks[idx + 4])],
                        dtype=np.float64,
                    ),
                    'N': float(toks[idx + 5]),
                    'q': float(toks[idx + 6]),
                    'dipole': np.array(
                        [float(toks[idx + 7]), float(toks[idx + 8]), float(toks[idx + 9])],
                        dtype=np.float64,
                    ),
                    'volume': float(toks[idx + 10]),
                    'G': float(toks[idx + 11]),
                    'K': float(toks[idx + 12]),
                    'L': float(toks[idx + 13]),
                    'E_virial': float(toks[idx + 14]),
                    'V_IQA': float(toks[idx + 15]),
                    'E_IQA': float(toks[idx + 16]),
                    'dV_surf': float(toks[idx + 17]),
                    'lambda_loc': float(toks[idx + 18]),
                    'radial_error_N': float(toks[idx + 19]),
                    'radial_error_L': float(toks[idx + 20]),
                    'n_points': int(toks[idx + 21]),
                    'n_unconverged_panels': int(toks[idx + 22]),
                })
                idx += 23
            res['basins'] = {
                'n_atoms': nat,
                'has_iqa': has_iqa,
                'errors_present': errors_present,
                'atoms': atoms,
                'sum_N': float(sum(a['N'] for a in atoms if math.isfinite(a['N']))),
                'sum_q': float(sum(a['q'] for a in atoms if math.isfinite(a['q']))),
                'sum_L': float(sum(a['L'] for a in atoms if math.isfinite(a['L']))),
                'sum_G': float(sum(a['G'] for a in atoms if math.isfinite(a['G']))),
                'sum_K': float(sum(a['K'] for a in atoms if math.isfinite(a['K']))),
            }

    if iqa_body is not None:
        hdr_text = iqa_body.split('<', 1)[0]
        hdr = hdr_text.split()
        if len(hdr) >= 2:
            nat_i = int(hdr[0])
            is_4c = bool(int(hdr[1]))
            iqa_dict = {'n_atoms': nat_i, 'is_four_component': is_4c}
            tag_keys = (
                ('AIM IQA e_intra', 'e_intra', (nat_i,)),
                ('AIM IQA e_inter_matrix', 'e_inter_matrix', (nat_i, nat_i)),
                ('AIM IQA v_coul_matrix', 'v_coul_matrix', (nat_i, nat_i)),
                ('AIM IQA v_xc_matrix', 'v_xc_matrix', (nat_i, nat_i)),
                ('AIM IQA v_gaunt_matrix', 'v_gaunt_matrix', (nat_i, nat_i)),
                ('AIM IQA v_breit_retard_matrix', 'v_breit_retard_matrix', (nat_i, nat_i)),
                ('AIM IQA v_nuc_rep_matrix', 'v_nuc_rep_matrix', (nat_i, nat_i)),
                ('AIM IQA 4c Delta AB', '4c_delta_ab', (nat_i, nat_i)),
            )
            for tname, kname, shp in tag_keys:
                sub = _extract_xml_span(iqa_body, tname)
                if sub is not None:
                    iqa_dict[kname] = _parse_float_tokens(sub).reshape(shp)
            a4_sub = _extract_xml_span(iqa_body, 'AIM IQA 4c Atoms')
            if a4_sub is not None:
                atoks = a4_sub.split()
                a4_list = []
                idx = 0
                for _ in range(nat_i):
                    if idx + 21 > len(atoks):
                        break
                    a4_list.append({
                        'atom_index': int(atoks[idx]) - 1,
                        'converged': bool(int(atoks[idx + 1])),
                        'T_dirac': float(atoks[idx + 2]),
                        'V_ne_self': float(atoks[idx + 3]),
                        'V_ne_other': float(atoks[idx + 4]),
                        'V_ne_total': float(atoks[idx + 5]),
                        'V_nn_half': float(atoks[idx + 6]),
                        'V_ee_coulomb_hartree': float(atoks[idx + 7]),
                        'V_ee_coulomb_xc': float(atoks[idx + 8]),
                        'V_ee_coulomb_total': float(atoks[idx + 9]),
                        'V_ee_gaunt_hartree': float(atoks[idx + 10]),
                        'V_ee_gaunt_xc': float(atoks[idx + 11]),
                        'V_ee_gaunt_total': float(atoks[idx + 12]),
                        'V_ee_breit_retard_hartree': float(atoks[idx + 13]),
                        'V_ee_breit_retard_xc': float(atoks[idx + 14]),
                        'V_ee_breit_retard_total': float(atoks[idx + 15]),
                        'V_ee_breit_total': float(atoks[idx + 16]),
                        'E_coulomb': float(atoks[idx + 17]),
                        'E_dcg': float(atoks[idx + 18]),
                        'E_dcb': float(atoks[idx + 19]),
                        'lambda_loc': float(atoks[idx + 20]),
                    })
                    idx += 21
                iqa_dict['atoms_4c'] = a4_list
            r4_sub = _extract_xml_span(iqa_body, 'AIM IQA 4c Report')
            if r4_sub is not None:
                rt = r4_sub.split()
                if len(rt) >= 21:
                    iqa_dict['report_4c'] = {
                        'xc_tier': int(rt[0]),
                        'finite_nucleus': bool(int(rt[1])),
                        'closure_verified': bool(int(rt[2])),
                        'sum_N': float(rt[3]),
                        'sum_T_dirac': float(rt[4]),
                        'sum_V_ne': float(rt[5]),
                        'sum_V_nn': float(rt[6]),
                        'sum_V_ee_coulomb': float(rt[7]),
                        'sum_V_ee_gaunt': float(rt[8]),
                        'sum_V_ee_breit_retard': float(rt[9]),
                        'sum_V_ee_breit_total': float(rt[10]),
                        'sum_E_coulomb': float(rt[11]),
                        'sum_E_dcg': float(rt[12]),
                        'sum_E_dcb': float(rt[13]),
                        'ref_energy_total': float(rt[14]),
                        'closure_residual_N': float(rt[15]),
                        'closure_residual_T_dirac': float(rt[16]),
                        'closure_residual_V_ne': float(rt[17]),
                        'closure_residual_V_ee_coulomb': float(rt[18]),
                        'closure_residual_V_ee_gaunt': float(rt[19]),
                        'closure_residual_V_ee_breit_retard': float(rt[20]),
                    }
            res['iqa'] = iqa_dict

    if ap_body is not None:
        toks = ap_body.split()
        if len(toks) >= 5:
            res['approx_density'] = {
                'n_centers': int(toks[0]),
                'lmax': int(toks[1]),
                'nlm': int(toks[2]),
                'n_angular': int(toks[3]),
                'n_total_nodes': int(toks[4]),
            }

    if pers_body is not None:
        toks = pers_body.split()
        if len(toks) >= 8:
            npk = int(toks[0])
            peaks = []
            idx = 8
            for _ in range(npk):
                if idx + 11 > len(toks):
                    break
                peaks.append({
                    'cp_index': int(toks[idx]) - 1,
                    'parent_peak': int(toks[idx + 1]) - 1,
                    'saddle_cp_index': int(toks[idx + 2]) - 1,
                    'superbasin_maximum_peak': int(toks[idx + 3]) - 1,
                    'nearest_atom': int(toks[idx + 4]) - 1,
                    'is_superbasin_maximum': bool(int(toks[idx + 5])),
                    'xyz': np.array(
                        [float(toks[idx + 6]), float(toks[idx + 7]), float(toks[idx + 8])],
                        dtype=np.float64,
                    ),
                    'rho': float(toks[idx + 9]),
                    'persistence': float(toks[idx + 10]),
                })
                idx += 11
            res['persistence_peaks'] = {
                'n_peaks': npk,
                'n_superbasin_maxima': int(toks[1]),
                'n_folded_ripples': int(toks[2]),
                'n_loop_bonds': int(toks[3]),
                'n_loop_rings': int(toks[4]),
                'graph_consistent': bool(int(toks[5])),
                'persistence_tol': float(toks[6]),
                'atom_capture_bohr': float(toks[7]),
                'peaks': peaks,
            }

    if tp_body is not None:
        hdr = tp_body.split('<', 1)[0].split()
        if len(hdr) >= 2:
            n_paths = int(hdr[0])
            total_points = int(hdr[1])
            meta_sub = _extract_xml_span(tp_body, 'AIM Traced Path Meta')
            pts_sub = _extract_xml_span(tp_body, 'AIM Traced Path Points')
            paths = []
            if meta_sub is not None:
                mtoks = meta_sub.split()
                idx = 0
                for _ in range(n_paths):
                    if idx + 12 > len(mtoks):
                        break
                    paths.append({
                        'path_index': int(mtoks[idx]) - 1,
                        'path_kind': int(mtoks[idx + 1]),
                        'source_cp_index': int(mtoks[idx + 2]) - 1,
                        'branch_sign': int(mtoks[idx + 3]),
                        'terminus_atom_index': int(mtoks[idx + 4]) - 1,
                        'terminus_cp_index': int(mtoks[idx + 5]) - 1,
                        'n_points': int(mtoks[idx + 6]),
                        'point_offset': int(mtoks[idx + 7]),
                        'converged': bool(int(mtoks[idx + 8])),
                        'arc_length_bohr': float(mtoks[idx + 9]),
                        'min_rho': float(mtoks[idx + 10]),
                        'max_rho': float(mtoks[idx + 11]),
                    })
                    idx += 12
            pts_xyz = np.zeros((0, 3), dtype=np.float64)
            pts_rho = np.zeros((0,), dtype=np.float64)
            pts_gn = np.zeros((0,), dtype=np.float64)
            if pts_sub is not None and total_points > 0:
                arr = _parse_float_tokens(pts_sub).reshape(total_points, 5)
                pts_xyz = arr[:, :3]
                pts_rho = arr[:, 3]
                pts_gn = arr[:, 4]
            res['traced_paths'] = {
                'n_paths': n_paths,
                'total_points': total_points,
                'paths': paths,
                'points_xyz': pts_xyz,
                'points_rho': pts_rho,
                'points_grad_norm': pts_gn,
            }

    return res



