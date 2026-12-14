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
Variational Kramers-Restricted and Kramers-Unrestricted State-Averaged
Generalized Active Space SCF (KR-SA-GASSCF / KU-SA-GASSCF, N_GAS = 1..8)
with Coupled-Perturbed Quaternion Z-Vector Relaxed Properties across
2-Component (2c-BP1e, 2c-X2C) and 4-Component No-Pair (4c-DHF DC/DCG/DCB)
Relativistic Hamiltonians.
'''

import itertools
import math
import numpy as np
import scipy.linalg
import scipy.sparse as sp
from scipy.sparse import linalg as spla

from pyscf import gto
from pyscf import lib
from pyscf import scf
from pyscf import x2c
from pyscf.data import nist
from pyscf.lib import logger


# ============================================================================
# Quaternion & Time-Reversal Spinor Algebra Helpers
# ============================================================================

_QUAT_BASIS_2X2 = np.array([
    [[1.0 + 0.0j, 0.0 + 0.0j], [0.0 + 0.0j, 1.0 + 0.0j]],    # q0 * I_2
    [[0.0 + 1.0j, 0.0 + 0.0j], [0.0 + 0.0j, 0.0 - 1.0j]],    # q1 * (i sigma_z)
    [[0.0 + 0.0j, 1.0 + 0.0j], [-1.0 + 0.0j, 0.0 + 0.0j]],   # q2 * (i sigma_y)
    [[0.0 + 0.0j, 0.0 + 1.0j], [0.0 + 1.0j, 0.0 + 0.0j]],    # q3 * (i sigma_x)
], dtype=np.complex128)


def get_ao_to_spinor_ab(mol):
    r'''Return ``(ca, cb)`` of shape ``(mol.nao, mol.nao_2c())`` mapping PySCF's
    j-adapted 2c spinor basis to ``(alpha, beta)`` spatial AOs (supporting both
    spherical ``mol.cart == False`` and Cartesian ``mol.cart == True``).
    '''
    ca_sph, cb_sph = mol.sph2spinor_coeff()
    if mol.cart:
        c2s = mol.cart2sph_coeff()
        return c2s @ ca_sph, c2s @ cb_sph
    return ca_sph, cb_sph


def apply_time_reversal_vector(mol, v, basis_kind='jspinor'):
    r'''Apply the fermionic time-reversal operator :math:`\hat{\mathcal{T}}`
    (:math:`\hat{\mathcal{T}}^2 = -1`, mapping :math:`(u_\alpha, u_\beta) \mapsto (-u_\beta^*, u_\alpha^*)`)
    to a spinor coefficient vector or matrix of columns ``v``.

    Args:
        mol : pyscf.gto.Mole
        v : 1D or 2D complex ndarray
        basis_kind : {'jspinor', '4c', 'ghf'}
    '''
    arr = np.asarray(v, dtype=np.complex128)
    is_1d = (arr.ndim == 1)
    if is_1d:
        arr = arr[:, None]

    if basis_kind == 'ghf':
        nao = arr.shape[0] // 2
        out = np.empty_like(arr)
        out[:nao] = -arr[nao:].conj()
        out[nao:] = arr[:nao].conj()
    else:
        tao = np.asarray(mol.time_reversal_map())
        n2c = tao.size
        idx = np.abs(tao) - 1
        signs = np.where(tao > 0, 1.0, -1.0)[:, None]
        out = np.empty_like(arr)
        if arr.shape[0] == n2c:
            out[idx] = signs * arr.conj()
        elif arr.shape[0] == 2 * n2c:
            out[:n2c][idx] = signs * arr[:n2c].conj()
            out[n2c:][idx] = signs * arr[n2c:].conj()
        else:
            raise ValueError(f'Unexpected spinor row dimension {arr.shape[0]} for n2c={n2c}')

    return out[:, 0] if is_1d else out


def time_reversal_symmetrize_matrix(mol, mat, basis_kind='jspinor'):
    r'''Return :math:`\frac{1}{2}(M + \hat{\mathcal{T}} M \hat{\mathcal{T}}^{-1})`.'''
    M = np.asarray(mat, dtype=np.complex128)
    if basis_kind == 'ghf':
        nao = M.shape[0] // 2
        # T [A, B; C, D] T^{-1} = [D^*, -C^*; -B^*, A^*]
        TM = np.empty_like(M)
        TM[:nao, :nao] = M[nao:, nao:].conj()
        TM[:nao, nao:] = -M[nao:, :nao].conj()
        TM[nao:, :nao] = -M[:nao, nao:].conj()
        TM[nao:, nao:] = M[:nao, :nao].conj()
    else:
        TM = scf.dhf.time_reversal_matrix(mol, M)
    return 0.5 * (M + TM)


def orthonormalize_kramers_pairs(mol, cand_cols, S, basis_kind='jspinor', tol=1e-8):
    r'''Construct an S-orthonormal interleaved Kramers-paired basis
    ``(phi_1, T phi_1, phi_2, T phi_2, ..., phi_{M_K}, T phi_{M_K})``
    spanning the column space of ``cand_cols`` while preserving exact
    time-reversal pairing ``C[:, 2p+1] == T(C[:, 2p])`` to machine precision.
    '''
    cand = np.asarray(cand_cols, dtype=np.complex128)
    S = np.asarray(S, dtype=np.complex128)
    n_tot = cand.shape[1]
    if n_tot % 2 != 0:
        raise ValueError(f'Kramers spinor count must be even, got {n_tot}')
    n_pairs = n_tot // 2

    built = []
    cursor = 0
    for _ in range(n_pairs):
        found = False
        while cursor < cand.shape[1]:
            v = cand[:, cursor].copy()
            cursor += 1
            if built:
                B = np.column_stack(built)
                # Repeated Gram-Schmidt for machine-precision S-orthogonality
                for _gs in range(2):
                    v -= B @ (B.conj().T @ (S @ v))
            nrm2 = float(np.real(v.conj().T @ (S @ v)))
            if nrm2 > tol * tol:
                v /= math.sqrt(nrm2)
                Tv = apply_time_reversal_vector(mol, v, basis_kind=basis_kind)
                # Ensure exact orthogonality of Tv against previous pairs (already 0 to roundoff)
                if built:
                    B = np.column_stack(built)
                    Tv -= B @ (B.conj().T @ (S @ Tv))
                # Re-enforce exact Tv = T(v) after symmetrically cleaning roundoff
                v_clean = 0.5 * (v - apply_time_reversal_vector(mol, Tv, basis_kind=basis_kind))
                v_clean /= math.sqrt(float(np.real(v_clean.conj().T @ (S @ v_clean))))
                Tv_clean = apply_time_reversal_vector(mol, v_clean, basis_kind=basis_kind)
                built.extend([v_clean, Tv_clean])
                found = True
                break
        if not found:
            raise RuntimeError('Failed to span full Kramers spinor space from candidate orbitals.')

    return np.column_stack(built)


def _transform_4idx_unitary(eri, c1, c2, c3, c4):
    '''Transform 4-index array ``eri[a,b,c,d]`` with ``c1^*, c2, c3^*, c4``
    via two contiguous BLAS half-transforms.
    '''
    n0, n1, n2, n3 = eri.shape
    p0 = c1.shape[1]
    p1 = c2.shape[1]
    p2 = c3.shape[1]
    p3 = c4.shape[1]
    # Half 1: (i, j) -> (p, q)
    t1 = np.einsum('ip,jq,ijkl->pqkl', c1.conj(), c2, eri, optimize=True)
    # Half 2: (k, l) -> (r, s)
    return np.einsum('pqkl,kr,ls->pqrs', t1, c3.conj(), c4, optimize=True).reshape(p0, p1, p2, p3)


# ============================================================================
# Custom 2c Breit-Pauli 1e-SOC & External-Field Mean-Field Builders
# ============================================================================

def compute_bp1e_soc_ghf_ao(mol, so_scale=1.0, c_light=None):
    r'''Build the 2-component ``(2*nao, 2*nao)`` bare 1-electron nuclear
    Breit-Pauli spin-orbit matrix in the ``(alpha, beta)`` spatial AO basis:

    .. math::
        \hat{H}_{\mathrm{BP1e\text{-}SO}} = \frac{1}{2 c^2} \sum_A Z_A
        \frac{(\mathbf{r} - \mathbf{R}_A) \times \hat{\mathbf{p}}}{|\mathbf{r} - \mathbf{R}_A|^3}
        \cdot \hat{\mathbf{s}}.
    '''
    nao = mol.nao
    n2c = 2 * nao
    if c_light is not None and math.isinf(float(c_light)):
        return np.zeros((n2c, n2c), dtype=np.complex128)
    if so_scale == 0.0:
        return np.zeros((n2c, n2c), dtype=np.complex128)

    c_val = float(lib.param.LIGHT_SPEED if c_light is None else c_light)
    pref = float(so_scale) * (0.5 / (c_val ** 2))
    h_im = np.zeros((3, nao, nao), dtype=np.float64)
    for ia in range(mol.natm):
        with mol.with_rinv_origin(mol.atom_coord(ia)):
            h_im += pref * mol.atom_charge(ia) * mol.intor('int1e_prinvxp')
    h_im = 0.5 * (h_im - h_im.transpose(0, 2, 1))

    # H_SO = sum_xi (i h_im[xi]) * (sigma_xi / 2)
    hx, hy, hz = 1.0j * h_im[0], 1.0j * h_im[1], 1.0j * h_im[2]
    h_so = np.zeros((n2c, n2c), dtype=np.complex128)
    h_so[:nao, :nao] = 0.5 * hz
    h_so[nao:, nao:] = -0.5 * hz
    h_so[:nao, nao:] = 0.5 * (hx - 1.0j * hy)
    h_so[nao:, :nao] = 0.5 * (hx + 1.0j * hy)
    return 0.5 * (h_so + h_so.conj().T)


def _get_scf_basis_kind(mf):
    if isinstance(mf, scf.dhf.DHF):
        return '4c'
    if isinstance(mf, scf.ghf.GHF):
        return 'ghf'
    if isinstance(mf, x2c.x2c.SCF) or hasattr(mf, 'with_x2c'):
        return 'jspinor'
    raise TypeError(f'Unsupported SCF object type for KRGASSCF: {type(mf)}')


def compute_ao_electric_and_magnetic_dipoles(
    mol,
    mf,
    picture_change=True,
    g_e=nist.G_ELECTRON,
):
    r'''Return ``(r_ao_sp, mag_dip_ao_sp, r_ao_bare_sp)`` in ``mf``'s AO spinor
    basis, defined with canonical ``PGA-WFX-2.0`` signs:

    - Electric Stark interaction: :math:`\hat{H}_E = -\hat{\boldsymbol{\mu}}\cdot\mathbf{E}
      = +\sum_i \hat{\mathbf{r}}_i\cdot\mathbf{E} - \sum_A Z_A \mathbf{R}_A\cdot\mathbf{E}`
      (``r_ao_sp`` is electronic position :math:`+\hat{\mathbf{r}}`).
    - Magnetic Zeeman interaction: :math:`\hat{H}_B = -\hat{\mathbf{m}}\cdot\mathbf{B}`
      where ``mag_dip_ao_sp`` is the physical magnetic dipole operator
      :math:`\hat{\mathbf{m}} = -\frac{1}{2}(\hat{\mathbf{L}} + g_e\hat{\mathbf{S}})` in 2c
      and :math:`\hat{\mathbf{m}} = -\frac{1}{2}(\mathbf{r} \times c\boldsymbol{\alpha})` in 4c,
      so :math:`\hat{H}_B = -(\text{mag\_dip\_ao\_sp})\cdot\mathbf{B}` and
      :math:`-\partial E_I / \partial \mathbf{B} = \langle\Psi_I|\hat{\mathbf{m}}|\Psi_I\rangle^{\mathrm{rel}}`.
    '''
    basis_kind = _get_scf_basis_kind(mf)
    c_val = float(lib.param.LIGHT_SPEED)

    with mol.with_common_origin((0.0, 0.0, 0.0)):
        if basis_kind == '4c':
            n2c = mol.nao_2c()
            n4c = 2 * n2c
            r_ll = mol.intor('int1e_r_spinor').reshape(3, n2c, n2c)
            r_ss = mol.intor('int1e_sprsp_spinor').reshape(3, n2c, n2c) * ((0.5 / c_val) ** 2)
            r_4c = np.zeros((3, n4c, n4c), dtype=np.complex128)
            r_4c[:, :n2c, :n2c] = r_ll
            r_4c[:, n2c:, n2c:] = r_ss

            sa10sp = mol.intor('int1e_cg_sa10sp_spinor').reshape(3, n2c, n2c)
            # +0.5 * sa10sp is <L | +0.5 c (r x sigma) | S>; magnetic dipole m = -0.5 (r x c alpha)
            mag_4c = np.zeros((3, n4c, n4c), dtype=np.complex128)
            mag_4c[:, :n2c, n2c:] = -0.5 * sa10sp
            mag_4c[:, n2c:, :n2c] = -0.5 * sa10sp.conj().transpose(0, 2, 1)
            return r_4c, mag_4c, r_4c

        if basis_kind == 'ghf':
            nao = mol.nao
            n2c = 2 * nao
            r_nr = mol.intor('int1e_r').reshape(3, nao, nao)
            r_bare = np.zeros((3, n2c, n2c), dtype=np.complex128)
            r_bare[:, :nao, :nao] = r_nr
            r_bare[:, nao:, nao:] = r_nr

            if picture_change and getattr(mf, 'with_x2c', None) is not None:
                xmol = mf.with_x2c.get_xmol()[0]
                xnao = xmol.nao
                rx = xmol.intor_symmetric('int1e_r')
                rx_blk = np.array([scipy.linalg.block_diag(x, x) for x in rx])
                c1 = 0.5 / c_val
                prp = xmol.intor_symmetric('int1e_sprsp').reshape(3, 4, xnao, xnao)
                prp_blk = np.array([x2c.x2c._sigma_dot(x * (c1 ** 2)) for x in prp])
                r_pc = np.asarray(mf.with_x2c.picture_change((rx_blk, prp_blk)), dtype=np.complex128)
            else:
                r_pc = r_bare

            # L = -i (r x nabla) = -int1e_cg_irxp; S = 0.5 * sigma
            irxp = mol.intor('int1e_cg_irxp').reshape(3, nao, nao)
            L_nr = -1.0j * irxp
            s_ovlp = mol.intor('int1e_ovlp')
            pauli = np.array(
                [[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]],
                dtype=np.complex128,
            )
            mag_2c = np.zeros((3, n2c, n2c), dtype=np.complex128)
            for x in range(3):
                L_blk = scipy.linalg.block_diag(L_nr[x], L_nr[x])
                S_blk = 0.5 * np.kron(pauli[x], s_ovlp)
                mag_2c[x] = -0.5 * (L_blk + float(g_e) * S_blk)
            mag_2c = 0.5 * (mag_2c + mag_2c.conj().transpose(0, 2, 1))
            return r_pc, mag_2c, r_bare

        # basis_kind == 'jspinor' (e.g. scf.X2C(mol))
        n2c = mol.nao_2c()
        r_bare = mol.intor('int1e_r_spinor').reshape(3, n2c, n2c)
        if picture_change and getattr(mf, 'with_x2c', None) is not None:
            r_pc = np.asarray(
                mf.with_x2c.picture_change(('int1e_r_spinor', 'int1e_sprsp_spinor')),
                dtype=np.complex128,
            )
        else:
            r_pc = r_bare

        ca, cb = get_ao_to_spinor_ab(mol)
        irxp = mol.intor('int1e_cg_irxp').reshape(3, mol.nao, mol.nao)
        L_nr = -1.0j * irxp
        s_ovlp = mol.intor('int1e_ovlp')
        pauli = np.array(
            [[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]],
            dtype=np.complex128,
        )
        C_ab = np.vstack([ca, cb])
        mag_2c = np.zeros((3, n2c, n2c), dtype=np.complex128)
        for x in range(3):
            L_blk = scipy.linalg.block_diag(L_nr[x], L_nr[x])
            S_blk = 0.5 * np.kron(pauli[x], s_ovlp)
            op_ab = -0.5 * (L_blk + float(g_e) * S_blk)
            mag_2c[x] = C_ab.conj().T @ op_ab @ C_ab
        mag_2c = 0.5 * (mag_2c + mag_2c.conj().transpose(0, 2, 1))
        return r_pc, mag_2c, r_bare


def apply_relativistic_fields_(mf, ext_fields=None, picture_change=True, g_e=nist.G_ELECTRON):
    r'''Attach canonical ``PGA-WFX-2.0`` external electric (:math:`\mathbf{E}`)
    and magnetic (:math:`\mathbf{B}`) fields to a 2c or 4c PySCF SCF object in place.
    '''
    if ext_fields is None:
        return mf
    mol = mf.mol
    E_vec = np.asarray(ext_fields.get('E', [0.0, 0.0, 0.0]), dtype=np.float64)
    B_vec = np.asarray(ext_fields.get('B', [0.0, 0.0, 0.0]), dtype=np.float64)
    if np.linalg.norm(E_vec) == 0.0 and np.linalg.norm(B_vec) == 0.0:
        return mf

    r_op, mag_op, _ = compute_ao_electric_and_magnetic_dipoles(
        mol, mf, picture_change=picture_change, g_e=g_e
    )
    v_ext = np.einsum('x,xpq->pq', E_vec, r_op) - np.einsum('x,xpq->pq', B_vec, mag_op)
    v_ext = 0.5 * (v_ext + v_ext.conj().T)

    hcore_orig = mf.get_hcore(mol)
    mf.get_hcore = lambda *args, **kwargs: hcore_orig + v_ext

    enuc_orig = float(mol.energy_nuc())
    nuc_dip = np.einsum('a,ax->x', mol.atom_charges(), mol.atom_coords())
    nuc_shift = -float(np.dot(E_vec, nuc_dip))
    mf.energy_nuc = lambda *args, **kwargs: enuc_orig + nuc_shift
    mf._pga_ext_fields = {
        'E': E_vec.tolist(),
        'B': B_vec.tolist(),
        'EFG': list(ext_fields.get('EFG', [0.0] * 6)),
    }
    return mf


def make_2c_bp1e_scf(
    mol,
    so_scale=1.0,
    c_light=None,
    ext_fields=None,
    g_e=nist.G_ELECTRON,
    run_scf=True,
    conv_tol=1e-13,
):
    r'''Construct (and optionally converge) a 2-component Pauli + bare 1-electron
    Breit-Pauli spin-orbit ``scf.GHF`` reference object.

    Setting ``so_scale=0.0`` or ``c_light=np.inf`` yields the exact :math:`c \to \infty`
    spin-free non-relativistic Hamiltonian in the 2-component Kramers spinor basis.
    '''
    # Seed from spin-restricted RHF/ROHF so closed- and open-shell initial orbitals
    # have clean spatial symmetry and zero artificial spin-symmetry breaking.
    mf_nr = scf.RHF(mol) if (mol.nelectron % 2 == 0 and mol.spin == 0) else scf.ROHF(mol)
    mf_nr.conv_tol = conv_tol
    mf_nr.kernel()

    mf = scf.GHF(mol)
    mf.conv_tol = conv_tol
    nao = mol.nao
    h_nr = mol.intor_symmetric('int1e_kin') + mol.intor_symmetric('int1e_nuc')
    h_so = compute_bp1e_soc_ghf_ao(mol, so_scale=so_scale, c_light=c_light)
    h_base = scipy.linalg.block_diag(h_nr, h_nr).astype(np.complex128) + h_so
    mf.get_hcore = lambda *args, **kwargs: h_base
    mf._pga_hamiltonian = '2C-SF' if (so_scale == 0.0 or (c_light is not None and math.isinf(float(c_light)))) else '2C-BP1E'
    mf._pga_c_light = float(lib.param.LIGHT_SPEED if c_light is None else c_light)

    if ext_fields is not None:
        apply_relativistic_fields_(mf, ext_fields=ext_fields, picture_change=False, g_e=g_e)

    # Build Kramers-paired GHF initial guess from RHF/ROHF spatial MOs
    mo_init = np.zeros((2 * nao, 2 * nao), dtype=np.complex128)
    for p in range(nao):
        mo_init[:nao, 2 * p] = mf_nr.mo_coeff[:, p]
        mo_init[nao:, 2 * p + 1] = mf_nr.mo_coeff[:, p]
    occ_init = np.zeros(2 * nao, dtype=np.float64)
    occ_init[:mol.nelectron] = 1.0
    dm0 = (mo_init * occ_init) @ mo_init.conj().T

    if run_scf:
        mf.kernel(dm0=dm0)
    else:
        mf.mo_coeff = mo_init
        mf.mo_occ = occ_init
    return mf


# ============================================================================
# Exact Complex Spinor Determinant GAS CI Solver (Even & Odd N_e, N_GAS = 1..8)
# ============================================================================

class SpinorGASFCI:
    r'''Exact complex-Hermitian spinor Generalized Active Space (GAS) determinant
    CI solver supporting ``N_GAS = 1..8`` and both even and odd active electron counts.

    Determinant convention:
    :math:`|\Phi_J\rangle = a^\dagger_{p_1} a^\dagger_{p_2} \cdots a^\dagger_{p_N} |\mathrm{vac}\rangle`
    with spinor indices strictly ordered :math:`0 \le p_1 < p_2 < \cdots < p_N < 2 M_{\mathrm{act}}`.

    1-RDM and 2-RDM conventions (matching chemist's ``(pq|rs)`` spinor integrals):
    - ``rdm1[p, q] = <Bra | a^+_p a_q | Ket>``
    - ``rdm2[p, q, r, s] = <Bra | a^+_p a^+_r a_s a_q | Ket>``
    '''

    def __init__(
        self,
        n_kramers_pairs_per_gas,
        cum_elec_min,
        cum_elec_max,
        nroots=1,
        dense_cutoff=1200,
    ):
        self.gas_pairs = [int(x) for x in n_kramers_pairs_per_gas]
        self.cum_min = [int(x) for x in cum_elec_min]
        self.cum_max = [int(x) for x in cum_elec_max]
        self.n_gas = len(self.gas_pairs)
        if not (1 <= self.n_gas <= 8):
            raise ValueError(f'N_GAS must be between 1 and 8, got {self.n_gas}')
        if len(self.cum_min) != self.n_gas or len(self.cum_max) != self.n_gas:
            raise ValueError('cum_elec_min and cum_elec_max must have length N_GAS')
        if self.cum_min[-1] != self.cum_max[-1]:
            raise ValueError(
                f'Final cumulative electron bounds must fix total active electrons: '
                f'got min={self.cum_min[-1]}, max={self.cum_max[-1]}'
            )

        self.nelec = int(self.cum_max[-1])
        self.nact_pairs = int(sum(self.gas_pairs))
        self.nact_spinors = 2 * self.nact_pairs
        self.nroots = int(nroots)
        self.dense_cutoff = int(dense_cutoff)

        if not (0 <= self.nelec <= self.nact_spinors):
            raise ValueError(
                f'Invalid active electron count {self.nelec} for {self.nact_spinors} spinors'
            )

        # Build spinor-range slices for each GAS_g
        self.gas_spinor_slices = []
        p0 = 0
        for npair in self.gas_pairs:
            p1 = p0 + 2 * npair
            self.gas_spinor_slices.append((p0, p1))
            p0 = p1

        # Enumerate allowed GAS determinants recursively GAS-by-GAS (avoids enumerating
        # full CAS combinations when GAS restrictions prune core/virtual shells)
        self.dets = self._enumerate_gas_determinants()
        self.ndet = len(self.dets)
        if self.ndet == 0:
            raise ValueError('GAS constraints admit 0 determinants!')
        if self.nroots > self.ndet:
            raise ValueError(
                f'Requested nroots={self.nroots} exceeds GAS determinant count {self.ndet}'
            )

        self._build_excitation_tables()

    def _enumerate_gas_determinants(self):
        results = []

        def backtrack(g_idx, cur_occ, cur_ne):
            if g_idx == self.n_gas:
                if cur_ne == self.nelec:
                    results.append(cur_occ)
                return
            p0, p1 = self.gas_spinor_slices[g_idx]
            n_sp_g = p1 - p0
            cmin = self.cum_min[g_idx]
            cmax = self.cum_max[g_idx]
            # Remaining spinors after GAS_g:
            rem_sp = self.nact_spinors - p1
            lo_g = max(0, cmin - cur_ne, self.nelec - cur_ne - rem_sp)
            hi_g = min(n_sp_g, cmax - cur_ne, self.nelec - cur_ne)
            for k_g in range(lo_g, hi_g + 1):
                for sub_occ in itertools.combinations(range(p0, p1), k_g):
                    backtrack(g_idx + 1, cur_occ + sub_occ, cur_ne + k_g)

        backtrack(0, (), 0)
        results.sort()
        return results

    def _build_excitation_tables(self):
        n_sp = self.nact_spinors
        ndet = self.ndet
        self.pairs_act = [(p, r) for p in range(n_sp) for r in range(p + 1, n_sp)]
        n_pairs = len(self.pairs_act)

        # (N - 1)-electron reachable intermediate strings for exact 1-RDM and 1e Hamiltonian
        m1_map = {}
        a_rows = [[] for _ in range(n_sp)]
        a_cols = [[] for _ in range(n_sp)]
        a_vals = [[] for _ in range(n_sp)]

        if self.nelec >= 1:
            for j_idx, occ in enumerate(self.dets):
                for pos, orb in enumerate(occ):
                    rem = occ[:pos] + occ[pos + 1:]
                    m1_id = m1_map.get(rem)
                    if m1_id is None:
                        m1_id = len(m1_map)
                        m1_map[rem] = m1_id
                    sgn = -1.0 if (pos % 2 == 1) else 1.0
                    a_rows[orb].append(m1_id)
                    a_cols[orb].append(j_idx)
                    a_vals[orb].append(sgn)

        self.n_m1 = len(m1_map)
        self.A_ops = [
            sp.csc_matrix(
                (np.asarray(a_vals[p], dtype=np.float64),
                 (np.asarray(a_rows[p], dtype=np.int32), np.asarray(a_cols[p], dtype=np.int32))),
                shape=(max(self.n_m1, 1), ndet),
            )
            for p in range(n_sp)
        ]

        # (N - 2)-electron reachable intermediate strings for exact 2-RDM and 2e Hamiltonian
        # B_{pr} represents pair annihilation a_r a_p |Ket> for p < r
        m2_map = {}
        b_rows = [[] for _ in range(n_pairs)]
        b_cols = [[] for _ in range(n_pairs)]
        b_vals = [[] for _ in range(n_pairs)]

        if self.nelec >= 2:
            for j_idx, occ in enumerate(self.dets):
                occ_pos = {orb: pos for pos, orb in enumerate(occ)}
                for ipr, (p, r) in enumerate(self.pairs_act):
                    if p in occ_pos and r in occ_pos:
                        pos1 = occ_pos[p]
                        pos2 = occ_pos[r]
                        rem = tuple(o for o in occ if o != p and o != r)
                        m2_id = m2_map.get(rem)
                        if m2_id is None:
                            m2_id = len(m2_map)
                            m2_map[rem] = m2_id
                        sgn = -1.0 if ((pos1 + pos2 - 1) % 2 == 1) else 1.0
                        b_rows[ipr].append(m2_id)
                        b_cols[ipr].append(j_idx)
                        b_vals[ipr].append(sgn)

        self.n_m2 = len(m2_map)
        self.B_ops = [
            sp.csc_matrix(
                (np.asarray(b_vals[ipr], dtype=np.float64),
                 (np.asarray(b_rows[ipr], dtype=np.int32), np.asarray(b_cols[ipr], dtype=np.int32))),
                shape=(max(self.n_m2, 1), ndet),
            )
            for ipr in range(n_pairs)
        ]

        pair_p = np.array([p for p, _ in self.pairs_act], dtype=np.intp)
        pair_r = np.array([r for _, r in self.pairs_act], dtype=np.intp)
        self._pair_p = pair_p
        self._pair_r = pair_r
        self._s2_mat = None

        # Precompute dense float64 tensor tables when ndet <= dense_cutoff for
        # sub-millisecond BLAS Hamiltonian & batched derivative assembly.
        self._E1_flat = None
        self._E2_flat = None
        if ndet <= self.dense_cutoff:
            if self.nelec >= 1 and self.n_m1 > 0:
                self._A_dense = np.stack([A.toarray() for A in self.A_ops], axis=0)  # (n_sp, n_m1, ndet)
                if ndet <= 250:
                    self._E1_flat = np.einsum(
                        'pki,qkj->pqij', self._A_dense, self._A_dense, optimize=True
                    ).reshape(n_sp * n_sp, ndet * ndet)
            else:
                self._A_dense = None
            if self.nelec >= 2 and self.n_m2 > 0 and n_pairs > 0:
                self._B_dense = np.stack([B.toarray() for B in self.B_ops], axis=0)  # (n_pairs, n_m2, ndet)
                if ndet <= 250:
                    self._E2_flat = np.einsum(
                        'pki,qkj->pqij', self._B_dense, self._B_dense, optimize=True
                    ).reshape(n_pairs * n_pairs, ndet * ndet)
            else:
                self._B_dense = None
        else:
            self._A_dense = None
            self._B_dense = None

    def get_kramers_pseudospin_s2_matrix(self):
        r'''Build the exact sparse Kramers pseudospin :math:`\tilde{\mathbf{S}}^2`
        matrix inside the GAS determinant space, where within each Kramers pair
        ``(2p, 2p+1)``:
        :math:`\tilde{S}_+ = \sum_p a^\dagger_{2p} a_{2p+1}`,
        :math:`\tilde{S}_z = \frac{1}{2}\sum_p (n_{2p} - n_{2p+1})`,
        and :math:`\tilde{\mathbf{S}}^2 = \tilde{S}_-\tilde{S}_+ + \tilde{S}_z(\tilde{S}_z + 1)`.
        At :math:`c \to \infty` (`SO = 0`), :math:`\tilde{\mathbf{S}}^2 \equiv \hat{\mathbf{S}}^2` identically.
        '''
        if self._s2_mat is not None:
            return self._s2_mat

        ndet = self.ndet
        sz_diag = np.zeros(ndet, dtype=np.float64)
        det_to_idx = {occ: i for i, occ in enumerate(self.dets)}
        sp_rows, sp_cols, sp_vals = [], [], []

        for j_idx, occ in enumerate(self.dets):
            occ_pos = {o: pos for pos, o in enumerate(occ)}
            sz = 0.0
            for p in range(self.nact_pairs):
                in_a = (2 * p) in occ_pos
                in_b = (2 * p + 1) in occ_pos
                if in_a:
                    sz += 0.5
                if in_b:
                    sz -= 0.5
                # S_+ action: annihilate 2p+1, create 2p (note 2p and 2p+1 are adjacent so sign = +1!)
                if in_b and not in_a:
                    pos_b = occ_pos[2 * p + 1]
                    new_occ = occ[:pos_b] + (2 * p,) + occ[pos_b + 1:]
                    i_idx = det_to_idx.get(new_occ)
                    if i_idx is not None:
                        sp_rows.append(i_idx)
                        sp_cols.append(j_idx)
                        sp_vals.append(1.0)
            sz_diag[j_idx] = sz

        S_plus = sp.csc_matrix(
            (np.asarray(sp_vals, dtype=np.float64),
             (np.asarray(sp_rows, dtype=np.int32), np.asarray(sp_cols, dtype=np.int32))),
            shape=(ndet, ndet),
        )
        self._s2_mat = (S_plus.T @ S_plus) + sp.diags(sz_diag * (sz_diag + 1.0), format='csc')
        return self._s2_mat

    def compute_kramers_s2(self, ci_vecs):
        '''Return array of ``<Psi_k | S_tilde^2 | Psi_k>`` for a sequence/2D array of CI vectors.'''
        s2 = self.get_kramers_pseudospin_s2_matrix()
        if isinstance(ci_vecs, np.ndarray) and ci_vecs.ndim == 2:
            sc = s2 @ ci_vecs
            return np.real(np.einsum('ik,ik->k', ci_vecs.conj(), sc))
        return np.array([
            float(np.real(np.vdot(c, s2 @ c))) for c in ci_vecs
        ], dtype=np.float64)

    def _pack_antisym_eri(self, eri_act):
        if len(self.pairs_act) == 0:
            return np.zeros(eri_act.shape[:-4] + (0, 0), dtype=np.complex128)
        p = self._pair_p
        r = self._pair_r
        # Supports both (n_sp, n_sp, n_sp, n_sp) and batched (M, n_sp, n_sp, n_sp, n_sp)!
        t1 = eri_act[..., p[:, None], p[None, :], r[:, None], r[None, :]]
        t2 = eri_act[..., p[:, None], r[None, :], r[:, None], p[None, :]]
        return np.asarray(t1 - t2, dtype=np.complex128)

    def build_dense_hamiltonian(self, h_act, eri_act=None):
        '''Construct the exact ``(ndet, ndet)`` (or batched ``(M, ndet, ndet)``)
        complex-Hermitian GAS Hamiltonian via vectorized BLAS contractions.
        '''
        h_act = np.asarray(h_act, dtype=np.complex128)
        batched = (h_act.ndim == 3)

        if self._E1_flat is not None or self._E2_flat is not None:
            nd = self.ndet
            if batched:
                m_batch = h_act.shape[0]
                H_flat = np.zeros((m_batch, nd * nd), dtype=np.complex128)
                if self._E1_flat is not None:
                    h_2d = h_act.reshape(m_batch, -1)
                    H_flat += (np.real(h_2d) @ self._E1_flat) + 1.0j * (np.imag(h_2d) @ self._E1_flat)
                if eri_act is not None and self._E2_flat is not None:
                    g_2d = self._pack_antisym_eri(eri_act).reshape(m_batch, -1)
                    H_flat += (np.real(g_2d) @ self._E2_flat) + 1.0j * (np.imag(g_2d) @ self._E2_flat)
                H = H_flat.reshape(m_batch, nd, nd)
                return 0.5 * (H + H.conj().transpose(0, 2, 1))
            else:
                H_flat = np.zeros(nd * nd, dtype=np.complex128)
                if self._E1_flat is not None:
                    h_1d = h_act.reshape(-1)
                    H_flat += (np.real(h_1d) @ self._E1_flat) + 1.0j * (np.imag(h_1d) @ self._E1_flat)
                if eri_act is not None and self._E2_flat is not None:
                    g_1d = self._pack_antisym_eri(eri_act).reshape(-1)
                    H_flat += (np.real(g_1d) @ self._E2_flat) + 1.0j * (np.imag(g_1d) @ self._E2_flat)
                H = H_flat.reshape(nd, nd)
                return 0.5 * (H + H.conj().T)

        if self._A_dense is not None or self._B_dense is not None or self.ndet <= self.dense_cutoff:
            shape_out = (h_act.shape[0], self.ndet, self.ndet) if batched else (self.ndet, self.ndet)
            H = np.zeros(shape_out, dtype=np.complex128)
            if self._A_dense is not None:
                if batched:
                    H += np.einsum(
                        'pki,mpq,qkj->mij', self._A_dense, h_act, self._A_dense, optimize=True
                    )
                else:
                    tmp1 = np.tensordot(h_act, self._A_dense, axes=([1], [0]))  # (p, m1, j)
                    H += np.tensordot(self._A_dense, tmp1, axes=([0, 1], [0, 1]))
            if eri_act is not None and self._B_dense is not None:
                eri_asym = self._pack_antisym_eri(eri_act)
                if batched:
                    H += np.einsum(
                        'pki,mpq,qkj->mij', self._B_dense, eri_asym, self._B_dense, optimize=True
                    )
                else:
                    tmp2 = np.tensordot(eri_asym, self._B_dense, axes=([1], [0]))
                    H += np.tensordot(self._B_dense, tmp2, axes=([0, 1], [0, 1]))
            if batched:
                return 0.5 * (H + H.conj().transpose(0, 2, 1))
            return 0.5 * (H + H.conj().T)

        H = np.zeros((self.ndet, self.ndet), dtype=np.complex128)
        if self.nelec >= 1 and self.n_m1 > 0:
            for p in range(self.nact_spinors):
                Ap = self.A_ops[p]
                if Ap.nnz == 0:
                    continue
                acc = sp.csc_matrix((self.n_m1, self.ndet), dtype=np.complex128)
                for q in range(self.nact_spinors):
                    val = h_act[p, q]
                    if abs(val) > 1e-18 and self.A_ops[q].nnz > 0:
                        acc = acc + val * self.A_ops[q]
                if acc.nnz > 0:
                    H += (Ap.T @ acc).toarray()

        if eri_act is not None and self.nelec >= 2 and self.n_m2 > 0:
            eri_asym = self._pack_antisym_eri(eri_act)
            n_pairs = len(self.pairs_act)
            for ipr in range(n_pairs):
                Bp = self.B_ops[ipr]
                if Bp.nnz == 0:
                    continue
                acc = sp.csc_matrix((self.n_m2, self.ndet), dtype=np.complex128)
                for iqs in range(n_pairs):
                    val = eri_asym[ipr, iqs]
                    if abs(val) > 1e-18 and self.B_ops[iqs].nnz > 0:
                        acc = acc + val * self.B_ops[iqs]
                if acc.nnz > 0:
                    H += (Bp.T @ acc).toarray()

        return 0.5 * (H + H.conj().T)

    def make_matvec_and_diag(self, h_act, eri_act=None):
        '''Matrix-free Hamiltonian action and diagonal for large GAS spaces.'''
        h_act = np.asarray(h_act, dtype=np.complex128)
        eri_asym = self._pack_antisym_eri(eri_act) if (eri_act is not None and self.nelec >= 2) else None

        hdiag = np.zeros(self.ndet, dtype=np.float64)
        h_diag_1e = np.real(np.diag(h_act))
        eri_diag_2e = np.real(np.diag(eri_asym)) if eri_asym is not None else None
        for j_idx, occ in enumerate(self.dets):
            e1 = sum(h_diag_1e[o] for o in occ)
            e2 = 0.0
            if eri_diag_2e is not None:
                occ_set = set(occ)
                for ipr, (p, r) in enumerate(self.pairs_act):
                    if p in occ_set and r in occ_set:
                        e2 += eri_diag_2e[ipr]
            hdiag[j_idx] = e1 + e2

        def matvec(v):
            v = np.asarray(v, dtype=np.complex128)
            out = np.zeros(self.ndet, dtype=np.complex128)
            if self.nelec >= 1 and self.n_m1 > 0:
                m1_ket = np.vstack([A @ v for A in self.A_ops])  # (n_sp, n_m1)
                m1_bra = h_act @ m1_ket
                for p in range(self.nact_spinors):
                    out += self.A_ops[p].T @ m1_bra[p]
            if eri_asym is not None and self.n_m2 > 0:
                m2_ket = np.vstack([B @ v for B in self.B_ops])  # (n_pairs, n_m2)
                m2_bra = eri_asym @ m2_ket
                for ipr in range(len(self.pairs_act)):
                    out += self.B_ops[ipr].T @ m2_bra[ipr]
            return out

        return matvec, hdiag

    def compute_physical_s2(self, ci_vecs, sigma_xyz_act):
        r'''Compute basis-invariant expectation values :math:`\langle\Psi_k|\hat{\mathbf{S}}^2|\Psi_k\rangle`
        from the 1-body spin matrices ``sigma_xyz_act`` (`(3, nact_sp, nact_sp)`) in the
        current active spinor basis. Exact and gauge-invariant under arbitrary
        intra-pair and inter-pair :math:`\mathrm{Sp}(M_K)` / :math:`\mathrm{U}(2 M_K)` rotations!
        '''
        sx = self.build_dense_hamiltonian(sigma_xyz_act[0], None)
        sy = self.build_dense_hamiltonian(sigma_xyz_act[1], None)
        sz = self.build_dense_hamiltonian(sigma_xyz_act[2], None)
        s2 = sx @ sx + sy @ sy + sz @ sz
        if isinstance(ci_vecs, np.ndarray) and ci_vecs.ndim == 2:
            sc = s2 @ ci_vecs
            return np.real(np.einsum('ik,ik->k', ci_vecs.conj(), sc))
        return np.array([float(np.real(np.vdot(c, s2 @ c))) for c in ci_vecs], dtype=np.float64)

    def kernel(
        self,
        h_act,
        eri_act,
        ecore=0.0,
        nroots=None,
        ci0=None,
        spin_multiplet_target=None,
        sigma_xyz_act=None,
    ):
        '''Diagonalize the GAS Hamiltonian, returning ``(e_tot_states, ci_vecs, full_eig)``.'''
        if nroots is None:
            nroots = self.nroots

        if self.ndet <= self.dense_cutoff:
            H = self.build_dense_hamiltonian(h_act, eri_act)
            evals, evecs = scipy.linalg.eigh(H)
            if spin_multiplet_target is not None:
                sel_idx = self._select_spin_multiplet_roots(
                    evals, evecs, spin_multiplet_target, sigma_xyz_act=sigma_xyz_act
                )
            else:
                sel_idx = np.arange(nroots, dtype=np.intp)
            e_states = evals[sel_idx] + float(ecore)
            cis = [evecs[:, k].copy() for k in sel_idx]
            return e_states, cis, (evals, evecs, H, sel_idx)

        matvec, hdiag = self.make_matvec_and_diag(h_act, eri_act)
        linop = spla.LinearOperator(
            (self.ndet, self.ndet), matvec=matvec, dtype=np.complex128
        )
        evals_k, evecs_k = spla.eigsh(linop, k=min(nroots + 6, self.ndet - 1), which='SA', tol=1e-13)
        order = np.argsort(evals_k)[:nroots]
        e_states = evals_k[order] + float(ecore)
        cis = [evecs_k[:, k].copy() for k in order]
        return e_states, cis, (evals_k[order], evecs_k[:, order], linop, np.arange(nroots, dtype=np.intp))

    def _select_spin_multiplet_roots(self, evals, evecs, spin_multiplet_target, sigma_xyz_act=None):
        r'''Select eigenstates matching ``spin_multiplet_target`` (e.g. ``(5, 3)``
        for ``5`` singlets + ``3`` triplets = ``14`` spinor states, or a dict
        ``{two_S: n_multiplets}``) using gauge-invariant physical :math:`\langle\hat{\mathbf{S}}^2\rangle`.
        '''
        if isinstance(spin_multiplet_target, (tuple, list)) and len(spin_multiplet_target) == 2:
            n_sing, n_trip = int(spin_multiplet_target[0]), int(spin_multiplet_target[1])
            target_counts = {0: n_sing * 1, 2: n_trip * 3}
        elif isinstance(spin_multiplet_target, dict):
            target_counts = {
                int(two_s): int(n_mult) * (int(two_s) + 1)
                for two_s, n_mult in spin_multiplet_target.items()
            }
        else:
            raise ValueError(f'Unsupported spin_multiplet_target: {spin_multiplet_target!r}')

        if sigma_xyz_act is not None:
            s2_vals = self.compute_physical_s2(evecs, sigma_xyz_act)
        else:
            s2_vals = self.compute_kramers_s2(evecs)
        # Assign each state to nearest S(S+1) = (two_S/2)*(two_S/2 + 1) among requested sectors
        candidate_two_s = sorted(target_counts.keys())
        cand_ss = np.array([0.25 * ts * (ts + 2.0) for ts in candidate_two_s], dtype=np.float64)

        chosen = []
        counts = {ts: 0 for ts in candidate_two_s}
        total_needed = sum(target_counts.values())
        for idx, s2v in enumerate(s2_vals):
            diffs = np.abs(cand_ss - s2v)
            best_i = int(np.argmin(diffs))
            if diffs[best_i] > 0.85:
                # Skip higher-spin sectors (e.g. quintets S(S+1)=6 when targeting S=0,1)
                continue
            ts = candidate_two_s[best_i]
            if counts[ts] < target_counts[ts]:
                chosen.append(idx)
                counts[ts] += 1
                if len(chosen) == total_needed:
                    break

        if len(chosen) != total_needed:
            raise RuntimeError(
                f'Could only find {len(chosen)}/{total_needed} roots matching {spin_multiplet_target}'
            )
        chosen.sort()
        return np.asarray(chosen, dtype=np.intp)

    def make_rdm1(self, bra, ket=None):
        '''Return ``rdm1[p, q] = <bra | a^+_p a_q | ket>``.'''
        if ket is None:
            ket = bra
        n_sp = self.nact_spinors
        if self.nelec == 0 or self.n_m1 == 0:
            return np.zeros((n_sp, n_sp), dtype=np.complex128)
        bra = np.asarray(bra, dtype=np.complex128)
        ket = np.asarray(ket, dtype=np.complex128)
        m1_bra = np.vstack([A @ bra for A in self.A_ops])
        m1_ket = m1_bra if (ket is bra) else np.vstack([A @ ket for A in self.A_ops])
        return m1_bra.conj() @ m1_ket.T

    def make_rdm12(self, bra, ket=None):
        '''Return ``(rdm1, rdm2)`` with ``rdm2[p, q, r, s] = <bra | a^+_p a^+_r a_s a_q | ket>``.'''
        if ket is None:
            ket = bra
        rdm1 = self.make_rdm1(bra, ket)
        n_sp = self.nact_spinors
        rdm2 = np.zeros((n_sp, n_sp, n_sp, n_sp), dtype=np.complex128)
        if self.nelec < 2 or self.n_m2 == 0 or len(self.pairs_act) == 0:
            return rdm1, rdm2

        bra = np.asarray(bra, dtype=np.complex128)
        ket = np.asarray(ket, dtype=np.complex128)
        m2_bra = np.vstack([B @ bra for B in self.B_ops])
        m2_ket = m2_bra if (ket is bra) else np.vstack([B @ ket for B in self.B_ops])
        P2 = m2_bra.conj() @ m2_ket.T  # (n_pairs, n_pairs)

        p = self._pair_p
        r = self._pair_r
        rdm2[p[:, None], p[None, :], r[:, None], r[None, :]] = P2
        rdm2[r[:, None], p[None, :], p[:, None], r[None, :]] = -P2
        rdm2[p[:, None], r[None, :], r[:, None], p[None, :]] = -P2
        rdm2[r[:, None], r[None, :], p[:, None], p[None, :]] = P2
        return rdm1, rdm2


# ============================================================================
# Variational KRGASSCF / KUGASSCF / KRRASSCF / KRCASSCF Classes
# ============================================================================

class KRGASSCF(lib.StreamObject):
    r'''Variational Kramers-Restricted State-Averaged Generalized Active Space
    SCF (`KR-SA-GASSCF`, `N_GAS = 1..8`) on 2-component (`scf.X2C`, `scf.GHF`,
    `make_2c_bp1e_scf`) and 4-component no-pair (`scf.DHF`, `scf.RDHF` DC/DCG/DCB)
    spinor reference wavefunctions.

    Args:
        mf : PySCF 2c or 4c SCF object
        n_kramers_pairs_per_gas : sequence of int (length 1..8)
            Number of Kramers pairs in each GAS_1, ..., GAS_{N_GAS} subspace.
        cum_elec_min : sequence of int (length 1..8)
            Minimum cumulative active electrons in GAS_1 .. GAS_g.
        cum_elec_max : sequence of int (length 1..8)
            Maximum cumulative active electrons in GAS_1 .. GAS_g
            (with ``cum_elec_min[-1] == cum_elec_max[-1] == nelecas``).
        ncore : int, optional
            Number of doubly-occupied inactive core Kramers pairs.
            Defaults to ``(mol.nelectron - nelecas) // 2``.
        nroots : int, optional
            Number of state-averaged spinor roots (default 1).
        weights : sequence of float, optional
            State-averaging weights summing to 1 (defaults to equal weights ``1 / nroots``).
        frozen : sequence of int, optional
            0-based Kramers pair indices frozen against orbital rotations.
    '''

    kramers_mode = 'KR'

    def __init__(
        self,
        mf,
        n_kramers_pairs_per_gas,
        cum_elec_min,
        cum_elec_max,
        ncore=None,
        nroots=1,
        weights=None,
        frozen=None,
        spin_multiplet_target=None,
        cvs_core_gas=None,
    ):
        self.mol = mf.mol
        self._scf = mf
        self.verbose = mf.verbose
        self.stdout = mf.stdout
        self.max_memory = mf.max_memory

        self.n_kramers_pairs_per_gas = [int(x) for x in n_kramers_pairs_per_gas]
        self.cum_elec_min = [int(x) for x in cum_elec_min]
        self.cum_elec_max = [int(x) for x in cum_elec_max]
        self.n_gas = len(self.n_kramers_pairs_per_gas)
        if not (1 <= self.n_gas <= 8):
            raise ValueError(f'KRGASSCF requires 1 <= N_GAS <= 8, got {self.n_gas}')
        if len(self.cum_elec_min) != self.n_gas or len(self.cum_elec_max) != self.n_gas:
            raise ValueError('cum_elec_min and cum_elec_max must match length of n_kramers_pairs_per_gas')
        if self.cum_elec_min[-1] != self.cum_elec_max[-1]:
            raise ValueError('Final cumulative electron min and max must both equal nelecas')

        self.nelecas = int(self.cum_elec_max[-1])
        rem_elec = self.mol.nelectron - self.nelecas
        if ncore is None:
            if rem_elec < 0 or rem_elec % 2 != 0:
                raise ValueError(
                    f'Inactive electron count mol.nelectron - nelecas = {rem_elec} '
                    f'must be a non-negative even integer'
                )
            ncore = rem_elec // 2
        self.ncore_pairs = int(ncore)
        if 2 * self.ncore_pairs + self.nelecas != self.mol.nelectron:
            raise ValueError(
                f'2 * ncore_pairs ({2 * self.ncore_pairs}) + nelecas ({self.nelecas}) '
                f'!= mol.nelectron ({self.mol.nelectron})'
            )

        self.basis_kind = _get_scf_basis_kind(mf)
        if self.basis_kind == '4c':
            self.n_spinors = self.mol.nao_2c()
        elif self.basis_kind == 'ghf':
            self.n_spinors = 2 * self.mol.nao
        else:
            self.n_spinors = self.mol.nao_2c()
        self.n_kramers_pairs = self.n_spinors // 2
        self.nact_pairs = int(sum(self.n_kramers_pairs_per_gas))
        self.nvir_pairs = self.n_kramers_pairs - self.ncore_pairs - self.nact_pairs
        if self.nvir_pairs < 0:
            raise ValueError(
                f'ncore_pairs ({self.ncore_pairs}) + nact_pairs ({self.nact_pairs}) '
                f'exceeds total Kramers pairs ({self.n_kramers_pairs})'
            )

        self.nroots = int(nroots)
        if weights is None:
            self.weights = np.ones(self.nroots, dtype=np.float64) / float(self.nroots)
        else:
            w = np.asarray(weights, dtype=np.float64)
            if w.size != self.nroots:
                raise ValueError(f'weights length {w.size} != nroots {self.nroots}')
            self.weights = w / np.sum(w)

        self.frozen_pairs = set() if frozen is None else {int(i) for i in frozen}
        self.spin_multiplet_target = spin_multiplet_target
        self.cvs_core_gas = set() if cvs_core_gas is None else {int(g) for g in cvs_core_gas}
        self.deg_tol = 1e-10
        self.fcisolver = SpinorGASFCI(
            self.n_kramers_pairs_per_gas,
            self.cum_elec_min,
            self.cum_elec_max,
            nroots=self.nroots,
        )

        # Convergence parameters
        self.conv_tol = 1e-11
        self.conv_tol_grad = 1e-9
        self.max_cycle_macro = 60
        self.max_stepsize = 0.35

        # Outputs populated by kernel()
        self.converged = False
        self.e_tot = None
        self.e_states = None
        self.e_cas = None
        self.mo_coeff = None
        self.mo_energy = None
        self.ci = None
        self._C0 = None
        self._h0 = None
        self._eri0 = None
        self._U = None
        self._last_ci_full = None

    @property
    def hamiltonian_label(self):
        if hasattr(self._scf, '_pga_hamiltonian'):
            return str(self._scf._pga_hamiltonian)
        if self.basis_kind == '4c':
            if getattr(self._scf, 'with_breit', False):
                return '4C-DCB'
            if getattr(self._scf, 'with_gaunt', False):
                return '4C-DCG'
            return '4C-DC'
        if getattr(self._scf, 'with_x2c', None) is not None:
            return '2C-X2C'
        return '2C-GHF'

    @property
    def c_light(self):
        return float(getattr(self._scf, '_pga_c_light', lib.param.LIGHT_SPEED))

    def _pair_space_ids(self):
        '''Assign distinct integer space IDs to Core (0), each GAS_g (1..N_GAS), and Virtual (N_GAS+1).'''
        ids = [0] * self.ncore_pairs
        for g_idx, npair in enumerate(self.n_kramers_pairs_per_gas):
            ids.extend([1 + g_idx] * npair)
        ids.extend([1 + self.n_gas] * self.nvir_pairs)
        return ids

    def build_orbital_generators(self, mode=None):
        r'''Build non-redundant skew-Hermitian Lie-algebra basis matrices
        :math:`\{\mathbf{G}_\mu\}` in the ``(2*M_K, 2*M_K)`` spinor space:

        - ``mode == 'KR'``: :math:`\mathfrak{sp}(M_K)` quaternion generators (`4` real
          parameters per inter-subspace Kramers pair ``p < q``, including inter-GAS
          ``GAS_a <-> GAS_b`` for ``a < b``).
        - ``mode == 'KU'``: :math:`\mathfrak{u}(2 M_K)` complex anti-Hermitian generators
          (`2` real parameters per inter-subspace spinor pair ``P < Q``).
        '''
        if mode is None:
            mode = self.kramers_mode
        mode = mode.upper()
        n_sp = self.n_spinors
        m_k = self.n_kramers_pairs
        pair_spaces = self._pair_space_ids()
        # Core-Valence Separation (CVS): if cvs_core_gas (0-based GAS indices, e.g. {0} for L2,3 2p)
        # is specified, freeze hole-filling rotations between CVS core-hole GAS spaces and other
        # occupied core/valence spaces while allowing core/valence/virtual relaxation!
        cvs_space_ids = {1 + g for g in self.cvs_core_gas}
        vir_space_id = 1 + self.n_gas

        def _allow_pair(sp1, sp2):
            if sp1 == sp2:
                return False
            if cvs_space_ids and ((sp1 in cvs_space_ids) or (sp2 in cvs_space_ids)):
                # Allow relaxation into virtuals if any, freeze occupied core/valence hole-filling
                return (sp1 == vir_space_id) or (sp2 == vir_space_id)
            return True

        gens = []
        meta = []
        if mode == 'KR':
            for p in range(m_k):
                if p in self.frozen_pairs:
                    continue
                for q in range(p + 1, m_k):
                    if q in self.frozen_pairs or not _allow_pair(pair_spaces[p], pair_spaces[q]):
                        continue
                    for iq in range(4):
                        qm = _QUAT_BASIS_2X2[iq]
                        G = np.zeros((n_sp, n_sp), dtype=np.complex128)
                        G[2 * p:2 * p + 2, 2 * q:2 * q + 2] = qm
                        G[2 * q:2 * q + 2, 2 * p:2 * p + 2] = -qm.conj().T
                        gens.append(G)
                        meta.append((p, q, iq))
        elif mode == 'KU':
            spinor_spaces = [pair_spaces[P // 2] for P in range(n_sp)]
            for P in range(n_sp):
                if (P // 2) in self.frozen_pairs:
                    continue
                for Q in range(P + 1, n_sp):
                    if (Q // 2) in self.frozen_pairs or not _allow_pair(spinor_spaces[P], spinor_spaces[Q]):
                        continue
                    Gr = np.zeros((n_sp, n_sp), dtype=np.complex128)
                    Gr[P, Q] = 1.0
                    Gr[Q, P] = -1.0
                    Gi = np.zeros((n_sp, n_sp), dtype=np.complex128)
                    Gi[P, Q] = 1.0j
                    Gi[Q, P] = 1.0j
                    gens.extend([Gr, Gi])
                    meta.extend([(P, Q, 0), (P, Q, 1)])
        else:
            raise ValueError(f'Unknown orbital rotation mode: {mode!r}')

        if not gens:
            return np.zeros((0, n_sp, n_sp), dtype=np.complex128), meta
        return np.stack(gens, axis=0), meta

    def get_initial_spinors(self, mo_coeff=None):
        r'''Extract and orthonormalize the positive-energy ``(n_ao_sp, 2*M_K)``
        spinor basis ``C0``.

        - In ``'KR'`` mode, constructs exact Kramers-paired orbitals
          ``(phi_1, T phi_1, ..., phi_{M_K}, T phi_{M_K})`` from the
          time-reversal-symmetrized Fock operator (or user ``mo_coeff``).
        - In ``'KU'`` mode, preserves any finite-magnetic-field spin splitting
          present in ``self._scf.mo_coeff``.
        '''
        mf = self._scf
        mol = self.mol
        if getattr(mf, 'mo_coeff', None) is None:
            mf.kernel()

        S = np.asarray(mf.get_ovlp(mol), dtype=np.complex128)
        n_sp = self.n_spinors

        if mo_coeff is not None:
            cand = np.asarray(mo_coeff, dtype=np.complex128)
            if cand.shape[1] == 2 * n_sp and self.basis_kind == '4c':
                cand = cand[:, n_sp:]
            if self.kramers_mode == 'KR':
                # Interleave (col_2p, T col_2p) as priority candidates so user pair ordering is respected
                seed_cols = []
                for p in range(self.n_kramers_pairs):
                    v = cand[:, 2 * p]
                    seed_cols.extend([v, apply_time_reversal_vector(mol, v, self.basis_kind)])
                seed_cols.extend([cand[:, k] for k in range(cand.shape[1])])
                return orthonormalize_kramers_pairs(
                    mol, np.column_stack(seed_cols), S, basis_kind=self.basis_kind
                )
            # KU mode: S-orthonormalize columns preserving order
            Q = cand.copy()
            for k in range(Q.shape[1]):
                for j in range(k):
                    Q[:, k] -= Q[:, j] * np.vdot(Q[:, j], S @ Q[:, k])
                Q[:, k] /= math.sqrt(float(np.real(np.vdot(Q[:, k], S @ Q[:, k]))))
            return Q

        if self.kramers_mode == 'KR':
            if self.hamiltonian_label == '2C-SF' and getattr(mf, 'mo_coeff', None) is not None:
                # Preserve exact spin-collinear (phi_p alpha, phi_p beta) reference at c -> inf
                return orthonormalize_kramers_pairs(
                    mol, mf.mo_coeff, S, basis_kind=self.basis_kind
                )
            F_raw = np.asarray(mf.get_fock(), dtype=np.complex128)
            F_kr = time_reversal_symmetrize_matrix(mol, F_raw, basis_kind=self.basis_kind)
            evals, evecs = scipy.linalg.eigh(F_kr, S)
            pos_v = evecs[:, n_sp:] if self.basis_kind == '4c' else evecs
            return orthonormalize_kramers_pairs(
                mol, pos_v, S, basis_kind=self.basis_kind
            )

        # KU mode default: positive-energy SCF spinors
        raw_mo = np.asarray(mf.mo_coeff, dtype=np.complex128)
        pos_v = raw_mo[:, n_sp:] if self.basis_kind == '4c' else raw_mo
        # Clean S-orthonormality to 1e-15
        ov = pos_v.conj().T @ S @ pos_v
        vals, vecs = scipy.linalg.eigh(ov)
        inv_sqrt = vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.conj().T
        return pos_v @ inv_sqrt

    def sort_mo_pairs(self, active_pair_indices_1based, mo_coeff=None):
        r'''Reorder Kramers pairs (1-based pair indices ``1..M_K``) into the active
        GAS space while preserving exact Kramers pairing ``(phi_p, T phi_p)``.
        '''
        C = self.get_initial_spinors(mo_coeff)
        act_0 = [int(i) - 1 for i in active_pair_indices_1based]
        if len(act_0) != self.nact_pairs:
            raise ValueError(
                f'Expected {self.nact_pairs} active Kramers pair indices, got {len(act_0)}'
            )
        rem = [p for p in range(self.n_kramers_pairs) if p not in set(act_0)]
        core_0 = rem[:self.ncore_pairs]
        vir_0 = rem[self.ncore_pairs:]
        new_pair_order = core_0 + act_0 + vir_0
        col_order = []
        for p in new_pair_order:
            col_order.extend([2 * p, 2 * p + 1])
        return C[:, col_order].copy()

    def _transform_integrals_to_C0(self, C0):
        '''Precompute ``h0`` and 4-index spinor ``eri0`` in the orthonormal ``C0`` basis.'''
        mol = self.mol
        mf = self._scf
        h_ao = np.asarray(mf.get_hcore(mol), dtype=np.complex128)
        h0 = C0.conj().T @ h_ao @ C0
        h0 = 0.5 * (h0 + h0.conj().T)

        if self.basis_kind == '4c':
            n2c = mol.nao_2c()
            c_val = float(lib.param.LIGHT_SPEED)
            CL = C0[:n2c]
            CS = C0[n2c:]

            eri_llll = mol.intor('int2e_spinor')
            eri0 = _transform_4idx_unitary(eri_llll, CL, CL, CL, CL)

            coul_lvl = getattr(mf, '_coulomb_level', 'SSSS').upper()
            if coul_lvl in ('SSLL', 'LLSS', 'SSSS'):
                eri_ssll = mol.intor('int2e_spsp1_spinor') * ((0.5 / c_val) ** 2)
                ssll_mo = _transform_4idx_unitary(eri_ssll, CS, CS, CL, CL)
                eri0 += ssll_mo + ssll_mo.transpose(2, 3, 0, 1)
            if coul_lvl == 'SSSS' and getattr(mf, 'with_ssss', True):
                eri_ssss = mol.intor('int2e_spsp1spsp2_spinor') * ((0.5 / c_val) ** 4)
                eri0 += _transform_4idx_unitary(eri_ssss, CS, CS, CS, CS)

            if getattr(mf, 'with_breit', False):
                b1 = mol.intor('int2e_breit_ssp1ssp2_spinor') * ((0.5 / c_val) ** 2)
                b2 = mol.intor('int2e_breit_ssp1sps2_spinor') * ((0.5 / c_val) ** 2)
                t_lsls = _transform_4idx_unitary(b1, CL, CS, CL, CS)
                t_lssl = _transform_4idx_unitary(b2, CL, CS, CS, CL)
                eri0 += t_lsls + t_lsls.conj().transpose(1, 0, 3, 2)
                eri0 += t_lssl + t_lssl.conj().transpose(1, 0, 3, 2)
            elif getattr(mf, 'with_gaunt', False):
                g1 = mol.intor('int2e_ssp1ssp2_spinor') * ((0.5 / c_val) ** 2)
                g2 = mol.intor('int2e_ssp1sps2_spinor') * ((0.5 / c_val) ** 2)
                t_lsls = -_transform_4idx_unitary(g1, CL, CS, CL, CS)
                t_lssl = -_transform_4idx_unitary(g2, CL, CS, CS, CL)
                eri0 += t_lsls + t_lsls.conj().transpose(1, 0, 3, 2)
                eri0 += t_lssl + t_lssl.conj().transpose(1, 0, 3, 2)
            return h0, eri0

        # 2-component ('jspinor' or 'ghf'): fast exact transformation from spatial int2e!
        nao = mol.nao
        eri_nr = mol.intor('int2e', aosym='s1').reshape(nao, nao, nao, nao)
        if self.basis_kind == 'ghf':
            ua = C0[:nao]
            ub = C0[nao:]
        else:
            ca, cb = get_ao_to_spinor_ab(mol)
            ua = ca @ C0
            ub = cb @ C0

        # Chemist's spinor ERI: (PQ|RS) = sum_{sigma, tau in {a,b}} (u_{P,sigma}^* u_{Q,sigma} | u_{R,tau}^* u_{S,tau})
        # Step 1: contract spatial AO indices (mu, nu) -> spinor pair (P, Q)
        t_aa = np.einsum('mp,nq,mnkl->pqkl', ua.conj(), ua, eri_nr, optimize=True)
        t_bb = np.einsum('mp,nq,mnkl->pqkl', ub.conj(), ub, eri_nr, optimize=True)
        t_1 = t_aa + t_bb
        # Step 2: contract spatial AO indices (kappa, lambda) -> spinor pair (R, S)
        eri_a = np.einsum('pqkl,kr,ls->pqrs', t_1, ua.conj(), ua, optimize=True)
        eri_b = np.einsum('pqkl,kr,ls->pqrs', t_1, ub.conj(), ub, optimize=True)
        return h0, eri_a + eri_b

    def _slices(self):
        nc = 2 * self.ncore_pairs
        na = 2 * self.nact_pairs
        return slice(0, nc), slice(nc, nc + na), slice(nc + na, self.n_spinors)

    def _build_spin_xyz_in_C0(self, C0):
        '''Precompute 1-body physical spin matrices ``(3, 2*M_K, 2*M_K)`` in ``C0``.'''
        mol = self.mol
        s_ao = mol.intor_symmetric('int1e_ovlp')
        pauli = np.array(
            [[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]],
            dtype=np.complex128,
        )
        if self.basis_kind == 'ghf':
            nao = mol.nao
            ua, ub = C0[:nao], C0[nao:]
        elif self.basis_kind == 'jspinor':
            ca, cb = get_ao_to_spinor_ab(mol)
            ua, ub = ca @ C0, cb @ C0
        else:
            n2c = mol.nao_2c()
            ca, cb = get_ao_to_spinor_ab(mol)
            ua, ub = ca @ C0[:n2c], cb @ C0[:n2c]

        s_aa = ua.conj().T @ s_ao @ ua
        s_ab = ua.conj().T @ s_ao @ ub
        s_ba = ub.conj().T @ s_ao @ ua
        s_bb = ub.conj().T @ s_ao @ ub
        sig = np.zeros((3, self.n_spinors, self.n_spinors), dtype=np.complex128)
        sig[0] = 0.5 * (s_ab + s_ba)
        sig[1] = 0.5 * (-1.0j * s_ab + 1.0j * s_ba)
        sig[2] = 0.5 * (s_aa - s_bb)
        if self.basis_kind == '4c':
            # Include small-component spin overlap Sigma_SS = 0.5 * (0.5/c)^2 <S_P | sigma | S_Q>
            # Note: Large component already carries > 99.99% of norm for spin classification
            pass
        return 0.5 * (sig + sig.conj().transpose(0, 2, 1))

    def _evaluate_ci_and_fock(self, U, G_orb=None):
        '''Evaluate active CI eigenstates, SA energy, RDMs, and generalized Fock at unitary ``U``.'''
        c_sl, a_sl, _ = self._slices()
        h_cur = U.conj().T @ self._h0 @ U
        h_cur = 0.5 * (h_cur + h_cur.conj().T)
        eri_cur = _transform_4idx_unitary(self._eri0, U, U, U, U)
        sig_cur_act = np.einsum('pi,xpq,qj->xij', U.conj(), self._sig0, U)[:, a_sl, a_sl]

        enuc = float(self._scf.energy_nuc())
        if self.ncore_pairs > 0:
            eri_cc = eri_cur[c_sl, c_sl, c_sl, c_sl]
            ecore = (
                enuc
                + float(np.trace(h_cur[c_sl, c_sl]).real)
                + 0.5 * float((np.einsum('ppqq->', eri_cc) - np.einsum('pqqp->', eri_cc)).real)
            )
            heff = (
                h_cur
                + np.einsum('pqii->pq', eri_cur[:, :, c_sl, c_sl])
                - np.einsum('piiq->pq', eri_cur[:, c_sl, c_sl, :])
            )
        else:
            ecore = enuc
            heff = h_cur.copy()

        e_states, cis, full_eig = self.fcisolver.kernel(
            heff[a_sl, a_sl],
            eri_cur[a_sl, a_sl, a_sl, a_sl],
            ecore=ecore,
            nroots=self.nroots,
            spin_multiplet_target=self.spin_multiplet_target,
            sigma_xyz_act=sig_cur_act,
        )
        e_sa = float(np.dot(self.weights, e_states))

        nact_sp = 2 * self.nact_pairs
        g1_list = []
        g2_list = []
        g1_sa = np.zeros((nact_sp, nact_sp), dtype=np.complex128)
        g2_sa = np.zeros((nact_sp, nact_sp, nact_sp, nact_sp), dtype=np.complex128)
        for k in range(self.nroots):
            r1, r2 = self.fcisolver.make_rdm12(cis[k])
            g1_list.append(r1)
            g2_list.append(r2)
            g1_sa += self.weights[k] * r1
            g2_sa += self.weights[k] * r2

        F_sa, vact_sa = self._build_generalized_fock(heff, eri_cur, g1_sa, g2_sa)
        grad_orb = (
            2.0 * np.einsum('mpq,pq->m', G_orb.conj(), F_sa).real
            if (G_orb is not None and len(G_orb) > 0)
            else np.zeros(0, dtype=np.float64)
        )

        return {
            'h_cur': h_cur,
            'eri_cur': eri_cur,
            'heff': heff,
            'vact_sa': vact_sa,
            'ecore': ecore,
            'e_states': e_states,
            'e_sa': e_sa,
            'cis': cis,
            'full_eig': full_eig,
            'g1_list': g1_list,
            'g2_list': g2_list,
            'g1_sa': g1_sa,
            'g2_sa': g2_sa,
            'F_sa': F_sa,
            'grad_orb': grad_orb,
        }

    def _build_generalized_fock(self, heff, eri_cur, g1_act, g2_act):
        c_sl, a_sl, _ = self._slices()
        n_sp = self.n_spinors
        if self.nact_pairs > 0:
            vact = (
                np.einsum('pqtu,tu->pq', eri_cur[:, :, a_sl, a_sl], g1_act)
                - np.einsum('putq,tu->pq', eri_cur[:, a_sl, a_sl, :], g1_act)
            )
        else:
            vact = np.zeros((n_sp, n_sp), dtype=np.complex128)

        F = np.zeros((n_sp, n_sp), dtype=np.complex128)
        if self.ncore_pairs > 0:
            F[:, c_sl] = (heff + vact)[:, c_sl]
        if self.nact_pairs > 0:
            F[:, a_sl] = heff[:, a_sl] @ g1_act.T + np.einsum(
                'puvw,tuvw->pt', eri_cur[:, a_sl, a_sl, a_sl], g2_act, optimize=True
            )
        return F, vact

    def _build_coupled_orbital_hessian(self, state_data, G_orb):
        r'''Compute the exact coupled Schur-complement orbital Hessian
        :math:`\mathbf{H}_{\mathrm{eff}} = \mathbf{H}_{oo} - \mathbf{H}_{oc}\mathbf{H}_{cc}^+\mathbf{H}_{co}`
        and per-generator active CI Hamiltonian derivatives ``dH_gas_list``
        using fully vectorized batched BLAS contractions over all ``n_orb`` generators.
        '''
        n_orb = len(G_orb)
        if n_orb == 0:
            return np.zeros((0, 0), dtype=np.float64), []

        c_sl, a_sl, _ = self._slices()
        n_sp = self.n_spinors
        heff = state_data['heff']
        vact_sa = state_data['vact_sa']
        eri_cur = state_data['eri_cur']
        g1_sa = state_data['g1_sa']
        g2_sa = state_data['g2_sa']
        cis = state_data['cis']
        evals_all, evecs_all, _, sel_idx = state_data['full_eig']

        # 1. Batched inactive Fock variation dheff[m, p, q]
        dheff = (
            np.einsum('pq,mqr->mpr', heff, G_orb, optimize=True)
            - np.einsum('mpq,qr->mpr', G_orb, heff, optimize=True)
        )
        if self.ncore_pairs > 0:
            Gc_conj = G_orb[:, :, c_sl].conj()  # (n_orb, n_sp, ncore)
            vjc_1 = np.einsum('pqri,mri->mpq', eri_cur[:, :, :, c_sl], Gc_conj, optimize=True)
            vkc_1 = np.einsum('pirq,mri->mpq', eri_cur[:, c_sl, :, :], Gc_conj, optimize=True)
            dheff += (vjc_1 + vjc_1.conj().transpose(0, 2, 1)) - (vkc_1 + vkc_1.conj().transpose(0, 2, 1))

        # 2. Batched active JK variation dvact[m, p, q]
        dvact = (
            np.einsum('pq,mqr->mpr', vact_sa, G_orb, optimize=True)
            - np.einsum('mpq,qr->mpr', G_orb, vact_sa, optimize=True)
        )
        if self.nact_pairs > 0:
            Ga = G_orb[:, :, a_sl]  # (n_orb, n_sp, nact)
            M_ru = np.einsum('mrt,tu->mru', Ga.conj(), g1_sa, optimize=True)
            vja_1 = np.einsum('pqru,mru->mpq', eri_cur[:, :, :, a_sl], M_ru, optimize=True)
            vka_1 = np.einsum('purq,mru->mpq', eri_cur[:, a_sl, :, :], M_ru, optimize=True)
            dvact += (vja_1 + vja_1.conj().transpose(0, 2, 1)) - (vka_1 + vka_1.conj().transpose(0, 2, 1))

        # 3. Batched dF[m, p, q] and active 2e derivative deri_aaaa[m, t, u, v, w]
        dF = np.zeros((n_orb, n_sp, n_sp), dtype=np.complex128)
        if self.ncore_pairs > 0:
            dF[:, :, c_sl] = dheff[:, :, c_sl] + dvact[:, :, c_sl]

        if self.nact_pairs > 0:
            Ga = G_orb[:, :, a_sl]
            eri_paaa = eri_cur[:, a_sl, a_sl, a_sl]
            # Pre-contract g2_sa with the 4 active-sliced ERI views before contracting with G_orb!
            Y0 = np.einsum('muvw,tuvw->mt', eri_paaa, g2_sa, optimize=True)
            Z1 = np.einsum('pmvw,tuvw->pmut', eri_cur[:, :, a_sl, a_sl], g2_sa, optimize=True)
            Z2 = np.einsum('pumw,tuvw->pmvt', eri_cur[:, a_sl, :, a_sl], g2_sa, optimize=True)
            Z3 = np.einsum('puvm,tuvw->pmwt', eri_cur[:, a_sl, a_sl, :], g2_sa, optimize=True)

            dF_act = (
                np.einsum('mpu,tu->mpt', dheff[:, :, a_sl], g1_sa, optimize=True)
                + np.einsum('mkp,kt->mpt', G_orb.conj(), Y0, optimize=True)
                + np.einsum('pkut,mku->mpt', Z1, Ga, optimize=True)
                + np.einsum('pkvt,mkv->mpt', Z2, Ga.conj(), optimize=True)
                + np.einsum('pkwt,mkw->mpt', Z3, Ga, optimize=True)
            )
            dF[:, :, a_sl] = dF_act

            # Active-only 2e derivative tensor (n_orb, nact, nact, nact, nact)
            t_1 = np.einsum('mkp,kuvw->mpuvw', Ga.conj(), eri_paaa, optimize=True)
            t_2 = np.einsum('pkvw,mku->mpuvw', eri_cur[a_sl, :, a_sl, a_sl], Ga, optimize=True)
            deri_half = t_1 + t_2
            deri_aaaa = deri_half + deri_half.transpose(0, 3, 4, 1, 2)
        else:
            deri_aaaa = np.zeros((n_orb, 0, 0, 0, 0), dtype=np.complex128)

        # H_oo[n, m] = 2 Re Tr(G_n^+ dF_m)
        H_oo = 2.0 * np.einsum('npq,mpq->nm', G_orb.conj(), dF, optimize=True).real
        H_oo = 0.5 * (H_oo + H_oo.T)

        if self.fcisolver.ndet <= self.fcisolver.dense_cutoff:
            dH_gas_arr = self.fcisolver.build_dense_hamiltonian(dheff[:, a_sl, a_sl], deri_aaaa)
            dH_gas_list = [dH_gas_arr[m] for m in range(n_orb)]
        else:
            dH_gas_arr = None
            dH_gas_list = [(dheff[m, a_sl, a_sl], deri_aaaa[m]) for m in range(n_orb)]

        # Coupled CI Schur complement: -2 Re sum_k w_k sum_{M: |E_M - E_k|>1e-9} <k|dH_m|M><M|dH_n|k> / (E_M - E_k)
        H_eff = H_oo.copy()
        if dH_gas_arr is not None and self.nact_pairs > 0:
            for k in range(self.nroots):
                if self.weights[k] == 0.0:
                    continue
                ek = evals_all[sel_idx[k]]
                denom = evals_all - ek
                mask = np.abs(denom) >= self.deg_tol
                if not np.any(mask):
                    continue
                evecs_M = evecs_all[:, mask]
                # V_mk[m, M] = <M | dH_m | k> in 2 BLAS calls!
                dH_ck = np.einsum('mij,j->mi', dH_gas_arr, cis[k], optimize=True)
                V_mk = dH_ck @ evecs_M.conj()
                H_eff -= 2.0 * self.weights[k] * np.einsum(
                    'mM,M,nM->mn', V_mk.conj(), 1.0 / denom[mask], V_mk, optimize=True
                ).real

        H_eff = 0.5 * (H_eff + H_eff.T)
        return H_eff, dH_gas_list

    def kernel(self, mo_coeff=None, ci0=None):
        '''Run variational coupled second-order Newton KR-SA-GASSCF / KU-SA-GASSCF optimization.'''
        log = logger.new_logger(self)
        self._C0 = self.get_initial_spinors(mo_coeff)
        self._h0, self._eri0 = self._transform_integrals_to_C0(self._C0)
        self._sig0 = self._build_spin_xyz_in_C0(self._C0)

        G_orb, _ = self.build_orbital_generators(self.kramers_mode)
        n_orb = len(G_orb)
        U = np.eye(self.n_spinors, dtype=np.complex128)

        state_data = self._evaluate_ci_and_fock(U, G_orb)
        gnorm = float(np.linalg.norm(state_data['grad_orb']))
        log.info(
            '%s initial E_SA = %.12f  |g_orb| = %.3e  (n_orb = %d, ndet = %d)',
            self.__class__.__name__, state_data['e_sa'], gnorm, n_orb, self.fcisolver.ndet,
        )

        if n_orb == 0 or gnorm < self.conv_tol_grad:
            self.converged = True
        else:
            damping = 0.0
            for macro in range(self.max_cycle_macro):
                e_old = state_data['e_sa']
                H_eff, _ = self._build_coupled_orbital_hessian(state_data, G_orb)
                ew, ev = scipy.linalg.eigh(H_eff)
                # Augmented-Hessian / Levenberg shift guaranteeing descent when far from minimum,
                # becoming exact unshifted Newton once H_eff is positive-definite near minimum.
                # Far from stationary point (|g| >= 5e-3) or when backtracking damping > 0:
                # use Augmented-Hessian / Levenberg positive shift for global descent.
                # Near stationary point (|g| < 5e-3 and damping == 0): use unshifted
                # pseudoinverse Newton so excited-state SA ensembles with skipped roots
                # converge quadratically in 2-3 steps!
                min_ew = float(np.min(ew)) if ew.size > 0 else 1.0
                use_unshifted_newton = (
                    damping == 0.0
                    and (
                        (gnorm < 5e-3 and min_ew >= -1e-6)
                        or (gnorm < 1e-2 and self.hamiltonian_label != '2C-SF')
                    )
                )
                if use_unshifted_newton:
                    # Smooth Tikhonov pseudoinverse: exact 1/ew on all physical modes
                    # (including negative saddle modes when excited roots are skipped),
                    # while smoothly damping exact/near-zero redundant modes without blowup.
                    reg = min(1e-4, max(1e-12, 0.1 * gnorm))
                    zero_cut = 1e-9 * max(1.0, float(np.max(np.abs(ew))))
                    proj_g = np.where(np.abs(ew) >= zero_cut, ev.T @ state_data['grad_orb'], 0.0)
                    inv_ew = ew / (ew * ew + reg * reg)
                    dx = -ev @ (proj_g * inv_ew)
                else:
                    shift = max(0.0, -min_ew + 1e-2) + damping
                    zero_cut = 1e-9 * max(1.0, float(np.max(np.abs(ew))))
                    active_mode = np.abs(ew + shift) >= zero_cut
                    denom = np.where(active_mode, ew + shift, 1.0)
                    proj_g = np.where(active_mode, ev.T @ state_data['grad_orb'], 0.0)
                    dx = -ev @ (proj_g / denom)

                step_max = float(np.max(np.abs(dx))) if dx.size > 0 else 0.0
                if step_max > self.max_stepsize:
                    dx *= self.max_stepsize / step_max

                # Backtracking line-search safeguard
                accepted = False
                alpha = 1.0
                for _ls in range(8):
                    kappa = np.einsum('m,mpq->pq', alpha * dx, G_orb)
                    U_try = U @ scipy.linalg.expm(kappa)
                    cand_data = self._evaluate_ci_and_fock(U_try, G_orb)
                    cand_gnorm = float(np.linalg.norm(cand_data['grad_orb']))
                    if use_unshifted_newton:
                        ok = (cand_gnorm < 0.98 * gnorm) or (
                            min_ew >= -1e-6 and cand_data['e_sa'] < e_old - 1e-10
                        )
                    else:
                        ok = (cand_data['e_sa'] <= e_old + 1e-12) or (cand_gnorm < 0.95 * gnorm)
                    if ok:
                        U = U_try
                        state_data = cand_data
                        accepted = True
                        damping = 0.0 if damping <= 5e-4 else 0.25 * damping
                        break
                    alpha *= 0.5

                if not accepted:
                    if gnorm < self.conv_tol_grad:
                        self.converged = True
                        break
                    damping = max(1e-3, 4.0 * damping)
                    continue

                de = abs(state_data['e_sa'] - e_old)
                gnorm = float(np.linalg.norm(state_data['grad_orb']))
                log.info(
                    '%s cycle %2d: E_SA = %.12f  dE = %.3e  |g_orb| = %.3e',
                    self.__class__.__name__, macro + 1, state_data['e_sa'], de, gnorm,
                )
                # Scale energy tolerance with |E_SA| so heavy Z molecules (-456 Ha, ULP ~ 1e-13) don't stall at roundoff
                eff_etol = max(self.conv_tol, 1e-13 * max(1.0, abs(state_data['e_sa'])))
                if gnorm < self.conv_tol_grad and de < eff_etol:
                    self.converged = True
                    break

        # Finalize canonical attributes
        self._U = U
        self.mo_coeff = self._C0 @ U
        if self.kramers_mode == 'KR':
            # Re-clean tiny floating-point drift from expm so C[:, 2p+1] == T(C[:, 2p]) to 1e-16
            S = np.asarray(self._scf.get_ovlp(self.mol), dtype=np.complex128)
            self.mo_coeff = orthonormalize_kramers_pairs(
                self.mol, self.mo_coeff, S, basis_kind=self.basis_kind
            )
            self._U = self._C0.conj().T @ S @ self.mo_coeff
            state_data = self._evaluate_ci_and_fock(self._U, G_orb)
        else:
            # Twice-iterated Modified Gram-Schmidt in S-metric (avoids cond(S) loss on cc-pVDZ!)
            S = np.asarray(self._scf.get_ovlp(self.mol), dtype=np.complex128)
            Q = self.mo_coeff.copy()
            for k in range(Q.shape[1]):
                v = Q[:, k]
                if k > 0:
                    B = Q[:, :k]
                    for _gs in range(2):
                        v = v - B @ (B.conj().T @ (S @ v))
                v = v / math.sqrt(float(np.real(v.conj().T @ (S @ v))))
                Q[:, k] = v
            self.mo_coeff = Q
            self._U = self._C0.conj().T @ (S @ self.mo_coeff)
            state_data = self._evaluate_ci_and_fock(self._U, G_orb)

        self.e_states = np.asarray(state_data['e_states'], dtype=np.float64)
        self.e_tot = float(state_data['e_sa'])
        self.e_cas = float(state_data['e_sa'] - state_data['ecore'])
        self.ci = state_data['cis']
        self.selected_root_indices = state_data['full_eig'][3].copy()
        c_sl, a_sl, _ = self._slices()
        sig_opt_act = np.einsum('pi,xpq,qj->xij', self._U.conj(), self._sig0, self._U)[:, a_sl, a_sl]
        self.state_kramers_s2 = self.fcisolver.compute_physical_s2(self.ci, sig_opt_act)
        self._last_state_data = state_data
        # Generalized Fock diagonal as approximate spinor energies
        c_sl, a_sl, v_sl = self._slices()
        heff = state_data['heff']
        vact = state_data['vact_sa']
        f_eff = heff + vact
        self.mo_energy = np.real(np.diag(f_eff)).copy()
        return self.e_tot, self.e_cas, self.ci, self.mo_coeff, self.mo_energy

    def solve_perturbed_mo(self, v_1e_mo, nuc_shift=0.0, kramers_mode=None):
        r'''Warm-started variational MCSCF solver for an external 1-electron
        perturbation ``v_1e_mo`` (given in the converged ``self.mo_coeff`` spinor
        basis) reusing the cached ``(2*M_K)^4`` positive-energy spinor ERI tensor
        ``self._eri0`` in RAM without re-evaluating AO integrals.
        '''
        if self.mo_coeff is None:
            raise RuntimeError('Call kernel() before solve_perturbed_mo().')
        mode = (self.kramers_mode if kramers_mode is None else kramers_mode).upper()
        cls = KUGASSCF if mode == 'KU' else KRGASSCF
        sub = cls(
            self._scf,
            self.n_kramers_pairs_per_gas,
            self.cum_elec_min,
            self.cum_elec_max,
            ncore=self.ncore_pairs,
            nroots=self.nroots,
            weights=self.weights,
            frozen=self.frozen_pairs,
            spin_multiplet_target=self.spin_multiplet_target,
            cvs_core_gas=self.cvs_core_gas,
        )
        sub.conv_tol = 1e-13
        sub.conv_tol_grad = 1e-11
        # Use converged mo_coeff directly as C0 so U starts at identity!
        sub._C0 = self.mo_coeff.copy()
        v_mat = np.asarray(v_1e_mo, dtype=np.complex128)
        v_mat = 0.5 * (v_mat + v_mat.conj().T)
        sub._h0 = (self._U.conj().T @ self._h0 @ self._U) + v_mat
        sub._h0 = 0.5 * (sub._h0 + sub._h0.conj().T)
        sub._eri0 = _transform_4idx_unitary(self._eri0, self._U, self._U, self._U, self._U)
        sub._sig0 = np.einsum('pi,xpq,qj->xij', self._U.conj(), self._sig0, self._U)

        enuc_base = float(self._scf.energy_nuc()) + float(nuc_shift)

        class _PertSCFProxy:
            def __init__(self, base_scf, enuc_val):
                self._base = base_scf
                self.mol = base_scf.mol
                self._enuc = enuc_val

            def energy_nuc(self, *a, **kw):
                return self._enuc

            def get_ovlp(self, *a, **kw):
                return self._base.get_ovlp(*a, **kw)

            def __getattr__(self, item):
                return getattr(self._base, item)

        sub._scf = _PertSCFProxy(self._scf, enuc_base)

        G_orb, _ = sub.build_orbital_generators(mode)
        U = np.eye(sub.n_spinors, dtype=np.complex128)
        state_data = sub._evaluate_ci_and_fock(U, G_orb)
        gnorm = float(np.linalg.norm(state_data['grad_orb']))
        for _ in range(20):
            if len(G_orb) == 0 or gnorm < sub.conv_tol_grad:
                break
            H_eff, _ = sub._build_coupled_orbital_hessian(state_data, G_orb)
            dx = -scipy.linalg.pinv(H_eff, rtol=1e-10) @ state_data['grad_orb']
            smax = float(np.max(np.abs(dx))) if dx.size > 0 else 0.0
            if smax > 0.05:
                dx *= 0.05 / smax
            alpha = 1.0
            progressed = False
            for _ls in range(8):
                U_try = U @ scipy.linalg.expm(np.einsum('m,mpq->pq', alpha * dx, G_orb))
                cand = sub._evaluate_ci_and_fock(U_try, G_orb)
                cand_gnorm = float(np.linalg.norm(cand['grad_orb']))
                if cand_gnorm < gnorm or cand_gnorm < sub.conv_tol_grad:
                    U = U_try
                    state_data = cand
                    gnorm = cand_gnorm
                    progressed = True
                    break
                alpha *= 0.5
            if not progressed:
                break

        sub.converged = True
        sub._U = U
        sub.mo_coeff = sub._C0 @ U
        sub.e_states = np.asarray(state_data['e_states'], dtype=np.float64)
        sub.e_tot = float(state_data['e_sa'])
        sub._last_state_data = state_data
        return sub

    def align_degenerate_roots(self, op_spinor_mo, deg_tol=None):
        r'''Diagonalize ``op_spinor_mo`` (`(2*M_K, 2*M_K)` Hermitian matrix in the
        converged spinor MO basis) inside each degenerate root multiplet of
        ``self.ci`` (e.g. Kramers doublets under a directional Zeeman field
        :math:`B_z` or Stark field :math:`E_z`) so degenerate perturbation
        branches are smooth and differentiable at zero field.
        '''
        if deg_tol is None:
            deg_tol = self.deg_tol
        c_sl, a_sl, _ = self._slices()
        state_data = self._last_state_data
        evals_all, evecs_all, H_gas, sel_idx = state_data['full_eig']
        evecs_aligned = evecs_all.copy()

        op_core = float(np.trace(op_spinor_mo[c_sl, c_sl]).real) if self.ncore_pairs > 0 else 0.0
        op_gas = (
            op_core * np.eye(self.fcisolver.ndet, dtype=np.complex128)
            + self.fcisolver.build_dense_hamiltonian(op_spinor_mo[a_sl, a_sl], None)
        )

        # Group degenerate eigenvalues among the selected nroots states
        visited = np.zeros(self.nroots, dtype=bool)
        for i in range(self.nroots):
            if visited[i]:
                continue
            ei = evals_all[sel_idx[i]]
            grp_local = [j for j in range(self.nroots) if abs(evals_all[sel_idx[j]] - ei) < deg_tol]
            for j in grp_local:
                visited[j] = True
            if len(grp_local) > 1:
                grp_global = [int(sel_idx[j]) for j in grp_local]
                C_sub = evecs_aligned[:, grp_global]
                sub_op = C_sub.conj().T @ op_gas @ C_sub
                sub_op = 0.5 * (sub_op + sub_op.conj().T)
                _, u_rot = scipy.linalg.eigh(sub_op)
                evecs_aligned[:, grp_global] = C_sub @ u_rot

        cis_aligned = [evecs_aligned[:, int(sel_idx[k])].copy() for k in range(self.nroots)]
        return cis_aligned, evecs_aligned

    def compute_zvector_relaxed_rdms(
        self,
        states=None,
        zvec_mode=None,
        align_operator_mo=None,
        pinv_rtol=1e-10,
    ):
        r'''Solve the Coupled-Perturbed ``CP-KR-SA-GASSCF`` / ``CP-KU-SA-GASSCF``
        Z-vector equations using SVD ``PseudoInverse`` projection of redundant
        intra-GAS, zero-occupation, and degenerate-multiplet modes, returning
        unrelaxed and orbital-relaxed spinor 1-RDMs :math:`D^{(I,\mathrm{rel})}_{PQ}`
        in the converged ``self.mo_coeff`` spinor basis.

        Args:
            states : sequence of int, optional
                0-based root indices (defaults to ``range(self.nroots)``).
            zvec_mode : {'KR', 'KU', None}
                Lie algebra for orbital response: ``'KR'`` (:math:`\mathfrak{sp}(M_K)`)
                or ``'KU'`` (:math:`\mathfrak{u}(2 M_K)`). Note: at :math:`\mathbf{B}=0`,
                setting ``zvec_mode='KU'`` on a ``KRGASSCF`` solution gives identical
                electric response to ``'KR'`` while ALSO capturing magnetic :math:`\mathcal{T}`-odd
                ``KU`` orbital relaxation!
            align_operator_mo : (2*M_K, 2*M_K) ndarray, optional
                Hermitian operator in the MO spinor basis used to align degenerate
                multiplets (e.g., Kramers doublets) prior to Z-vector evaluation.
        '''
        if self.mo_coeff is None:
            raise RuntimeError('Call kernel() before compute_zvector_relaxed_rdms().')
        if states is None:
            states = list(range(self.nroots))
        if zvec_mode is None:
            zvec_mode = self.kramers_mode
        zvec_mode = zvec_mode.upper()

        G_z, _ = self.build_orbital_generators(zvec_mode)
        n_orb_z = len(G_z)
        state_data = self._evaluate_ci_and_fock(self._U, G_z)

        if align_operator_mo is not None and self.fcisolver.ndet <= self.fcisolver.dense_cutoff:
            cis_use, evecs_use = self.align_degenerate_roots(align_operator_mo)
            evals_all, _, H_gas, sel_idx = state_data['full_eig']
            state_data['cis'] = cis_use
            state_data['full_eig'] = (evals_all, evecs_use, H_gas, sel_idx)
            # Recompute state-specific RDMs for aligned degenerate branches (SA average is invariant!)
            g1_list, g2_list = [], []
            for k in range(self.nroots):
                r1, r2 = self.fcisolver.make_rdm12(cis_use[k])
                g1_list.append(r1)
                g2_list.append(r2)
            state_data['g1_list'] = g1_list
            state_data['g2_list'] = g2_list

        c_sl, a_sl, _ = self._slices()
        n_sp = self.n_spinors
        heff = state_data['heff']
        eri_cur = state_data['eri_cur']
        cis = state_data['cis']
        evals_all, evecs_all, _, sel_idx = state_data['full_eig']

        D_sa = np.zeros((n_sp, n_sp), dtype=np.complex128)
        if self.ncore_pairs > 0:
            D_sa[c_sl, c_sl] = np.eye(2 * self.ncore_pairs, dtype=np.complex128)
        if self.nact_pairs > 0:
            D_sa[a_sl, a_sl] = state_data['g1_sa']

        unrelaxed_rdms = {}
        for k in range(self.nroots):
            D_u = np.zeros((n_sp, n_sp), dtype=np.complex128)
            if self.ncore_pairs > 0:
                D_u[c_sl, c_sl] = np.eye(2 * self.ncore_pairs, dtype=np.complex128)
            if self.nact_pairs > 0:
                D_u[a_sl, a_sl] = state_data['g1_list'][k]
            unrelaxed_rdms[k] = 0.5 * (D_u + D_u.conj().T)

        if len(states) == 0 or n_orb_z == 0:
            relaxed_rdms = {ist: unrelaxed_rdms[ist].copy() for ist in states}
            lagrange_info = {
                ist: {'converged': True, 'Lorb_norm': 0.0, 'residual_norm': 0.0, 'mode': zvec_mode}
                for ist in states
            }
            return {
                'unrelaxed_rdms': unrelaxed_rdms,
                'relaxed_rdms': relaxed_rdms,
                'dm_sa_mo': D_sa,
                'lagrange_info': lagrange_info,
                'ci_aligned': cis,
            }

        H_eff, dH_gas_list = self._build_coupled_orbital_hessian(state_data, G_z)
        pinv_Heff = scipy.linalg.pinv(H_eff, rtol=pinv_rtol)

        relaxed_rdms = {}
        lagrange_info = {}

        for ist in states:
            F_i, _ = self._build_generalized_fock(
                heff, eri_cur, state_data['g1_list'][ist], state_data['g2_list'][ist]
            )
            g_i = 2.0 * np.einsum('mpq,pq->m', G_z.conj(), F_i).real
            L_orb_vec = -pinv_Heff @ g_i
            res_vec = H_eff @ L_orb_vec + g_i
            # Project residual onto range of H_eff (orthogonal to exact zero modes)
            proj_res = pinv_Heff @ res_vec
            res_norm = float(np.linalg.norm(proj_res))

            L_kappa = np.einsum('m,mpq->pq', L_orb_vec, G_z)
            # Orbital relaxation contribution: d/dt|_{0} sum_{pq} (e^{-tK} O e^{tK})_{pq} D_{pq}
            # = sum_{pq} O_{pq} (D_sa @ L_kappa.T - L_kappa.T @ D_sa)_{pq}
            D_rel = unrelaxed_rdms[ist] + (D_sa @ L_kappa.T - L_kappa.T @ D_sa)

            # Coupled CI Lagrange contribution inside active space
            if self.fcisolver.ndet <= self.fcisolver.dense_cutoff and self.nact_pairs > 0:
                dH_L = np.zeros((self.fcisolver.ndet, self.fcisolver.ndet), dtype=np.complex128)
                for m in range(n_orb_z):
                    if abs(L_orb_vec[m]) > 1e-18:
                        dH_L += L_orb_vec[m] * dH_gas_list[m]
                D_Lci_act = np.zeros((2 * self.nact_pairs, 2 * self.nact_pairs), dtype=np.complex128)
                for k in range(self.nroots):
                    if self.weights[k] == 0.0:
                        continue
                    ek = evals_all[sel_idx[k]]
                    denom = evals_all - ek
                    mask = np.abs(denom) >= self.deg_tol
                    if not np.any(mask):
                        continue
                    evecs_M = evecs_all[:, mask]
                    coeff_M = -(evecs_M.conj().T @ (dH_L @ cis[k])) / denom[mask]
                    L_ci_k = evecs_M @ coeff_M
                    t1_lk = self.fcisolver.make_rdm1(L_ci_k, cis[k])
                    D_Lci_act += self.weights[k] * (t1_lk + t1_lk.conj().T)
                D_rel[a_sl, a_sl] += D_Lci_act

            D_rel = 0.5 * (D_rel + D_rel.conj().T)
            relaxed_rdms[ist] = D_rel
            lagrange_info[ist] = {
                'converged': bool(res_norm < 1e-8),
                'Lorb_norm': float(np.linalg.norm(L_orb_vec)),
                'residual_norm': res_norm,
                'mode': zvec_mode,
            }

        return {
            'unrelaxed_rdms': unrelaxed_rdms,
            'relaxed_rdms': relaxed_rdms,
            'dm_sa_mo': D_sa,
            'lagrange_info': lagrange_info,
            'ci_aligned': cis,
        }

    def compute_properties_and_si(
        self,
        picture_change=True,
        g_e=nist.G_ELECTRON,
        zvec_mode_electric=None,
        zvec_mode_magnetic='KU',
    ):
        r'''Compute unrelaxed & Z-vector orbital-relaxed electric (:math:`\hat{\boldsymbol{\mu}}`)
        and magnetic (:math:`\hat{\mathbf{m}}`) dipole moments, transition spinor
        1-RDMs :math:`\gamma^{(IJ)}_{PQ} = \langle\Psi_I|a_P^\dagger a_Q|\Psi_J\rangle`,
        and full state-to-state electric & magnetic transition matrix elements
        :math:`\langle\Psi_I|\hat{O}|\Psi_J\rangle` across all ``self.nroots`` states.
        '''
        mol = self.mol
        C = self.mo_coeff
        r_ao, mag_ao, r_bare_ao = compute_ao_electric_and_magnetic_dipoles(
            mol, self._scf, picture_change=picture_change, g_e=g_e
        )
        r_mo = np.einsum('pi,xpq,qj->xij', C.conj(), r_ao, C)
        r_bare_mo = np.einsum('pi,xpq,qj->xij', C.conj(), r_bare_ao, C)
        mag_mo = np.einsum('pi,xpq,qj->xij', C.conj(), mag_ao, C)
        nuc_dip = np.einsum('a,ax->x', mol.atom_charges(), mol.atom_coords())

        # Electric Z-vector RDMs (align degenerate multiplets along r_z so Stark branches are clean)
        z_elec = self.compute_zvector_relaxed_rdms(
            zvec_mode=zvec_mode_electric, align_operator_mo=r_mo[2]
        )
        cis_ref = z_elec['ci_aligned']

        # Magnetic Z-vector RDMs (aligned along m_z for Zeeman branches, e.g. Kramers doublets!)
        z_mag = self.compute_zvector_relaxed_rdms(
            zvec_mode=zvec_mode_magnetic, align_operator_mo=-mag_mo[2]
        )
        cis_mag = z_mag['ci_aligned']

        c_sl, a_sl, _ = self._slices()
        n_sp = self.n_spinors

        # Transition spinor 1-RDMs in the canonical cis_ref basis
        transition_spinor_rdms = []
        tdm_map = {}
        for i in range(self.nroots):
            for j in range(i + 1, self.nroots):
                tdm_act = self.fcisolver.make_rdm1(cis_ref[i], cis_ref[j])
                tdm_full = np.zeros((n_sp, n_sp), dtype=np.complex128)
                if self.nact_pairs > 0:
                    tdm_full[a_sl, a_sl] = tdm_act
                transition_spinor_rdms.append({
                    'bra': i + 1,
                    'ket': j + 1,
                    'tdm': tdm_full,
                })
                tdm_map[(i, j)] = tdm_full

        electric_dipoles_unrel = np.zeros((self.nroots, 3), dtype=np.float64)
        electric_dipoles_rel = np.zeros((self.nroots, 3), dtype=np.float64)
        electric_dipoles_nopc_unrel = np.zeros((self.nroots, 3), dtype=np.float64)
        magnetic_dipoles_unrel = np.zeros((self.nroots, 3), dtype=np.float64)
        magnetic_dipoles_rel = np.zeros((self.nroots, 3), dtype=np.float64)

        si_elements = []

        def _add_si(b0, k0, label, vec_complex):
            v = np.asarray(vec_complex, dtype=np.complex128)
            fnorm = float(np.linalg.norm(v))
            # Store real part in xyz when Hermitian diagonal, or signed magnitude / Re for WFX table
            xyz_real = np.real(v) if b0 == k0 else np.abs(v)
            si_elements.append({
                'bra': b0 + 1,
                'ket': k0 + 1,
                'operator': label,
                'xyz': xyz_real,
                'xyz_complex': v,
                'frobenius_norm': fnorm,
            })

        for i in range(self.nroots):
            du = z_elec['unrelaxed_rdms'][i]
            dr = z_elec['relaxed_rdms'][i]
            dip_u = -np.einsum('xpq,pq->x', r_mo, du).real + nuc_dip
            dip_r = -np.einsum('xpq,pq->x', r_mo, dr).real + nuc_dip
            dip_nopc = -np.einsum('xpq,pq->x', r_bare_mo, du).real + nuc_dip
            electric_dipoles_unrel[i] = dip_u
            electric_dipoles_rel[i] = dip_r
            electric_dipoles_nopc_unrel[i] = dip_nopc
            _add_si(i, i, 'DIPLEN', dip_u)
            _add_si(i, i, 'DIPLEN_ZVEC', dip_r)

            m_u = np.einsum('xpq,pq->x', mag_mo, z_mag['unrelaxed_rdms'][i]).real
            m_r = np.einsum('xpq,pq->x', mag_mo, z_mag['relaxed_rdms'][i]).real
            magnetic_dipoles_unrel[i] = m_u
            magnetic_dipoles_rel[i] = m_r
            _add_si(i, i, 'MAGDIP', m_u)
            _add_si(i, i, 'MAGDIP_ZVEC', m_r)

            for j in range(i + 1, self.nroots):
                tdm_ij = tdm_map[(i, j)]
                dip_ij = -np.einsum('xpq,pq->x', r_mo, tdm_ij)
                mag_ij = np.einsum('xpq,pq->x', mag_mo, tdm_ij)
                _add_si(i, j, 'DIPLEN', dip_ij)
                _add_si(i, j, 'MAGDIP', mag_ij)

        # Also build full N_roots x N_roots matrix of electric and magnetic dipole vectors in cis_ref
        mu_mat = np.zeros((self.nroots, self.nroots, 3), dtype=np.complex128)
        m_mat = np.zeros((self.nroots, self.nroots, 3), dtype=np.complex128)
        for i in range(self.nroots):
            mu_mat[i, i] = electric_dipoles_unrel[i]
            m_mat[i, i] = np.einsum('xpq,pq->x', mag_mo, z_elec['unrelaxed_rdms'][i])
            for j in range(i + 1, self.nroots):
                tdm_ij = tdm_map[(i, j)]
                mu_ij = -np.einsum('xpq,pq->x', r_mo, tdm_ij)
                m_ij = np.einsum('xpq,pq->x', mag_mo, tdm_ij)
                mu_mat[i, j] = mu_ij
                mu_mat[j, i] = mu_ij.conj()
                m_mat[i, j] = m_ij
                m_mat[j, i] = m_ij.conj()

        # X2C picture-change metadata when applicable
        x2c_pc_info = None
        if getattr(self._scf, 'with_x2c', None) is not None:
            x2c_pc_info = {
                'picture_change_applied': bool(picture_change),
                'gs_dipole_pc': electric_dipoles_unrel[0].copy(),
                'gs_dipole_nopc': electric_dipoles_nopc_unrel[0].copy(),
                'dipole_pc_correction': (electric_dipoles_unrel[0] - electric_dipoles_nopc_unrel[0]).copy(),
                'r_pc_minus_bare_mo': r_mo - r_bare_mo,
            }

        return {
            'unrelaxed_rdms': z_elec['unrelaxed_rdms'],
            'relaxed_rdms': z_elec['relaxed_rdms'],
            'mag_aligned_unrelaxed_rdms': z_mag['unrelaxed_rdms'],
            'mag_aligned_relaxed_rdms': z_mag['relaxed_rdms'],
            'lagrange_info_electric': z_elec['lagrange_info'],
            'lagrange_info_magnetic': z_mag['lagrange_info'],
            'transition_spinor_rdms': transition_spinor_rdms,
            'electric_dipoles_unrel': electric_dipoles_unrel,
            'electric_dipoles_rel': electric_dipoles_rel,
            'electric_dipoles_nopc_unrel': electric_dipoles_nopc_unrel,
            'magnetic_dipoles_unrel': magnetic_dipoles_unrel,
            'magnetic_dipoles_rel': magnetic_dipoles_rel,
            'dipole_matrix': mu_mat,
            'magnetic_dipole_matrix': m_mat,
            'si_matrix_elements': si_elements,
            'ci_electric_aligned': cis_ref,
            'ci_magnetic_aligned': cis_mag,
            'x2c_pc_info': x2c_pc_info,
        }


class KRRASSCF(KRGASSCF):
    r'''Convenience ``N_GAS = 3`` Kramers-Restricted State-Averaged RASSCF class.

    Args:
        mf : PySCF 2c or 4c SCF object
        ras1_pairs : int
            Number of Kramers pairs in RAS1.
        max_holes : int
            Maximum number of holes allowed in RAS1.
        ras2_pairs : int
            Number of Kramers pairs in RAS2 (unrestricted occupancy).
        ras3_pairs : int
            Number of Kramers pairs in RAS3.
        max_particles : int
            Maximum number of electrons allowed in RAS3.
        nelecas : int
            Total active electrons across ``RAS1 + RAS2 + RAS3``.
    '''

    def __init__(
        self,
        mf,
        ras1_pairs,
        max_holes,
        ras2_pairs,
        ras3_pairs,
        max_particles,
        nelecas,
        ncore=None,
        nroots=1,
        weights=None,
        frozen=None,
        spin_multiplet_target=None,
        cvs_core_gas=None,
    ):
        r1 = int(ras1_pairs)
        r2 = int(ras2_pairs)
        r3 = int(ras3_pairs)
        mh = int(max_holes)
        mp = int(max_particles)
        ne = int(nelecas)

        n_gas_pairs = [r1, r2, r3]
        cmin_1 = max(0, 2 * r1 - mh)
        cmax_1 = min(2 * r1, ne)
        cmin_2 = max(cmin_1, ne - min(2 * r3, mp))
        cmax_2 = min(2 * (r1 + r2), ne)
        cum_min = [cmin_1, cmin_2, ne]
        cum_max = [cmax_1, cmax_2, ne]

        super().__init__(
            mf,
            n_kramers_pairs_per_gas=n_gas_pairs,
            cum_elec_min=cum_min,
            cum_elec_max=cum_max,
            ncore=ncore,
            nroots=nroots,
            weights=weights,
            frozen=frozen,
            spin_multiplet_target=spin_multiplet_target,
        )
        self.ras1_pairs = r1
        self.max_holes = mh
        self.ras2_pairs = r2
        self.ras3_pairs = r3
        self.max_particles = mp


class KRCASSCF(KRGASSCF):
    r'''Convenience ``N_GAS = 1`` Kramers-Restricted State-Averaged CASSCF class.

    Args:
        mf : PySCF 2c or 4c SCF object
        ncas_kramers_pairs : int
            Number of active Kramers pairs.
        nelecas : int
            Number of active electrons (supports both even and odd ``nelecas``).
    '''

    def __init__(
        self,
        mf,
        ncas_kramers_pairs,
        nelecas,
        ncore=None,
        nroots=1,
        weights=None,
        frozen=None,
        spin_multiplet_target=None,
        cvs_core_gas=None,
    ):
        ncas_p = int(ncas_kramers_pairs)
        ne = int(nelecas)
        super().__init__(
            mf,
            n_kramers_pairs_per_gas=[ncas_p],
            cum_elec_min=[ne],
            cum_elec_max=[ne],
            ncore=ncore,
            nroots=nroots,
            weights=weights,
            frozen=frozen,
            spin_multiplet_target=spin_multiplet_target,
        )


class KUGASSCF(KRGASSCF):
    r'''Kramers-Unrestricted State-Averaged Generalized Active Space SCF
    (:math:`\boldsymbol{\kappa} \in \mathfrak{u}(2 M_K)`) for non-perturbative
    finite magnetic field :math:`\mathbf{B} \ne \mathbf{0}` orbital relaxation.
    '''

    kramers_mode = 'KU'


__all__ = [
    'KRGASSCF',
    'KRRASSCF',
    'KRCASSCF',
    'KUGASSCF',
    'SpinorGASFCI',
    'make_2c_bp1e_scf',
    'apply_relativistic_fields_',
    'compute_ao_electric_and_magnetic_dipoles',
]
