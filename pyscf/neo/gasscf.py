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
Multicomponent Generalized Active Space Self-Consistent Field
(NEOGASSCF / CNEOGASSCF) with optional state averaging and quantum nuclear
expectation-position constraints.
'''

from functools import reduce
from itertools import product
import numpy as np
import scipy.linalg
import scipy.optimize

from pyscf import ao2mo, lib, neo, scf
from pyscf.fci import cistring
from pyscf.lib import logger


MAX_GAS_SPACES = 8


def _sorted_species_keys(components):
    '''Return sorted quantum nuclear keys (``n{i}``) followed by ``'p'`` if present.'''
    n_keys = sorted((k for k in components if k.startswith('n')), key=lambda k: int(k[1:]))
    if 'p' in components:
        n_keys.append('p')
    return n_keys


def _unpack_nelec_e(nelecas_e, spin=0):
    if isinstance(nelecas_e, (tuple, list, np.ndarray)):
        if len(nelecas_e) != 2:
            raise ValueError(f'nelecas_e tuple must have length 2, got {nelecas_e}')
        return int(nelecas_e[0]), int(nelecas_e[1])
    ne = int(nelecas_e)
    nb = (ne - int(spin)) // 2
    na = ne - nb
    if na + nb != ne or nb < 0 or na < 0:
        raise ValueError(f'Incompatible nelecas_e={nelecas_e} and spin={spin}')
    return na, nb


def _parse_gas_spaces(ncas, gas_spaces, label='component'):
    '''Normalize a GAS subspace partition into a tuple of positive orbital counts.'''
    if gas_spaces is None:
        return (int(ncas),) if ncas > 0 else ()
    counts = tuple(int(x) for x in gas_spaces)
    if not (1 <= len(counts) <= MAX_GAS_SPACES):
        raise ValueError(f'{label} supports 1..{MAX_GAS_SPACES} GAS subspaces, got {len(counts)}')
    if any(x <= 0 for x in counts):
        raise ValueError(f'{label} GAS orbital counts must be positive, got {counts}')
    if sum(counts) != int(ncas):
        raise ValueError(f'{label} sum(gas_spaces)={sum(counts)} != ncas={ncas}')
    return counts


def _parse_gas_constraints(gas_spaces, gas_nelec, total_particles, label='component'):
    '''Normalize GAS occupancy rules into cumulative ``(min_cum, max_cum)`` pairs.

    Accepted formats for ``gas_nelec``:
      - ``None``: unrestricted within total particle count.
      - Sequence of ``K`` ints summing to ``total_particles``: exact count per GAS space.
      - Sequence of ``K`` pairs ``(min_cum, max_cum)``: cumulative bounds up through space ``k``.
      - Dict ``{'min': [...], 'max': [...]}`` (or ``min_cum``/``max_cum``).
    '''
    k_gas = len(gas_spaces)
    if k_gas == 0:
        return ()
    total = int(total_particles)
    if gas_nelec is None:
        cum_max = []
        running = 0
        for g in gas_spaces:
            running += 2 * g if label == 'e' else g
            cum_max.append(min(total, running))
        return tuple((0 if k < k_gas - 1 else total, cum_max[k]) for k in range(k_gas))

    if isinstance(gas_nelec, dict):
        mins = gas_nelec.get('min_cum', gas_nelec.get('min'))
        maxs = gas_nelec.get('max_cum', gas_nelec.get('max'))
        if mins is None or maxs is None or len(mins) != k_gas or len(maxs) != k_gas:
            raise ValueError(f'Invalid dict gas_nelec for {label}: {gas_nelec}')
        bounds = tuple((int(lo), int(hi)) for lo, hi in zip(mins, maxs))
    elif all(isinstance(x, (int, np.integer)) for x in gas_nelec):
        if len(gas_nelec) != k_gas:
            raise ValueError(f'{label} gas_nelec length {len(gas_nelec)} != {k_gas}')
        if sum(int(x) for x in gas_nelec) != total:
            raise ValueError(f'{label} sum(gas_nelec)={sum(gas_nelec)} != {total}')
        acc = 0
        bounds_list = []
        for x in gas_nelec:
            acc += int(x)
            bounds_list.append((acc, acc))
        bounds = tuple(bounds_list)
    else:
        if len(gas_nelec) != k_gas:
            raise ValueError(f'{label} gas_nelec length {len(gas_nelec)} != {k_gas}')
        bounds = tuple((int(pair[0]), int(pair[1])) for pair in gas_nelec)

    for idx, (lo, hi) in enumerate(bounds):
        if lo < 0 or lo > hi:
            raise ValueError(f'{label} invalid GAS bound at index {idx}: {(lo, hi)}')
    if bounds[-1] != (total, total):
        raise ValueError(
            f'{label} final cumulative GAS bound must equal ({total}, {total}), got {bounds[-1]}'
        )
    return bounds


def _build_gas_slices(gas_spaces):
    slices = []
    offset = 0
    for g in gas_spaces:
        slices.append(slice(offset, offset + g))
        offset += g
    return tuple(slices)


def _gen_single_spin_sector_strings(gas_spaces, occ_tuple):
    '''Generate sorted bitmask strings for a single spin/species occupation tuple.'''
    per_block = []
    offset = 0
    for g_orb, m_occ in zip(gas_spaces, occ_tuple):
        if m_occ < 0 or m_occ > g_orb:
            return []
        orbs = list(range(offset, offset + g_orb))
        # gen_occslst returns lists of orbital indices
        occs = cistring.gen_occslst(orbs, int(m_occ))
        masks = [sum(1 << p for p in occ) for occ in occs]
        per_block.append(masks)
        offset += g_orb
    out = []
    for combo in product(*per_block):
        m = 0
        for part in combo:
            m |= part
        out.append(m)
    out.sort()
    return out


def _single_excitation_sign_and_target(mask, p, q):
    '''Apply fermion creation ``a^dagger_p`` and annihilation ``a_q`` to bitmask ``mask``.

    Returns ``(new_mask, sign)`` or ``None`` if annihilated.
    Bit ``k`` corresponds to orbital ``k``; canonical ordering puts lower indices
    to the left: ``|k0, k1, ...> = a^dagger_{k0} a^dagger_{k1} ... |0>``.
    '''
    if p == q:
        return (mask, 1) if (mask >> q) & 1 else None
    if not ((mask >> q) & 1):
        return None
    if (mask >> p) & 1:
        return None
    low, high = (p, q) if p < q else (q, p)
    between_mask = ((1 << high) - 1) ^ ((1 << (low + 1)) - 1)
    n_between = (mask & between_mask).bit_count()
    sign = -1 if (n_between & 1) else 1
    new_mask = (mask ^ (1 << q)) | (1 << p)
    return new_mask, sign


def _build_gas_electronic_determinants(ncas_e, nelecas_e, gas_spaces_e, cum_bounds_e):
    '''Build valid electronic determinants ``(mask_a, mask_b)`` under GAS bounds.

    Returns ``(masks_a, masks_b, det_pairs, a_exc, b_exc)`` where:
      - ``det_pairs`` has shape ``(n_det_e, 2)`` of indices into ``masks_a, masks_b``
      - ``a_exc[(p, q)]`` = ``(src_det_idx, dst_det_idx, signs)`` for ``E^a_{pq}``
      - ``b_exc[(p, q)]`` = ``(src_det_idx, dst_det_idx, signs)`` for ``E^b_{pq}``
    '''
    na, nb = nelecas_e
    k_gas = len(gas_spaces_e)
    if k_gas == 0:
        return [0], [0], np.zeros((1, 2), dtype=np.int64), {}, {}

    # Enumerate valid per-GAS occupation tuples for alpha and beta individually
    def _enum_tuples(n_tot):
        tuples = []
        def _rec(idx, rem, acc):
            if idx == k_gas:
                if rem == 0:
                    tuples.append(tuple(acc))
                return
            max_here = min(gas_spaces_e[idx], rem)
            for m in range(max_here + 1):
                acc.append(m)
                _rec(idx + 1, rem - m, acc)
                acc.pop()
        _rec(0, n_tot, [])
        return tuples

    a_tuples = _enum_tuples(na)
    b_tuples = _enum_tuples(nb)

    valid_a_tuples = set()
    valid_b_tuples = set()
    valid_sector_pairs = []
    for ta in a_tuples:
        for tb in b_tuples:
            ok = True
            cum = 0
            for idx in range(k_gas):
                cum += ta[idx] + tb[idx]
                lo, hi = cum_bounds_e[idx]
                if cum < lo or cum > hi:
                    ok = False
                    break
            if ok:
                valid_a_tuples.add(ta)
                valid_b_tuples.add(tb)
                valid_sector_pairs.append((ta, tb))

    if not valid_sector_pairs:
        raise ValueError(
            f'Empty electronic GAS determinant space for nelecas_e={nelecas_e}, '
            f'gas_spaces_e={gas_spaces_e}, bounds={cum_bounds_e}'
        )

    a_by_tuple = {ta: _gen_single_spin_sector_strings(gas_spaces_e, ta) for ta in sorted(valid_a_tuples)}
    b_by_tuple = {tb: _gen_single_spin_sector_strings(gas_spaces_e, tb) for tb in sorted(valid_b_tuples)}

    all_a = sorted({m for lst in a_by_tuple.values() for m in lst})
    all_b = sorted({m for lst in b_by_tuple.values() for m in lst})
    a_idx_map = {m: i for i, m in enumerate(all_a)}
    b_idx_map = {m: i for i, m in enumerate(all_b)}

    det_list = []
    for ta, tb in valid_sector_pairs:
        for ma in a_by_tuple[ta]:
            ia = a_idx_map[ma]
            for mb in b_by_tuple[tb]:
                det_list.append((ia, b_idx_map[mb]))
    det_list.sort()
    det_map = {pair: idx for idx, pair in enumerate(det_list)}

    def _build_spin_exc(is_alpha):
        exc = {}
        masks_spin = all_a if is_alpha else all_b
        idx_map_spin = a_idx_map if is_alpha else b_idx_map
        for p in range(ncas_e):
            for q in range(ncas_e):
                # Map spin mask -> (dst_spin_idx, sign)
                trans = {}
                for s_idx, m in enumerate(masks_spin):
                    res = _single_excitation_sign_and_target(m, p, q)
                    if res is not None:
                        m2, sgn = res
                        d_idx = idx_map_spin.get(m2)
                        if d_idx is not None:
                            trans[s_idx] = (d_idx, sgn)
                srcs = []
                dsts = []
                sgns = []
                for det_idx, (ia, ib) in enumerate(det_list):
                    s_key = ia if is_alpha else ib
                    tr = trans.get(s_key)
                    if tr is None:
                        continue
                    d_spin, sgn = tr
                    pair2 = (d_spin, ib) if is_alpha else (ia, d_spin)
                    dst_det = det_map.get(pair2)
                    if dst_det is not None:
                        srcs.append(det_idx)
                        dsts.append(dst_det)
                        sgns.append(float(sgn))
                if srcs:
                    exc[(p, q)] = (
                        np.asarray(srcs, dtype=np.int64),
                        np.asarray(dsts, dtype=np.int64),
                        np.asarray(sgns, dtype=np.float64),
                    )
        return exc

    return (
        all_a,
        all_b,
        np.asarray(det_list, dtype=np.int64),
        _build_spin_exc(True),
        _build_spin_exc(False),
    )


def _build_gas_species_strings(ncas_s, n_part, gas_spaces_s, cum_bounds_s):
    '''Build valid bitmasks and sparse ``E^{(s)}_{ab}`` tables for one quantum species.'''
    k_gas = len(gas_spaces_s)
    if k_gas == 0:
        return [0], {}

    valid_tuples = []
    def _rec(idx, rem, cum_so_far, acc):
        if idx == k_gas:
            if rem == 0:
                valid_tuples.append(tuple(acc))
            return
        lo, hi = cum_bounds_s[idx]
        max_here = min(gas_spaces_s[idx], rem)
        for m in range(max_here + 1):
            new_cum = cum_so_far + m
            if lo <= new_cum <= hi:
                acc.append(m)
                _rec(idx + 1, rem - m, new_cum, acc)
                acc.pop()
    _rec(0, int(n_part), 0, [])

    masks = []
    for tup in valid_tuples:
        masks.extend(_gen_single_spin_sector_strings(gas_spaces_s, tup))
    masks = sorted(set(masks))
    if not masks:
        raise ValueError(
            f'Empty species GAS space: ncas={ncas_s}, n_part={n_part}, '
            f'gas={gas_spaces_s}, bounds={cum_bounds_s}'
        )
    idx_map = {m: i for i, m in enumerate(masks)}
    exc = {}
    for p in range(ncas_s):
        for q in range(ncas_s):
            srcs, dsts, sgns = [], [], []
            for i_src, m in enumerate(masks):
                res = _single_excitation_sign_and_target(m, p, q)
                if res is None:
                    continue
                m2, sgn = res
                i_dst = idx_map.get(m2)
                if i_dst is not None:
                    srcs.append(i_src)
                    dsts.append(i_dst)
                    sgns.append(float(sgn))
            if srcs:
                exc[(p, q)] = (
                    np.asarray(srcs, dtype=np.int64),
                    np.asarray(dsts, dtype=np.int64),
                    np.asarray(sgns, dtype=np.float64),
                )
    return masks, exc


class _NEOGASCISolver(lib.StreamObject):
    '''Active-space multicomponent GAS-CI solver with optional expectation constraints.'''

    def __init__(self, mc):
        self.mc = mc
        self.nroots = int(mc.nroots)
        self.conv_tol = 1e-11
        self.max_cycle = 250
        self.max_space = 24
        self.lindep = 1e-14
        self.verbose = mc.verbose

        # Populated on setup_space / kernel
        self.ncas_e = mc.ncas_e
        self.nelecas_e = mc.nelecas_e
        self.gas_spaces_e = mc.gas_spaces_e
        self.gas_bounds_e = mc.gas_bounds_e

        self.sp_keys = list(mc.sp_keys)
        self.ncas_sp = dict(mc.ncas_sp)
        self.npart_sp = dict(mc.npart_sp)
        self.gas_spaces_sp = dict(mc.gas_spaces_sp)
        self.gas_bounds_sp = dict(mc.gas_bounds_sp)

        self.masks_a, self.masks_b, self.det_pairs_e, self.exc_ea, self.exc_eb = (
            _build_gas_electronic_determinants(
                self.ncas_e, self.nelecas_e, self.gas_spaces_e, self.gas_bounds_e
            )
        )
        self.n_det_e = int(self.det_pairs_e.shape[0])
        self.masks_sp = {}
        self.exc_sp = {}
        self.ci_shape = [self.n_det_e]
        for key in self.sp_keys:
            m_list, exc = _build_gas_species_strings(
                self.ncas_sp[key], self.npart_sp[key],
                self.gas_spaces_sp[key], self.gas_bounds_sp[key],
            )
            self.masks_sp[key] = m_list
            self.exc_sp[key] = exc
            self.ci_shape.append(len(m_list))
        self.ci_shape = tuple(self.ci_shape)
        self.ci_size = int(np.prod(self.ci_shape))

        # Precompute diagonal orbital occupation bitmasks per determinant axis
        self._occ_e_a = np.zeros((self.n_det_e, self.ncas_e), dtype=np.float64)
        self._occ_e_b = np.zeros((self.n_det_e, self.ncas_e), dtype=np.float64)
        for d_idx, (ia, ib) in enumerate(self.det_pairs_e):
            ma = self.masks_a[ia]
            mb = self.masks_b[ib]
            for p in range(self.ncas_e):
                if (ma >> p) & 1:
                    self._occ_e_a[d_idx, p] = 1.0
                if (mb >> p) & 1:
                    self._occ_e_b[d_idx, p] = 1.0

        self._occ_sp = {}
        for key in self.sp_keys:
            n_m = len(self.masks_sp[key])
            n_o = self.ncas_sp[key]
            arr = np.zeros((n_m, n_o), dtype=np.float64)
            for idx, m in enumerate(self.masks_sp[key]):
                for p in range(n_o):
                    if (m >> p) & 1:
                        arr[idx, p] = 1.0
            self._occ_sp[key] = arr

    def _apply_exc(self, c_tensor, axis, exc_table, p, q):
        '''Return ``E_{pq} |C>`` along ``axis`` as an array of ``self.ci_shape``.'''
        out = np.zeros_like(c_tensor)
        tr = exc_table.get((p, q))
        if tr is None:
            return out
        srcs, dsts, sgns = tr
        if p == q:
            idx = [slice(None)] * c_tensor.ndim
            idx[axis] = srcs
            shape_b = [1] * c_tensor.ndim
            shape_b[axis] = srcs.size
            out[tuple(idx)] = c_tensor[tuple(idx)] * sgns.reshape(shape_b)
            return out
        # Gather-scatter along axis (handles general many-to-many GAS transitions cleanly)
        src_view = np.take(c_tensor, srcs, axis=axis)
        shape_b = [1] * c_tensor.ndim
        shape_b[axis] = sgns.size
        src_view = src_view * sgns.reshape(shape_b)
        np.add.at(out, tuple(dsts if ax == axis else slice(None) for ax in range(c_tensor.ndim)), src_view)
        return out

    def _compute_t1_tensor(self, c_tensor, axis, exc_table, n_orb):
        t1 = np.zeros((n_orb, n_orb) + self.ci_shape, dtype=np.float64)
        for p in range(n_orb):
            for q in range(n_orb):
                if (p, q) in exc_table:
                    t1[p, q] = self._apply_exc(c_tensor, axis, exc_table, p, q)
        return t1

    def make_hdiag(self, h1e, g2ee, h1_sp, g2_en, g2_nn):
        '''Exact diagonal of the multicomponent GAS Hamiltonian in determinant basis.'''
        hdiag = np.zeros(self.ci_shape, dtype=np.float64)
        j_ee = np.einsum('pprr->pr', g2ee)
        k_ee = np.einsum('prrp->pr', g2ee)
        if self.ncas_e > 0:
            h1d_e = np.diag(h1e)
            occ_tot = self._occ_e_a + self._occ_e_b
            e1 = occ_tot @ h1d_e
            e2_aa = 0.5 * np.einsum('dp,pr,dr->d', self._occ_e_a, j_ee - k_ee, self._occ_e_a)
            e2_bb = 0.5 * np.einsum('dp,pr,dr->d', self._occ_e_b, j_ee - k_ee, self._occ_e_b)
            e2_ab = np.einsum('dp,pr,dr->d', self._occ_e_a, j_ee, self._occ_e_b)
            e_diag = e1 + e2_aa + e2_bb + e2_ab
            hdiag += e_diag.reshape((-1,) + (1,) * len(self.sp_keys))

        for k_idx, key in enumerate(self.sp_keys):
            ax = k_idx + 1
            shape_b = [1] * len(self.ci_shape)
            shape_b[ax] = len(self.masks_sp[key])
            e_s = self._occ_sp[key] @ np.diag(h1_sp[key])
            hdiag += e_s.reshape(shape_b)

            if self.ncas_e > 0:
                j_en = np.einsum('ppaa->pa', g2_en[key])
                e_en = np.einsum('dp,pa,na->dn', occ_tot, j_en, self._occ_sp[key])
                shape_en = [1] * len(self.ci_shape)
                shape_en[0] = self.n_det_e
                shape_en[ax] = len(self.masks_sp[key])
                hdiag += e_en.reshape(shape_en)

        for i in range(len(self.sp_keys)):
            k1 = self.sp_keys[i]
            for j in range(i):
                k2 = self.sp_keys[j]
                g_pair = g2_nn.get((k2, k1))
                if g_pair is None:
                    continue
                j_nn = np.einsum('aacc->ac', g_pair)
                e_nn = np.einsum('ma,ac,nc->mn', self._occ_sp[k2], j_nn, self._occ_sp[k1])
                shape_nn = [1] * len(self.ci_shape)
                shape_nn[j + 1] = len(self.masks_sp[k2])
                shape_nn[i + 1] = len(self.masks_sp[k1])
                hdiag += e_nn.reshape(shape_nn)

        return hdiag.reshape(-1)

    def contract_h(self, c_vec, h1e, g2ee, h1_sp, g2_en, g2_nn):
        '''Apply active multicomponent GAS Hamiltonian ``H |C>``.'''
        c_ten = np.asarray(c_vec, dtype=np.float64).reshape(self.ci_shape)
        out = np.zeros_like(c_ten)
        t1_a = self._compute_t1_tensor(c_ten, 0, self.exc_ea, self.ncas_e)
        t1_b = self._compute_t1_tensor(c_ten, 0, self.exc_eb, self.ncas_e)
        t1_e = t1_a + t1_b  # (ncas_e, ncas_e, *ci_shape)

        # Electronic 1-body + 2-body (H1_eff absorbs -0.5 * sum_r (pr|rq))
        if self.ncas_e > 0:
            h1e_eff = h1e - 0.5 * np.einsum('prrq->pq', g2ee)
            out += np.einsum('pq,pq...->...', h1e_eff, t1_e)
            # 0.5 * sum_{pqrs} (pq|rs) E_{pq} (E_{rs} |C>)
            v_e = np.einsum('pqrs,rs...->pq...', g2ee, t1_e)
            v_a = 0.5 * v_e
            for (p, q), (srcs, dsts, sgns) in self.exc_ea.items():
                sh = (-1,) + (1,) * (out.ndim - 1)
                np.add.at(out, dsts, v_a[p, q, srcs] * sgns.reshape(sh))
            for (p, q), (srcs, dsts, sgns) in self.exc_eb.items():
                sh = (-1,) + (1,) * (out.ndim - 1)
                np.add.at(out, dsts, v_a[p, q, srcs] * sgns.reshape(sh))

        t1_sp = {}
        for k_idx, key in enumerate(self.sp_keys):
            ax = k_idx + 1
            n_o = self.ncas_sp[key]
            t1_s = self._compute_t1_tensor(c_ten, ax, self.exc_sp[key], n_o)
            t1_sp[key] = t1_s
            out += np.einsum('ab,ab...->...', h1_sp[key], t1_s)

            # Electron-nucleus 2-body: sum_{pqab} g2_en[p,q,a,b] E^{(e)}_{pq} E^{(s)}_{ab} |C>
            if self.ncas_e > 0:
                w_en = np.einsum('pqab,pq...->ab...', g2_en[key], t1_e)
                for (a, b), (srcs, dsts, sgns) in self.exc_sp[key].items():
                    slice_src = np.take(w_en[a, b], srcs, axis=ax)
                    sh = [1] * slice_src.ndim
                    sh[ax] = sgns.size
                    np.add.at(
                        out,
                        tuple(dsts if ii == ax else slice(None) for ii in range(out.ndim)),
                        slice_src * sgns.reshape(sh),
                    )

        for i in range(len(self.sp_keys)):
            k1 = self.sp_keys[i]
            ax1 = i + 1
            for j in range(i):
                k2 = self.sp_keys[j]
                g_pair = g2_nn.get((k2, k1))
                if g_pair is None:
                    continue
                w_nn = np.einsum('abcd,ab...->cd...', g_pair, t1_sp[k2])
                for (c, d), (srcs, dsts, sgns) in self.exc_sp[k1].items():
                    slice_src = np.take(w_nn[c, d], srcs, axis=ax1)
                    sh = [1] * slice_src.ndim
                    sh[ax1] = sgns.size
                    np.add.at(
                        out,
                        tuple(dsts if ii == ax1 else slice(None) for ii in range(out.ndim)),
                        slice_src * sgns.reshape(sh),
                    )

        return out.reshape(-1)

    def _solve_fixed_f(self, h1e, g2ee, h1_sp_base, g2_en, g2_nn, r1_sp, f_vec, ci0=None):
        h1_sp_eff = {}
        f_idx = 0
        for key in self.sp_keys:
            h_eff = h1_sp_base[key].copy()
            r_mat = r1_sp.get(key)
            if r_mat is not None:
                h_eff = h_eff + np.einsum('x,xab->ab', f_vec[f_idx:f_idx + 3], r_mat)
                f_idx += 3
            h1_sp_eff[key] = h_eff

        hdiag = self.make_hdiag(h1e, g2ee, h1_sp_eff, g2_en, g2_nn)
        nroots = self.nroots

        if self.ci_size <= 256:
            h_full = np.empty((self.ci_size, self.ci_size), dtype=np.float64)
            eye = np.eye(self.ci_size, dtype=np.float64)
            for col in range(self.ci_size):
                h_full[:, col] = self.contract_h(eye[col], h1e, g2ee, h1_sp_eff, g2_en, g2_nn)
            h_full = 0.5 * (h_full + h_full.T)
            evals, evecs = scipy.linalg.eigh(h_full)
            e_out = np.asarray(evals[:nroots], dtype=np.float64)
            c_out = [np.asarray(evecs[:, k], dtype=np.float64) for k in range(nroots)]
            return e_out, c_out

        if ci0 is None:
            addrs = np.argpartition(hdiag, min(nroots - 1, self.ci_size - 1))[:nroots]
            ci0 = []
            for addr in addrs:
                v0 = np.zeros(self.ci_size, dtype=np.float64)
                v0[addr] = 1.0
                ci0.append(v0)

        def hop(xs):
            return [self.contract_h(x, h1e, g2ee, h1_sp_eff, g2_en, g2_nn) for x in xs]

        precond = lambda x, e, *args: x / np.where(np.abs(hdiag - e) > 1e-4, hdiag - e, 1e-4)
        _, e_out, c_out = lib.davidson1(
            hop, ci0, precond,
            tol=self.conv_tol, lindep=self.lindep,
            max_cycle=self.max_cycle, max_space=self.max_space,
            nroots=nroots, verbose=self.verbose,
        )
        if not isinstance(c_out, (list, tuple)):
            c_out = [c_out]
        return np.atleast_1d(np.real(e_out)), [np.asarray(c, dtype=np.float64) for c in c_out]

    def kernel(self, h1e, g2ee, h1_sp, g2_en, g2_nn, ecore=0.0,
               r1_sp=None, f0=None, weights=None, ci0=None):
        '''Solve active GAS-CI (with optional state-averaged CNEO constraints).'''
        nroots = self.nroots
        w_arr = np.ones(nroots, dtype=np.float64) / nroots if weights is None else np.asarray(weights, dtype=np.float64)
        w_arr = w_arr / np.sum(w_arr)

        constrained_keys = [k for k in self.sp_keys if r1_sp and r1_sp.get(k) is not None]
        if not constrained_keys:
            f_zero = np.zeros(0, dtype=np.float64)
            e_eff, ci_list = self._solve_fixed_f(h1e, g2ee, h1_sp, g2_en, g2_nn, {}, f_zero, ci0=ci0)
            return e_eff + float(ecore), ci_list, f_zero

        if f0 is None:
            f_init = np.zeros(3 * len(constrained_keys), dtype=np.float64)
        else:
            f_init = np.asarray(f0, dtype=np.float64).reshape(-1).copy()

        cache = {'ci': ci0, 'e_eff': None}

        def _residual(f_vec):
            e_eff, ci_list = self._solve_fixed_f(
                h1e, g2ee, h1_sp, g2_en, g2_nn, r1_sp, f_vec, ci0=cache['ci'],
            )
            cache['ci'] = ci_list
            cache['e_eff'] = e_eff
            res = []
            for k_idx, key in enumerate(constrained_keys):
                r_mat = r1_sp[key]
                dm1_sa = np.zeros((self.ncas_sp[key], self.ncas_sp[key]), dtype=np.float64)
                for wt, cvec in zip(w_arr, ci_list):
                    dm1_sa += wt * self.make_rdm1_sp(cvec, key)
                res.extend(np.einsum('xab,ab->x', r_mat, dm1_sa))
            return np.asarray(res, dtype=np.float64)

        bounds_lo = [x - 10.0 * abs(x) if abs(x) >= 0.1 else -1.0 for x in f_init]
        bounds_hi = [x + 10.0 * abs(x) if abs(x) >= 0.1 else 1.0 for x in f_init]
        opt = scipy.optimize.least_squares(
            _residual, f_init, bounds=(bounds_lo, bounds_hi), gtol=1e-11, ftol=1e-12, xtol=1e-12,
        )
        f_opt = np.asarray(opt.x, dtype=np.float64)
        e_eff, ci_list = self._solve_fixed_f(h1e, g2ee, h1_sp, g2_en, g2_nn, r1_sp, f_opt, ci0=cache['ci'])

        # Report true physical Hamiltonian expectation energy E_I = <Psi_I | H_0 | Psi_I>
        e_phys = np.empty(nroots, dtype=np.float64)
        for st_idx, cvec in enumerate(ci_list):
            hc0 = self.contract_h(cvec, h1e, g2ee, h1_sp, g2_en, g2_nn)
            e_phys[st_idx] = float(np.dot(cvec, hc0) + ecore)
        return e_phys, ci_list, f_opt

    def make_rdm1_e(self, fcivec):
        c_ten = np.asarray(fcivec, dtype=np.float64).reshape(self.ci_shape)
        rdm1 = np.zeros((self.ncas_e, self.ncas_e), dtype=np.float64)
        sh = (-1,) + (1,) * (c_ten.ndim - 1)
        for (p, q), (srcs, dsts, sgns) in self.exc_ea.items():
            rdm1[p, q] += float(np.sum(c_ten[dsts] * c_ten[srcs] * sgns.reshape(sh)))
        for (p, q), (srcs, dsts, sgns) in self.exc_eb.items():
            rdm1[p, q] += float(np.sum(c_ten[dsts] * c_ten[srcs] * sgns.reshape(sh)))
        return 0.5 * (rdm1 + rdm1.T)

    def make_rdm1_sp(self, fcivec, key):
        c_ten = np.asarray(fcivec, dtype=np.float64).reshape(self.ci_shape)
        ax = self.sp_keys.index(key) + 1
        n_o = self.ncas_sp[key]
        rdm1 = np.zeros((n_o, n_o), dtype=np.float64)
        for (a, b), (srcs, dsts, sgns) in self.exc_sp[key].items():
            c_dst = np.take(c_ten, dsts, axis=ax)
            c_src = np.take(c_ten, srcs, axis=ax)
            sh = [1] * c_dst.ndim
            sh[ax] = sgns.size
            rdm1[a, b] = float(np.sum(c_dst * c_src * sgns.reshape(sh)))
        return 0.5 * (rdm1 + rdm1.T)

    def make_rdm2_e(self, fcivec):
        '''Electronic active 2-RDM in chemist notation ``<E_{pq} E_{rs}> - delta_{qr} <E_{ps}>``.'''
        c_ten = np.asarray(fcivec, dtype=np.float64).reshape(self.ci_shape)
        t1_e = self._compute_t1_tensor(c_ten, 0, self.exc_ea, self.ncas_e) + self._compute_t1_tensor(
            c_ten, 0, self.exc_eb, self.ncas_e
        )
        t1_flat = t1_e.reshape(self.ncas_e, self.ncas_e, -1)
        e_pq_rs = np.einsum('pqz,rsz->pqrs', t1_flat, t1_flat, optimize=True)
        rdm1 = self.make_rdm1_e(fcivec)
        eye = np.eye(self.ncas_e, dtype=np.float64)
        return e_pq_rs - np.einsum('qr,ps->pqrs', eye, rdm1)

    def make_rdm2_en(self, fcivec, key):
        '''Electron-species active 2-RDM ``Gamma^{(2,es)}_{pqab} = <E^{(e)}_{pq} E^{(s)}_{ab}>``.'''
        c_ten = np.asarray(fcivec, dtype=np.float64).reshape(self.ci_shape)
        t1_e = self._compute_t1_tensor(c_ten, 0, self.exc_ea, self.ncas_e) + self._compute_t1_tensor(
            c_ten, 0, self.exc_eb, self.ncas_e
        )
        ax = self.sp_keys.index(key) + 1
        t1_s = self._compute_t1_tensor(c_ten, ax, self.exc_sp[key], self.ncas_sp[key])
        te_flat = t1_e.reshape(self.ncas_e, self.ncas_e, -1)
        ts_flat = t1_s.reshape(self.ncas_sp[key], self.ncas_sp[key], -1)
        return np.einsum('pqz,abz->pqab', te_flat, ts_flat, optimize=True)

    def make_rdm2_nn(self, fcivec, key1, key2):
        '''Species-species active 2-RDM ``Gamma^{(2,s1 s2)}_{abcd} = <E^{(1)}_{ab} E^{(2)}_{cd}>``.'''
        c_ten = np.asarray(fcivec, dtype=np.float64).reshape(self.ci_shape)
        ax1 = self.sp_keys.index(key1) + 1
        ax2 = self.sp_keys.index(key2) + 1
        t1_1 = self._compute_t1_tensor(c_ten, ax1, self.exc_sp[key1], self.ncas_sp[key1])
        t1_2 = self._compute_t1_tensor(c_ten, ax2, self.exc_sp[key2], self.ncas_sp[key2])
        return np.einsum(
            'abz,cdz->abcd',
            t1_1.reshape(self.ncas_sp[key1], self.ncas_sp[key1], -1),
            t1_2.reshape(self.ncas_sp[key2], self.ncas_sp[key2], -1),
            optimize=True,
        )


def _orthonormalize_mo(mo_coeff, ovlp):
    s_mo = mo_coeff.T @ ovlp @ mo_coeff
    eigval, eigvec = scipy.linalg.eigh(0.5 * (s_mo + s_mo.T))
    keep = eigval > 1e-12
    inv_sqrt = (eigvec[:, keep] / np.sqrt(eigval[keep])) @ eigvec[:, keep].T
    return mo_coeff @ inv_sqrt


def _nonredundant_pairs(subspaces):
    '''Return ``(p_list, q_list)`` with ``p > q`` belonging to distinct subspaces.'''
    p_idx = []
    q_idx = []
    labels = []
    for sp_id, sl in enumerate(subspaces):
        if isinstance(sl, slice):
            idxs = range(*sl.indices(10**6))
        else:
            idxs = sl
        for orb in idxs:
            labels.append((orb, sp_id))
    labels.sort(key=lambda x: x[0])
    n = len(labels)
    for p in range(n):
        orb_p, sp_p = labels[p]
        for q in range(p):
            orb_q, sp_q = labels[q]
            if sp_p != sp_q:
                p_idx.append(orb_p)
                q_idx.append(orb_q)
    return np.asarray(p_idx, dtype=np.int64), np.asarray(q_idx, dtype=np.int64)


class NEOGASSCF(lib.StreamObject):
    '''Multicomponent State-Averaged Generalized Active Space SCF (NEO-SA-GASSCF).

    Simultaneously optimizes electronic (``N_GAS_e = 1..8``) and quantum nuclear /
    positronic (``N_GAS_n = 1..8``) orbitals coupled to the active multicomponent
    GAS-CI wavefunctions. Supports arbitrary ``.state_average_(weights)`` ensembles
    and optional CNEO nuclear position expectation constraints ``<r_alpha> = R_alpha``.
    '''

    def __init__(
        self,
        mf,
        ncas_e,
        nelecas_e,
        ncore_e=None,
        gas_spaces_e=None,
        gas_nelec_e=None,
        nuc_spaces=None,
        nuc_core=None,
        nuc_gas_spaces=None,
        nuc_gas_nelec=None,
        cneo=None,
        state_weights=None,
        nroots=1,
    ):
        if isinstance(mf, neo.Mole):
            mol = mf
            is_c = bool(cneo)
            mf_obj = neo.CDFT(mol, xc='HF') if is_c else neo.HF(mol)
        else:
            mf_obj = mf
            mol = mf.mol
            is_c = isinstance(mf_obj, neo.CDFT) if cneo is None else bool(cneo)

        self._scf = mf_obj
        self.mol = mol
        self.stdout = mf_obj.stdout
        self.verbose = mf_obj.verbose
        self.max_memory = getattr(mf_obj, 'max_memory', 4000)
        self.cneo = is_c

        e_mol = mol.components['e']
        self.ncas_e = int(ncas_e)
        self.nelecas_e = _unpack_nelec_e(nelecas_e, spin=e_mol.spin)
        n_act_e = sum(self.nelecas_e)
        if ncore_e is None:
            if (e_mol.nelectron - n_act_e) % 2 != 0:
                raise ValueError(
                    f'Cannot infer integer core orbitals from nelec={e_mol.nelectron}, nelecas_e={self.nelecas_e}'
                )
            ncore_e = (e_mol.nelectron - n_act_e) // 2
        self.ncore_e = int(ncore_e)
        if self.ncore_e < 0 or self.ncore_e + self.ncas_e > e_mol.nao_nr():
            raise ValueError('Electronic (ncore_e + ncas_e) exceeds electronic basis dimension')

        self.gas_spaces_e = _parse_gas_spaces(self.ncas_e, gas_spaces_e, label='e')
        self.gas_bounds_e = _parse_gas_constraints(
            self.gas_spaces_e, gas_nelec_e, n_act_e, label='e'
        )

        self.sp_keys = _sorted_species_keys(mol.components)
        self.ncas_sp = {}
        self.ncore_sp = {}
        self.npart_sp = {}
        self.gas_spaces_sp = {}
        self.gas_bounds_sp = {}

        for key in self.sp_keys:
            comp_mol = mol.components[key]
            nmo_s = int(comp_mol.nao_nr())
            nc_s = 0 if nuc_core is None else (
                int(nuc_core[key]) if isinstance(nuc_core, dict) else int(nuc_core)
            )
            if nuc_spaces is None:
                na_s = nmo_s - nc_s
            elif isinstance(nuc_spaces, dict):
                na_s = int(nuc_spaces.get(key, nmo_s - nc_s))
            else:
                na_s = int(nuc_spaces)
            if nc_s < 0 or nc_s + na_s > nmo_s:
                raise ValueError(f'Species {key}: core+cas ({nc_s}+{na_s}) > nao ({nmo_s})')

            if key.startswith('n'):
                npart_tot = int(getattr(comp_mol, 'nnuc', 1))
            else:
                npart_tot = int(comp_mol.nelectron)
            npart_act = npart_tot - nc_s
            if npart_act < 0 or npart_act > na_s:
                raise ValueError(f'Species {key}: active particles {npart_act} incompatible with ncas={na_s}')

            gs_spec = nuc_gas_spaces.get(key) if isinstance(nuc_gas_spaces, dict) else nuc_gas_spaces
            gn_spec = nuc_gas_nelec.get(key) if isinstance(nuc_gas_nelec, dict) else nuc_gas_nelec

            self.ncore_sp[key] = nc_s
            self.ncas_sp[key] = na_s
            self.npart_sp[key] = npart_act
            self.gas_spaces_sp[key] = _parse_gas_spaces(na_s, gs_spec, label=key)
            self.gas_bounds_sp[key] = _parse_gas_constraints(
                self.gas_spaces_sp[key], gn_spec, npart_act, label=key
            )

        if state_weights is not None:
            w = np.asarray(state_weights, dtype=np.float64)
            self.weights = w / np.sum(w)
            self.nroots = int(w.size)
        else:
            self.nroots = int(nroots)
            self.weights = np.ones(self.nroots, dtype=np.float64) / self.nroots

        self.max_cycle_macro = 60
        self.max_cycle_micro = 12
        self.conv_tol = 1e-8
        self.conv_tol_grad = 1e-4

        # CNEO nuclear position constraints (only active when self.cneo is True)
        self.f = np.zeros((mol.natm, 3), dtype=np.float64)
        self.target_positions = {}
        self.int1e_r_ao = {}
        self._init_cneo_constraints()

        # Results
        self.converged = False
        self.e_tot = None
        self.e_states = None
        self.mo_coeff = None
        self.ci = None
        self.fcisolver = _NEOGASCISolver(self)

    def _init_cneo_constraints(self):
        self.target_positions = {}
        self.int1e_r_ao = {}
        if not self.cneo:
            return
        if hasattr(self._scf, 'f') and getattr(self._scf, 'f', None) is not None:
            self.f = np.asarray(self._scf.f, dtype=np.float64).copy()
        for key in self.sp_keys:
            if not key.startswith('n'):
                continue
            comp_mol = self.mol.components[key]
            r_ref = np.asarray(comp_mol.atom_coord(comp_mol.atom_index), dtype=np.float64)
            self.target_positions[key] = r_ref
            s1 = np.asarray(comp_mol.intor_symmetric('int1e_ovlp'), dtype=np.float64)
            r_ao = np.asarray(comp_mol.intor_symmetric('int1e_r', comp=3), dtype=np.float64)
            self.int1e_r_ao[key] = np.asarray([r_ao[x] - r_ref[x] * s1 for x in range(3)], dtype=np.float64)

    def state_average_(self, weights):
        '''Configure state-averaged weights ``weights`` in-place.'''
        w = np.asarray(weights, dtype=np.float64)
        if w.ndim != 1 or w.size == 0 or np.any(w < 0.0) or np.sum(w) <= 0.0:
            raise ValueError(f'Invalid state-average weights: {weights}')
        self.weights = w / np.sum(w)
        self.nroots = int(w.size)
        self.fcisolver.nroots = self.nroots
        return self

    def _initial_mo_coeff(self, mo_coeff=None):
        if mo_coeff is not None:
            out = {}
            for key in ['e'] + self.sp_keys:
                s_ao = np.asarray(self.mol.components[key].intor_symmetric('int1e_ovlp'), dtype=np.float64)
                c = np.asarray(mo_coeff[key], dtype=np.float64)
                if c.ndim == 3:
                    c = c[0]
                out[key] = _orthonormalize_mo(c, s_ao)
            return out

        if getattr(self._scf, 'mo_coeff', None) is None:
            self._scf.kernel()
        out = {}
        e_mol = self.mol.components['e']
        s_e = np.asarray(e_mol.intor_symmetric('int1e_ovlp'), dtype=np.float64)
        c_e = np.asarray(self._scf.mo_coeff['e'], dtype=np.float64)
        if c_e.ndim == 3:
            c_e = c_e[0]
        out['e'] = _orthonormalize_mo(c_e, s_e)

        for key in self.sp_keys:
            s_s = np.asarray(self.mol.components[key].intor_symmetric('int1e_ovlp'), dtype=np.float64)
            c_s = np.asarray(self._scf.mo_coeff[key], dtype=np.float64)
            if c_s.ndim == 3:
                c_s = c_s[0]
            out[key] = _orthonormalize_mo(c_s, s_s)
        return out

    def _component_charges_and_eris(self):
        '''Ensure inter-component 4-fold AO ERIs exist and cache charges/hcore/ovlp.'''
        comps = {}
        if not hasattr(self._scf, 'interactions') or not self._scf.interactions:
            self._scf.build(self.mol)
        for key in ['e'] + self.sp_keys:
            comp_mf = self._scf.components[key]
            comp_mol = self.mol.components[key]
            comps[key] = {
                'mf': comp_mf,
                'mol': comp_mol,
                'charge': float(comp_mf.charge),
                'hcore': np.asarray(comp_mf.get_hcore(), dtype=np.float64),
                'ovlp': np.asarray(comp_mol.intor_symmetric('int1e_ovlp'), dtype=np.float64),
            }
        # Electronic self ERI
        mf_e = self._scf.components['e']
        if getattr(mf_e, '_eri', None) is None:
            mf_e._eri = mf_e.mol.intor('int2e', aosym='s8')

        eris_cross = {}
        all_keys = ['e'] + self.sp_keys
        for i, k1 in enumerate(all_keys):
            for k2 in all_keys[i + 1:]:
                pair = (k1, k2)
                inter = self._scf.interactions.get(pair) or self._scf.interactions.get((k2, k1))
                if inter is not None:
                    if inter._eri is None:
                        inter._eri = neo.hf._build_eri(inter.mf1.mol, inter.mf2.mol, self.mol.cart)
                    eri_arr = inter._eri if inter.mf1_type == k1 else inter._eri.T
                else:
                    eri_arr = neo.hf._build_eri(comps[k1]['mol'], comps[k2]['mol'], self.mol.cart)
                q_prod = comps[k1]['charge'] * comps[k2]['charge']
                eris_cross[(k1, k2)] = (q_prod, eri_arr)
        return comps, eris_cross

    def _transform_active_integrals(self, mo, comps, eris_cross):
        '''Build full AO/MO active integrals and core effective energy/operators.'''
        c_e = mo['e']
        nc_e, na_e = self.ncore_e, self.ncas_e
        c_e_core = c_e[:, :nc_e]
        c_e_act = c_e[:, nc_e:nc_e + na_e]
        dm_e_core = 2.0 * (c_e_core @ c_e_core.T) if nc_e > 0 else np.zeros_like(c_e)

        h1e_ao = comps['e']['hcore']
        mf_e = comps['e']['mf']
        vj_ec, vk_ec = scf.hf.get_jk(comps['e']['mol'], dm_e_core, hermi=1) if nc_e > 0 else (
            np.zeros_like(h1e_ao), np.zeros_like(h1e_ao)
        )
        vhf_ec = vj_ec - 0.5 * vk_ec

        ecore = float(self._scf.energy_nuc())
        if nc_e > 0:
            ecore += float(np.einsum('ij,ji->', dm_e_core, h1e_ao + 0.5 * vhf_ec))

        dm_sp_core = {}
        for key in self.sp_keys:
            c_s = mo[key]
            nc_s = self.ncore_sp[key]
            c_sc = c_s[:, :nc_s]
            dm_sc = c_sc @ c_sc.T if nc_s > 0 else np.zeros_like(comps[key]['hcore'])
            dm_sp_core[key] = dm_sc
            if nc_s > 0:
                ecore += float(np.einsum('ij,ji->', dm_sc, comps[key]['hcore']))

        # Inter-component core-core and core potentials
        v_core_sp = {key: np.zeros_like(comps[key]['hcore']) for key in self.sp_keys}
        v_core_e_from_sp = np.zeros_like(h1e_ao)
        for key in self.sp_keys:
            q_es, eri_es = eris_cross[('e', key)]
            if self.ncore_sp[key] > 0:
                v_es = q_es * neo.hf.dot_eri_dm(eri_es, dm_sp_core[key], nao_v=c_e.shape[0], eri_dot_dm=True)
                v_core_e_from_sp += v_es
            if nc_e > 0:
                v_se = q_es * neo.hf.dot_eri_dm(eri_es, dm_e_core, nao_v=mo[key].shape[0], eri_dot_dm=False)
                v_core_sp[key] += v_se
                if self.ncore_sp[key] > 0:
                    ecore += float(np.einsum('ij,ji->', dm_sp_core[key], v_se))

        for i in range(len(self.sp_keys)):
            k1 = self.sp_keys[i]
            for j in range(i):
                k2 = self.sp_keys[j]
                q_nn, eri_nn = eris_cross[(k2, k1)]
                if self.ncore_sp[k1] > 0:
                    v_21 = q_nn * neo.hf.dot_eri_dm(eri_nn, dm_sp_core[k1], nao_v=mo[k2].shape[0], eri_dot_dm=True)
                    v_core_sp[k2] += v_21
                if self.ncore_sp[k2] > 0:
                    v_12 = q_nn * neo.hf.dot_eri_dm(eri_nn, dm_sp_core[k2], nao_v=mo[k1].shape[0], eri_dot_dm=False)
                    v_core_sp[k1] += v_12
                    if self.ncore_sp[k1] > 0:
                        ecore += float(np.einsum('ij,ji->', dm_sp_core[k1], v_12))

        fock_core_e_ao = h1e_ao + vhf_ec + v_core_e_from_sp
        h1e_act = c_e_act.T @ fock_core_e_ao @ c_e_act
        g2ee_act = ao2mo.kernel(mf_e._eri, c_e_act, compact=False).reshape(na_e, na_e, na_e, na_e)

        h1_sp_act = {}
        r1_sp_act = {}
        g2_en_act = {}
        for key in self.sp_keys:
            c_s = mo[key]
            nc_s, na_s = self.ncore_sp[key], self.ncas_sp[key]
            c_s_act = c_s[:, nc_s:nc_s + na_s]
            h_s_ao = comps[key]['hcore'] + v_core_sp[key]
            h1_sp_act[key] = c_s_act.T @ h_s_ao @ c_s_act

            if self.cneo and key in self.int1e_r_ao:
                r1_sp_act[key] = np.einsum('ma,xmn,nb->xab', c_s_act, self.int1e_r_ao[key], c_s_act)
            else:
                r1_sp_act[key] = None

            q_es, eri_es = eris_cross[('e', key)]
            g2_en_act[key] = q_es * ao2mo.kernel(
                eri_es, (c_e_act, c_e_act, c_s_act, c_s_act), compact=False
            ).reshape(na_e, na_e, na_s, na_s)

        g2_nn_act = {}
        for i in range(len(self.sp_keys)):
            k1 = self.sp_keys[i]
            c1 = mo[k1][:, self.ncore_sp[k1]:self.ncore_sp[k1] + self.ncas_sp[k1]]
            for j in range(i):
                k2 = self.sp_keys[j]
                c2 = mo[k2][:, self.ncore_sp[k2]:self.ncore_sp[k2] + self.ncas_sp[k2]]
                q_nn, eri_nn = eris_cross[(k2, k1)]
                g2_nn_act[(k2, k1)] = q_nn * ao2mo.kernel(
                    eri_nn, (c2, c2, c1, c1), compact=False
                ).reshape(self.ncas_sp[k2], self.ncas_sp[k2], self.ncas_sp[k1], self.ncas_sp[k1])

        return {
            'ecore': ecore,
            'h1e_act': h1e_act,
            'g2ee_act': g2ee_act,
            'h1_sp_act': h1_sp_act,
            'r1_sp_act': r1_sp_act,
            'g2_en_act': g2_en_act,
            'g2_nn_act': g2_nn_act,
        }

    def _fock_lagrange_vector(self):
        if not self.cneo:
            return np.zeros(0, dtype=np.float64)
        vals = []
        for key in self.sp_keys:
            if key.startswith('n'):
                ia = self.mol.components[key].atom_index
                vals.append(self.f[ia])
        return np.concatenate(vals) if vals else np.zeros(0, dtype=np.float64)

    def _store_lagrange_vector(self, f_vec):
        if not self.cneo:
            return
        idx = 0
        for key in self.sp_keys:
            if key.startswith('n'):
                ia = self.mol.components[key].atom_index
                self.f[ia] = f_vec[idx:idx + 3]
                idx += 3

    def _state_averaged_rdms(self, ci_list):
        w = self.weights
        g1e = np.zeros((self.ncas_e, self.ncas_e), dtype=np.float64)
        g2ee = np.zeros((self.ncas_e,) * 4, dtype=np.float64)
        g1_sp = {k: np.zeros((self.ncas_sp[k], self.ncas_sp[k]), dtype=np.float64) for k in self.sp_keys}
        g2_en = {k: np.zeros((self.ncas_e, self.ncas_e, self.ncas_sp[k], self.ncas_sp[k]), dtype=np.float64) for k in self.sp_keys}
        g2_nn = {}
        for i in range(len(self.sp_keys)):
            k1 = self.sp_keys[i]
            for j in range(i):
                k2 = self.sp_keys[j]
                g2_nn[(k2, k1)] = np.zeros(
                    (self.ncas_sp[k2], self.ncas_sp[k2], self.ncas_sp[k1], self.ncas_sp[k1]),
                    dtype=np.float64,
                )

        for wt, cvec in zip(w, ci_list):
            if wt == 0.0:
                continue
            g1e += wt * self.fcisolver.make_rdm1_e(cvec)
            g2ee += wt * self.fcisolver.make_rdm2_e(cvec)
            for key in self.sp_keys:
                g1_sp[key] += wt * self.fcisolver.make_rdm1_sp(cvec, key)
                g2_en[key] += wt * self.fcisolver.make_rdm2_en(cvec, key)
            for (k2, k1) in g2_nn:
                g2_nn[(k2, k1)] += wt * self.fcisolver.make_rdm2_nn(cvec, k2, k1)

        return {
            'g1e': 0.5 * (g1e + g1e.T),
            'g2ee': g2ee,
            'g1_sp': g1_sp,
            'g2_en': g2_en,
            'g2_nn': g2_nn,
        }

    def _rotation_subspaces_e(self, nmo):
        spaces = []
        if self.ncore_e > 0:
            spaces.append(slice(0, self.ncore_e))
        off = self.ncore_e
        for g in self.gas_spaces_e:
            spaces.append(slice(off, off + g))
            off += g
        if off < nmo:
            spaces.append(slice(off, nmo))
        return spaces

    def _rotation_subspaces_sp(self, key, nmo):
        spaces = []
        nc = self.ncore_sp[key]
        if nc > 0:
            spaces.append(slice(0, nc))
        off = nc
        for g in self.gas_spaces_sp[key]:
            spaces.append(slice(off, off + g))
            off += g
        if off < nmo:
            spaces.append(slice(off, nmo))
        return spaces

    def _lagrangian_and_grad(self, mo, comps, eris_cross, sa_rdms):
        '''Evaluate exact fixed-CI Lagrangian energy and analytical orbital gradients.'''
        c_e = mo['e']
        nmo_e = c_e.shape[1]
        nc_e, na_e = self.ncore_e, self.ncas_e
        c_ec, c_ea = c_e[:, :nc_e], c_e[:, nc_e:nc_e + na_e]

        g1e = sa_rdms['g1e']
        g2ee = sa_rdms['g2ee']
        g1_sp = sa_rdms['g1_sp']
        g2_en = sa_rdms['g2_en']
        g2_nn = sa_rdms['g2_nn']

        dm_e_core = 2.0 * (c_ec @ c_ec.T) if nc_e > 0 else np.zeros_like(comps['e']['hcore'])
        dm_e_act = c_ea @ g1e @ c_ea.T if na_e > 0 else np.zeros_like(dm_e_core)
        dm_e_tot = dm_e_core + dm_e_act

        dm_sp_core = {}
        dm_sp_act = {}
        dm_sp_tot = {}
        for key in self.sp_keys:
            c_s = mo[key]
            nc_s, na_s = self.ncore_sp[key], self.ncas_sp[key]
            c_sc, c_sa = c_s[:, :nc_s], c_s[:, nc_s:nc_s + na_s]
            dm_sc = c_sc @ c_sc.T if nc_s > 0 else np.zeros_like(comps[key]['hcore'])
            dm_sa = c_sa @ g1_sp[key] @ c_sa.T if na_s > 0 else np.zeros_like(dm_sc)
            dm_sp_core[key] = dm_sc
            dm_sp_act[key] = dm_sa
            dm_sp_tot[key] = dm_sc + dm_sa

        # Inter-component AO mean-field potentials
        v_e_from_sp_tot = np.zeros_like(dm_e_tot)
        v_e_from_sp_core = np.zeros_like(dm_e_tot)
        v_sp_from_e_core = {}
        for key in self.sp_keys:
            q_es, eri_es = eris_cross[('e', key)]
            v_e_from_sp_tot += q_es * neo.hf.dot_eri_dm(eri_es, dm_sp_tot[key], nao_v=c_e.shape[0], eri_dot_dm=True)
            if self.ncore_sp[key] > 0:
                v_e_from_sp_core += q_es * neo.hf.dot_eri_dm(eri_es, dm_sp_core[key], nao_v=c_e.shape[0], eri_dot_dm=True)
            v_sp_from_e_core[key] = (
                q_es * neo.hf.dot_eri_dm(eri_es, dm_e_core, nao_v=mo[key].shape[0], eri_dot_dm=False)
                if nc_e > 0 else np.zeros_like(comps[key]['hcore'])
            )

        vj_ec, vk_ec = scf.hf.get_jk(comps['e']['mol'], dm_e_core, hermi=1) if nc_e > 0 else (
            np.zeros_like(dm_e_tot), np.zeros_like(dm_e_tot)
        )
        vj_ea, vk_ea = scf.hf.get_jk(comps['e']['mol'], dm_e_act, hermi=1) if na_e > 0 else (
            np.zeros_like(dm_e_tot), np.zeros_like(dm_e_tot)
        )

        # Electronic generalized Fock matrix F_e[p, q] (all p, occupied/active q)
        f_core_e_ao = comps['e']['hcore'] + (vj_ec - 0.5 * vk_ec) + v_e_from_sp_core
        f_tot_e_ao = f_core_e_ao + (vj_ea - 0.5 * vk_ea) + (v_e_from_sp_tot - v_e_from_sp_core)
        f_core_e_mo = c_e.T @ f_core_e_ao @ c_e

        F_e = np.zeros((nmo_e, nmo_e), dtype=np.float64)
        if nc_e > 0:
            F_e[:, :nc_e] = 2.0 * (c_e.T @ f_tot_e_ao @ c_ec)
        if na_e > 0:
            F_e[:, nc_e:nc_e + na_e] = f_core_e_mo[:, nc_e:nc_e + na_e] @ g1e
            paaa = ao2mo.kernel(
                comps['e']['mf']._eri, (c_e, c_ea, c_ea, c_ea), compact=False
            ).reshape(nmo_e, na_e, na_e, na_e)
            F_e[:, nc_e:nc_e + na_e] += np.einsum('puxy,uvxy->pv', paaa, g2ee, optimize=True)
            for key in self.sp_keys:
                c_sa = mo[key][:, self.ncore_sp[key]:self.ncore_sp[key] + self.ncas_sp[key]]
                q_es, eri_es = eris_cross[('e', key)]
                puab = q_es * ao2mo.kernel(
                    eri_es, (c_e, c_ea, c_sa, c_sa), compact=False
                ).reshape(nmo_e, na_e, self.ncas_sp[key], self.ncas_sp[key])
                F_e[:, nc_e:nc_e + na_e] += np.einsum('puab,uvab->pv', puab, g2_en[key], optimize=True)

        # Total exact Lagrangian energy L
        L_val = float(self._scf.energy_nuc())
        L_val += float(np.einsum('ij,ji->', dm_e_core, comps['e']['hcore'] + 0.5 * (vj_ec - 0.5 * vk_ec)))
        L_val += float(np.einsum('ij,ji->', dm_e_act, comps['e']['hcore'] + (vj_ec - 0.5 * vk_ec) + v_e_from_sp_core))
        if na_e > 0:
            L_val += 0.5 * float(np.einsum('uvxy,uvxy->', paaa[nc_e:nc_e + na_e], g2ee))
        L_val += float(np.einsum('ij,ji->', dm_e_core, v_e_from_sp_tot))

        # Nuclear / positron generalized Fock matrices and energies
        F_sp = {}
        for key in self.sp_keys:
            c_s = mo[key]
            nmo_s = c_s.shape[1]
            nc_s, na_s = self.ncore_sp[key], self.ncas_sp[key]
            c_sc, c_sa = c_s[:, :nc_s], c_s[:, nc_s:nc_s + na_s]

            h_lag_ao = comps[key]['hcore'].copy()
            if self.cneo and key in self.int1e_r_ao:
                ia = self.mol.components[key].atom_index
                h_lag_ao = h_lag_ao + np.einsum('x,xij->ij', self.f[ia], self.int1e_r_ao[key])

            L_val += float(np.einsum('ij,ji->', dm_sp_tot[key], h_lag_ao))

            h_eff_s_core = h_lag_ao + v_sp_from_e_core[key]
            v_nn_core = np.zeros_like(h_lag_ao)
            v_nn_act = np.zeros_like(h_lag_ao)
            for other in self.sp_keys:
                if other == key:
                    continue
                if (key, other) in eris_cross:
                    q_12, eri_12 = eris_cross[(key, other)]
                    d1_is_left = True
                else:
                    q_12, eri_12 = eris_cross[(other, key)]
                    d1_is_left = False
                v_nn_core += q_12 * neo.hf.dot_eri_dm(eri_12, dm_sp_core[other], nao_v=c_s.shape[0], eri_dot_dm=d1_is_left)
                v_nn_act += q_12 * neo.hf.dot_eri_dm(eri_12, dm_sp_act[other], nao_v=c_s.shape[0], eri_dot_dm=d1_is_left)

            h_eff_s_core = h_eff_s_core + v_nn_core
            f_s_tot = h_eff_s_core + v_nn_act + (
                eris_cross[('e', key)][0] * neo.hf.dot_eri_dm(
                    eris_cross[('e', key)][1], dm_e_act, nao_v=c_s.shape[0], eri_dot_dm=False
                ) if na_e > 0 else 0.0
            )
            f_s_core_mo = c_s.T @ h_eff_s_core @ c_s

            F_s = np.zeros((nmo_s, nmo_s), dtype=np.float64)
            if nc_s > 0:
                F_s[:, :nc_s] = c_s.T @ f_s_tot @ c_sc
                L_val += float(np.einsum('ij,ji->', dm_sp_core[key], v_nn_core)) * 0.5
            if na_s > 0:
                F_s[:, nc_s:nc_s + na_s] = f_s_core_mo[:, nc_s:nc_s + na_s] @ g1_sp[key]
                if na_e > 0:
                    q_es, eri_es = eris_cross[('e', key)]
                    uvpa = q_es * ao2mo.kernel(
                        eri_es, (c_ea, c_ea, c_s, c_sa), compact=False
                    ).reshape(na_e, na_e, nmo_s, na_s)
                    F_s[:, nc_s:nc_s + na_s] += np.einsum('uvpa,uvab->pb', uvpa, g2_en[key], optimize=True)
                    L_val += float(np.einsum('uvab,uvab->', uvpa[:, :, nc_s:nc_s + na_s, :], g2_en[key]))
                for other in self.sp_keys:
                    if other == key:
                        continue
                    c_oa = mo[other][:, self.ncore_sp[other]:self.ncore_sp[other] + self.ncas_sp[other]]
                    na_o = self.ncas_sp[other]
                    if (key, other) in g2_nn:
                        q_12, eri_12 = eris_cross[(key, other)]
                        pacd = q_12 * ao2mo.kernel(
                            eri_12, (c_s, c_sa, c_oa, c_oa), compact=False
                        ).reshape(nmo_s, na_s, na_o, na_o)
                        g2_pair = g2_nn[(key, other)]
                        F_s[:, nc_s:nc_s + na_s] += np.einsum('pacd,abcd->pb', pacd, g2_pair, optimize=True)
                        # Count each unordered pair once in L_val
                        L_val += float(np.einsum('abcd,abcd->', pacd[nc_s:nc_s + na_s], g2_pair))
                    else:
                        q_21, eri_21 = eris_cross[(other, key)]
                        cdpa = q_21 * ao2mo.kernel(
                            eri_21, (c_oa, c_oa, c_s, c_sa), compact=False
                        ).reshape(na_o, na_o, nmo_s, na_s)
                        g2_pair = g2_nn[(other, key)]
                        F_s[:, nc_s:nc_s + na_s] += np.einsum('cdpa,cdab->pb', cdpa, g2_pair, optimize=True)
            F_sp[key] = F_s

        # Extract gradient vectors along non-redundant pairs (p > q)
        grads = {}
        pe, qe = _nonredundant_pairs(self._rotation_subspaces_e(nmo_e))
        grads['e'] = 2.0 * (F_e[pe, qe] - F_e[qe, pe]) if pe.size > 0 else np.zeros(0, dtype=np.float64)
        for key in self.sp_keys:
            ps, qs = _nonredundant_pairs(self._rotation_subspaces_sp(key, mo[key].shape[1]))
            F_s = F_sp[key]
            grads[key] = 2.0 * (F_s[ps, qs] - F_s[qs, ps]) if ps.size > 0 else np.zeros(0, dtype=np.float64)

        return L_val, grads, f_core_e_mo

    def _micro_optimize_orbitals(self, mo, comps, eris_cross, sa_rdms):
        '''Run damped BFGS/preconditioned line-search micro-iterations on fixed CI RDMs.'''
        pairs = {'e': _nonredundant_pairs(self._rotation_subspaces_e(mo['e'].shape[1]))}
        for key in self.sp_keys:
            pairs[key] = _nonredundant_pairs(self._rotation_subspaces_sp(key, mo[key].shape[1]))

        all_keys = ['e'] + self.sp_keys
        slices = {}
        dim_tot = 0
        for key in all_keys:
            n_k = pairs[key][0].size
            slices[key] = slice(dim_tot, dim_tot + n_k)
            dim_tot += n_k

        if dim_tot == 0:
            L0, grads0, _ = self._lagrangian_and_grad(mo, comps, eris_cross, sa_rdms)
            return mo, L0, 0.0

        def _pack(d):
            return np.concatenate([d[k] for k in all_keys]) if dim_tot > 0 else np.zeros(0, dtype=np.float64)

        def _rotate_mo(mo_base, x_vec):
            mo_new = {}
            for key in all_keys:
                p_idx, q_idx = pairs[key]
                c = mo_base[key]
                if p_idx.size == 0:
                    mo_new[key] = c.copy()
                    continue
                n = c.shape[1]
                kmat = np.zeros((n, n), dtype=np.float64)
                xk = x_vec[slices[key]]
                kmat[p_idx, q_idx] = -xk
                kmat[q_idx, p_idx] = xk
                u = scipy.linalg.expm(kmat)
                mo_new[key] = c @ u
            return mo_new

        L_cur, grads_cur, f_core_e_mo = self._lagrangian_and_grad(mo, comps, eris_cross, sa_rdms)
        g_cur = _pack(grads_cur)
        gnorm = float(np.linalg.norm(g_cur, ord=np.inf)) if g_cur.size else 0.0
        if gnorm < min(self.conv_tol_grad * 0.25, 1e-6):
            return mo, L_cur, gnorm

        # Diagonal Hessian preconditioner based on orbital energy differences
        hdiag_list = []
        occ_e = np.zeros(mo['e'].shape[1], dtype=np.float64)
        occ_e[:self.ncore_e] = 2.0
        occ_e[self.ncore_e:self.ncore_e + self.ncas_e] = np.diag(sa_rdms['g1e'])
        pe, qe = pairs['e']
        if pe.size > 0:
            fe_d = np.diag(f_core_e_mo)
            hd_e = np.maximum(np.abs((occ_e[qe] - occ_e[pe]) * (fe_d[pe] - fe_d[qe])) * 2.0, 0.25)
            hdiag_list.append(hd_e)
        for key in self.sp_keys:
            ps, qs = pairs[key]
            if ps.size > 0:
                h_s = mo[key].T @ comps[key]['hcore'] @ mo[key]
                hs_d = np.diag(h_s)
                occ_s = np.zeros(mo[key].shape[1], dtype=np.float64)
                occ_s[:self.ncore_sp[key]] = 1.0
                occ_s[self.ncore_sp[key]:self.ncore_sp[key] + self.ncas_sp[key]] = np.diag(sa_rdms['g1_sp'][key])
                hd_s = np.maximum(np.abs((occ_s[qs] - occ_s[ps]) * (hs_d[ps] - hs_d[qs])) * 2.0, 0.25)
                hdiag_list.append(hd_s)
        h_inv_diag = 1.0 / np.concatenate(hdiag_list)

        mo_cur = mo
        s_hist = []
        y_hist = []
        for _ in range(self.max_cycle_micro):
            # L-BFGS direction using diagonal preconditioning
            q = g_cur.copy()
            alphas = []
            for sk, yk, rhok in reversed(list(zip(s_hist, y_hist, [1.0 / np.dot(s, y) for s, y in zip(s_hist, y_hist)]))):
                a = rhok * np.dot(sk, q)
                alphas.append(a)
                q = q - a * yk
            r = h_inv_diag * q
            for (sk, yk), a in zip(zip(s_hist, y_hist), reversed(alphas)):
                rhok = 1.0 / np.dot(sk, yk)
                b = rhok * np.dot(yk, r)
                r = r + sk * (a - b)
            direction = -r
            if np.dot(direction, g_cur) >= 0.0:
                direction = -(h_inv_diag * g_cur)

            # Cap trust-region step size
            max_step = float(np.linalg.norm(direction, ord=np.inf))
            if max_step > 0.35:
                direction *= 0.35 / max_step

            slope = float(np.dot(direction, g_cur))
            alpha = 1.0
            accepted = False
            for _ls in range(8):
                mo_try = _rotate_mo(mo_cur, alpha * direction)
                L_try, grads_try, _ = self._lagrangian_and_grad(mo_try, comps, eris_cross, sa_rdms)
                if L_try <= L_cur + 1e-4 * alpha * slope or abs(L_try - L_cur) < 1e-13:
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break

            g_new = _pack(grads_try)
            s_vec = alpha * direction
            y_vec = g_new - g_cur
            if np.dot(s_vec, y_vec) > 1e-12 * np.dot(s_vec, s_vec):
                s_hist.append(s_vec)
                y_hist.append(y_vec)
                if len(s_hist) > 6:
                    s_hist.pop(0)
                    y_hist.pop(0)
            mo_cur = mo_try
            L_cur = L_try
            g_cur = g_new
            gnorm = float(np.linalg.norm(g_cur, ord=np.inf))
            if gnorm < self.conv_tol_grad:
                break

        return mo_cur, L_cur, gnorm

    def kernel(self, mo_coeff=None, ci0=None):
        '''Optimize coupled multicomponent GAS-CI + orbital parameters.'''
        log = logger.new_logger(self)
        comps, eris_cross = self._component_charges_and_eris()
        mo = self._initial_mo_coeff(mo_coeff)
        f_vec = self._fock_lagrange_vector()

        e_last = 0.0
        ci_cur = ci0
        e_states = None
        self.converged = False

        for imacro in range(self.max_cycle_macro):
            ints = self._transform_active_integrals(mo, comps, eris_cross)
            e_states, ci_cur, f_vec = self.fcisolver.kernel(
                ints['h1e_act'], ints['g2ee_act'], ints['h1_sp_act'],
                ints['g2_en_act'], ints['g2_nn_act'], ecore=ints['ecore'],
                r1_sp=ints['r1_sp_act'] if self.cneo else None,
                f0=f_vec if self.cneo else None,
                weights=self.weights,
                ci0=ci_cur,
            )
            self._store_lagrange_vector(f_vec)
            e_avg = float(np.dot(self.weights, e_states))
            sa_rdms = self._state_averaged_rdms(ci_cur)

            mo_next, _, gnorm = self._micro_optimize_orbitals(mo, comps, eris_cross, sa_rdms)
            de = abs(e_avg - e_last)
            log.info(
                'NEOGASSCF macro iter %3d: E_avg = %.12f  dE = %.3e  |g_orb| = %.3e',
                imacro, e_avg, de, gnorm,
            )
            mo = mo_next
            if imacro > 0 and de < self.conv_tol and gnorm < self.conv_tol_grad:
                self.converged = True
                break
            e_last = e_avg

        # Final CI solve at converged orbitals so e_states and ci match final MO basis exactly
        ints = self._transform_active_integrals(mo, comps, eris_cross)
        e_states, ci_cur, f_vec = self.fcisolver.kernel(
            ints['h1e_act'], ints['g2ee_act'], ints['h1_sp_act'],
            ints['g2_en_act'], ints['g2_nn_act'], ecore=ints['ecore'],
            r1_sp=ints['r1_sp_act'] if self.cneo else None,
            f0=f_vec if self.cneo else None,
            weights=self.weights,
            ci0=ci_cur,
        )
        self._store_lagrange_vector(f_vec)

        self.mo_coeff = mo
        self.ci = ci_cur
        self.e_states = np.asarray(e_states, dtype=np.float64)
        self.e_tot = float(np.dot(self.weights, self.e_states))
        return self.e_tot, self.e_states, self.ci, self.mo_coeff

    def _select_ci_weights(self, state=None):
        if self.ci is None:
            raise RuntimeError('NEOGASSCF has not been solved yet (self.ci is None)')
        if state is None:
            return [(float(w), c) for w, c in zip(self.weights, self.ci) if w != 0.0]
        idx = int(state)
        if idx < 0 or idx >= len(self.ci):
            raise IndexError(f'Requested root {idx} out of range [0, {len(self.ci)})')
        return [(1.0, self.ci[idx])]

    def make_rdm1_e(self, state=None, ao_repr=True):
        '''Return electronic 1-RDM in MO (extended `[core+act]`) or AO representation.'''
        c_e = np.asarray(self.mo_coeff['e'], dtype=np.float64)
        nmo_e = c_e.shape[1]
        nc, na = self.ncore_e, self.ncas_e
        d1_act = np.zeros((na, na), dtype=np.float64)
        for w, cvec in self._select_ci_weights(state):
            d1_act += w * self.fcisolver.make_rdm1_e(cvec)
        d1_act = 0.5 * (d1_act + d1_act.T)
        d1_mo = np.zeros((nmo_e, nmo_e), dtype=np.float64)
        if nc > 0:
            d1_mo[:nc, :nc] = 2.0 * np.eye(nc)
        if na > 0:
            d1_mo[nc:nc + na, nc:nc + na] = d1_act
        if not ao_repr:
            return d1_mo
        dm_ao = c_e @ d1_mo @ c_e.T
        return 0.5 * (dm_ao + dm_ao.T)

    def make_rdm1_sp(self, key, state=None, ao_repr=True):
        '''Return quantum nuclear / positron 1-RDM in MO or AO representation.'''
        c_s = np.asarray(self.mo_coeff[key], dtype=np.float64)
        nmo_s = c_s.shape[1]
        nc, na = self.ncore_sp[key], self.ncas_sp[key]
        d1_act = np.zeros((na, na), dtype=np.float64)
        for w, cvec in self._select_ci_weights(state):
            d1_act += w * self.fcisolver.make_rdm1_sp(cvec, key)
        d1_act = 0.5 * (d1_act + d1_act.T)
        d1_mo = np.zeros((nmo_s, nmo_s), dtype=np.float64)
        if nc > 0:
            d1_mo[:nc, :nc] = np.eye(nc)
        if na > 0:
            d1_mo[nc:nc + na, nc:nc + na] = d1_act
        if not ao_repr:
            return d1_mo
        dm_ao = c_s @ d1_mo @ c_s.T
        return 0.5 * (dm_ao + dm_ao.T)

    def make_rdm1(self, state=None, ao_repr=True):
        '''Return dict of 1-RDMs ``{'e': ..., 'n0': ..., ...}``.'''
        out = {'e': self.make_rdm1_e(state=state, ao_repr=ao_repr)}
        for key in self.sp_keys:
            out[key] = self.make_rdm1_sp(key, state=state, ao_repr=ao_repr)
        return out

    def make_rdm2_e(self, state=None):
        '''Return electronic active 2-RDM ``(ncas_e, ncas_e, ncas_e, ncas_e)`` (chemist notation).'''
        g2 = np.zeros((self.ncas_e,) * 4, dtype=np.float64)
        for w, cvec in self._select_ci_weights(state):
            g2 += w * self.fcisolver.make_rdm2_e(cvec)
        return g2

    def make_rdm2_en(self, key, state=None):
        '''Return active electron-species 2-RDM ``(ncas_e, ncas_e, ncas_sp, ncas_sp)`` (chemist).'''
        g2 = np.zeros((self.ncas_e, self.ncas_e, self.ncas_sp[key], self.ncas_sp[key]), dtype=np.float64)
        for w, cvec in self._select_ci_weights(state):
            g2 += w * self.fcisolver.make_rdm2_en(cvec, key)
        return g2

    def make_rdm2_nn(self, key1, key2, state=None):
        '''Return active species-species 2-RDM ``(ncas_1, ncas_1, ncas_2, ncas_2)``.'''
        if key1 == key2:
            raise ValueError('key1 and key2 must denote distinct quantum species')
        k_lo, k_hi = (key1, key2) if self.sp_keys.index(key1) < self.sp_keys.index(key2) else (key2, key1)
        g2 = np.zeros(
            (self.ncas_sp[k_lo], self.ncas_sp[k_lo], self.ncas_sp[k_hi], self.ncas_sp[k_hi]),
            dtype=np.float64,
        )
        for w, cvec in self._select_ci_weights(state):
            g2 += w * self.fcisolver.make_rdm2_nn(cvec, k_lo, k_hi)
        return g2 if k_lo == key1 else g2.transpose(2, 3, 0, 1)


class CNEOGASSCF(NEOGASSCF):
    '''Constrained NEO State-Averaged GASSCF (CNEO-SA-GASSCF).

    Enforces quantum nuclear expectation-position constraints
    ``sum_I w_I <Psi_I | r_alpha | Psi_I> = R_alpha`` simultaneously with
    electronic (``N_GAS_e = 1..8``) and quantum nuclear (``N_GAS_n = 1..8``)
    coupled orbital and CI optimization.
    '''

    def __init__(self, mf, ncas_e, nelecas_e, **kwargs):
        kwargs.setdefault('cneo', True)
        super().__init__(mf, ncas_e, nelecas_e, **kwargs)
