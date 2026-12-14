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
Direct C17 ``libaim`` multicomponent bridge (``aim_mc_state`` / ``Gamma_MC(r)``)
and file-backed ``AIM-WFX-3.0`` / ``AIM HDF5`` round-trip helpers for PySCF CNEO.
'''

import ctypes
from ctypes import c_double, c_int32, c_size_t
import os
import tempfile
import numpy as np

from pyscf.aim import bridge as _aim_bridge
from pyscf.aim.bridge import (
    AIM,
    AIMBasinFlowOptions,
    AIMCPSearchOptions,
    AIMContext,
    AIMMCBasinResult,
    AIMMCReport,
    AIMMCSpeciesInfo,
    AIMMCStateInfo,
    AIM_EXEC_OPENMP,
    AIM_MC_BOSON,
    AIM_MC_DISTINGUISHABLE,
    AIM_MC_FERMION,
    AIM_MC_NORM_PARTICLE_COUNTING,
    AIM_MC_NORM_UNIT,
    AIM_OK,
    _as_f64_ptr,
    _as_i32_ptr,
    _build_slater_uhf_exchange_modes,
    _ensure_libaim,
    _p_f64,
    _require_libaim,
    _status_text,
)
from pyscf.neo import aim_rdm
from pyscf.tools import aimh5_format
from pyscf.tools import wfx_format


_STATS_MAP = {
    'FERMION': AIM_MC_FERMION,
    'BOSON': AIM_MC_BOSON,
    'DISTINGUISHABLE': AIM_MC_DISTINGUISHABLE,
}


def _build_electronic_aim_handle(cneo_state, ctx, use_2rdm=True):
    '''Construct a borrowed electronic ``AIM`` handle from ``cneo_state["electron"]``.'''
    e_info = cneo_state['electron']
    e_mol = e_info['mol']
    atomic_Z = np.asarray(e_mol.atom_charges(), dtype=np.float64)
    coords = np.asarray(e_mol.atom_coords(), dtype=np.float64)

    e_aim = AIM.__new__(AIM)
    e_aim._ctx = ctx
    e_aim._ptr = None
    e_aim.mol = e_mol
    e_aim.source = None
    e_aim.state = cneo_state['root']
    e_aim.use_2rdm = bool(use_2rdm)
    e_aim.restore_ecp_edf = False
    e_aim.edf_primitives = None
    e_aim.file_format = 0
    e_aim.orthonormality_error = 0.0
    e_aim.permutation_repaired = False
    e_aim.edf_info = None
    e_aim._wfx_export_bundle = None
    e_aim._pyscf_source = None
    e_aim._nuclei = None

    if e_info.get('ext_mo_coeff') is not None and e_info.get('active_2rdm') is not None:
        ext_c = np.asarray(e_info['ext_mo_coeff'], dtype=np.float64)
        nc_e = int(e_info.get('ncore_e', 0))
        na_e = int(e_info.get('ncas_e', 0))
        d_mo = np.asarray(e_info['ext_dm1_mo'], dtype=np.float64)
        prim_c, prim_t, prim_e, ext_mo_prim = wfx_format.unfold_mo_to_raw_primitives(e_mol, ext_c)
        mo_C = np.ascontiguousarray(ext_mo_prim.T, dtype=np.float64)
        e_aim._create_raw_prims_handle(
            atomic_Z, coords, prim_c, prim_t, prim_e, np.diag(d_mo).copy(), mo_C,
            rdm1_mo_optional=d_mo, check_unit_mos=1,
        )
        if use_2rdm and (nc_e + na_e > 0):
            rdm1_act = np.ascontiguousarray(d_mo[nc_e:nc_e + na_e, nc_e:nc_e + na_e], dtype=np.float64)
            e_aim._set_active_2rdm(nc_e, None, na_e, None, mo_C, rdm1_act, e_info['active_2rdm'])
        return e_aim

    if e_info.get('active_2rdm') is not None:
        no_coeff = np.asarray(e_info['no_coeff'], dtype=np.float64)
        no_occ = np.asarray(e_info['no_occ'], dtype=np.float64)
        n_no = int(no_coeff.shape[1])
        prim_c, prim_t, prim_e, ext_mo_prim = wfx_format.unfold_mo_to_raw_primitives(e_mol, no_coeff)
        mo_C = np.ascontiguousarray(ext_mo_prim.T, dtype=np.float64)
        d_mo = np.diag(no_occ)
        e_aim._create_raw_prims_handle(
            atomic_Z, coords, prim_c, prim_t, prim_e, no_occ, mo_C,
            rdm1_mo_optional=d_mo, check_unit_mos=1,
        )
        if use_2rdm and n_no > 0:
            e_aim._set_active_2rdm(0, None, n_no, None, mo_C, d_mo, e_info['active_2rdm'])
        return e_aim

    is_uhf = e_info['is_unrestricted'] or (
        isinstance(e_info['mo_coeff'], (tuple, list))
        or (isinstance(e_info['mo_coeff'], np.ndarray) and e_info['mo_coeff'].ndim == 3)
    )
    if is_uhf:
        mo_a = np.asarray(e_info['mo_coeff'][0], dtype=np.float64)
        mo_b = np.asarray(e_info['mo_coeff'][1], dtype=np.float64)
        occ_a = np.asarray(e_info['mo_occ'][0], dtype=np.float64)
        occ_b = np.asarray(e_info['mo_occ'][1], dtype=np.float64)
        ia = np.where(np.abs(occ_a) > 1e-14)[0]
        ib = np.where(np.abs(occ_b) > 1e-14)[0]
        mo_ab = np.hstack([mo_a[:, ia], mo_b[:, ib]])
        prim_c, prim_t, prim_e, prim_ab = wfx_format.unfold_mo_to_raw_primitives(e_mol, mo_ab)
        rows_a = np.ascontiguousarray(prim_ab[:, :ia.size].T, dtype=np.float64)
        rows_b = np.ascontiguousarray(prim_ab[:, ia.size:].T, dtype=np.float64)
        c_rows = np.vstack([rows_a, rows_b])
        occ_rows = np.concatenate([occ_a[ia], occ_b[ib]])
        e_aim._create_raw_prims_handle(
            atomic_Z, coords, prim_c, prim_t, prim_e, occ_rows, c_rows,
            rdm1_mo_optional=None, check_unit_mos=0,
        )
        if use_2rdm and not cneo_state['is_dft'] and occ_rows.sum() > 1.05:
            lams, mats = _build_slater_uhf_exchange_modes(rows_a, occ_a[ia], rows_b, occ_b[ib])
            e_aim._set_cumulant_modes(lams, mats)
        return e_aim

    mo_c = np.asarray(e_info['mo_coeff'], dtype=np.float64)
    mo_o = np.asarray(e_info['mo_occ'], dtype=np.float64)
    occ_idx = np.where(np.abs(mo_o) > 1e-14)[0]
    if occ_idx.size == 0:
        occ_idx = np.arange(min(1, mo_c.shape[1]))
    prim_c, prim_t, prim_e, occ_prim = wfx_format.unfold_mo_to_raw_primitives(e_mol, mo_c[:, occ_idx])
    mo_C = np.ascontiguousarray(occ_prim.T, dtype=np.float64)
    e_aim._create_raw_prims_handle(
        atomic_Z, coords, prim_c, prim_t, prim_e, mo_o[occ_idx], mo_C,
        rdm1_mo_optional=None, check_unit_mos=1,
    )
    return e_aim


class NEOAIM:
    '''Direct C17 ``aim_mc_state`` wrapper for PySCF CNEO wavefunctions and files.'''

    def __init__(
        self,
        obj=None,
        state=None,
        use_2rdm=True,
        backend=AIM_EXEC_OPENMP,
        n_threads=0,
        _mc_ptr=None,
        _ctx=None,
    ):
        self._source = obj
        self.state = state
        self.use_2rdm = bool(use_2rdm)
        self._mc_ptr = None
        self._e_aim = None
        self._ctx = _ctx
        self._own_ctx = False
        self.cneo_state = None
        self._mc_payload = None

        if _mc_ptr is not None:
            self._mc_ptr = _mc_ptr
            if self._ctx is None:
                self._ctx = AIMContext(backend=backend, n_threads=n_threads)
                self._own_ctx = True
            return

        if isinstance(obj, (str, os.PathLike)):
            self._init_from_file(os.fspath(obj), backend=backend, n_threads=n_threads)
            return

        self.cneo_state = aim_rdm.extract_cneo_state(obj, state=state, include_2rdm=use_2rdm)
        self._mc_payload = wfx_format._build_cneo_multicomponent_payload(self.cneo_state)

        if _ensure_libaim() is not None:
            self._build_mc_state_in_memory(backend=backend, n_threads=n_threads)

    def _build_mc_state_in_memory(self, backend=AIM_EXEC_OPENMP, n_threads=0):
        dll = _require_libaim()
        if self._ctx is None:
            self._ctx = AIMContext(backend=backend, n_threads=n_threads)
            self._own_ctx = True

        st_c = c_int32(0)
        mc_ptr = dll.aim_mc_state_create(
            b'body_frame', AIM_MC_NORM_PARTICLE_COUNTING, ctypes.byref(st_c)
        )
        if not mc_ptr or int(st_c.value) != AIM_OK:
            raise RuntimeError(f'aim_mc_state_create failed, {_status_text(int(st_c.value))}')
        self._mc_ptr = mc_ptr

        # Borrowed ctx for electronic AIM so closing _e_aim does not prematurely destroy _ctx
        e_ctx_borrowed = AIMContext.__new__(AIMContext)
        e_ctx_borrowed._ptr = self._ctx.ptr
        self._e_aim = _build_electronic_aim_handle(self.cneo_state, e_ctx_borrowed, use_2rdm=self.use_2rdm)
        # Prevent borrowed _ctx from being freed by e_aim.close()
        self._e_aim._ctx = None

        rc = int(dll.aim_mc_state_attach_electrons_wfn(self._mc_ptr, self._e_aim._ptr))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_mc_state_attach_electrons_wfn failed, {_status_text(rc)}')

        for q_idx, sp in enumerate(self._mc_payload['species']):
            ctr_k, ctr_p = _as_f64_ptr(np.asarray(sp['prim_centers'], dtype=np.float64).ravel())
            typ_k, typ_p = _as_i32_ptr(np.asarray(sp['prim_types'], dtype=np.int32).ravel())
            exp_k, exp_p = _as_f64_ptr(np.asarray(sp['prim_exponents'], dtype=np.float64).ravel())
            occ_k, occ_p = _as_f64_ptr(np.asarray(sp['occ'], dtype=np.float64).ravel())
            moc_k, moc_p = _as_f64_ptr(np.asarray(sp['orb_coeffs'], dtype=np.float64).ravel())
            stats_i = _STATS_MAP[str(sp['statistics']).upper()]
            rc = int(dll.aim_mc_state_add_species_gto(
                self._mc_ptr,
                str(sp['symbol']).encode('utf-8'),
                float(sp['mass_me']),
                float(sp['charge']),
                float(sp['spin']),
                int(stats_i),
                float(sp['n_particles']),
                int(sp['n_prims']),
                ctr_p, typ_p, exp_p,
                int(sp['n_orb']),
                occ_p, moc_p, None,
            ))
            _ = (ctr_k, typ_k, exp_k, occ_k, moc_k)
            if rc != AIM_OK:
                raise RuntimeError(f"aim_mc_state_add_species_gto({sp['symbol']}) failed, {_status_text(rc)}")

            if sp.get('has_ea_2rdm') and sp.get('gamma_ea') is not None:
                gea_k, gea_p = _as_f64_ptr(np.asarray(sp['gamma_ea'], dtype=np.float64).ravel())
                rc_ea = int(dll.aim_mc_state_set_species_ea_2rdm(
                    self._mc_ptr,
                    int(q_idx),
                    int(sp['ea_n_e_orb']),
                    int(sp['ea_n_sp_orb']),
                    gea_p,
                ))
                _ = gea_k
                if rc_ea != AIM_OK:
                    raise RuntimeError(f'aim_mc_state_set_species_ea_2rdm failed, {_status_text(rc_ea)}')

    def _init_from_file(self, path, backend=AIM_EXEC_OPENMP, n_threads=0):
        dll = _require_libaim()
        if self._ctx is None:
            self._ctx = AIMContext(backend=backend, n_threads=n_threads)
            self._own_ctx = True

        st_c = c_int32(0)
        low = path.lower()
        if low.endswith('.h5') or low.endswith('.aimh5') or '#' in path:
            with tempfile.TemporaryDirectory() as tmp:
                wfx_tmp = os.path.join(tmp, 'mc_roundtrip.wfx')
                aimh5_format.aimh5_to_wfx(path, wfx_tmp)
                mc_ptr = dll.aim_mc_state_load_file(wfx_tmp.encode('utf-8'), ctypes.byref(st_c))
        else:
            mc_ptr = dll.aim_mc_state_load_file(path.encode('utf-8'), ctypes.byref(st_c))

        if not mc_ptr or int(st_c.value) != AIM_OK:
            raise RuntimeError(f'aim_mc_state_load_file({path!r}) failed, {_status_text(int(st_c.value))}')
        self._mc_ptr = mc_ptr

    @classmethod
    def from_file(cls, path, backend=AIM_EXEC_OPENMP, n_threads=0):
        '''Load an ``AIM-WFX-3.0`` or ``AIM HDF5`` multicomponent file via ``libaim``.'''
        return cls(path, backend=backend, n_threads=n_threads)

    def info(self):
        '''Return ``aim_mc_state_info`` metadata and analytic ``tr_gamma_mc``.'''
        dll = _require_libaim()
        if not self._mc_ptr:
            raise RuntimeError('Direct libaim handle is not initialized')
        st = AIMMCStateInfo()
        rc = int(dll.aim_mc_state_get_info(self._mc_ptr, ctypes.byref(st)))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_mc_state_get_info failed, {_status_text(rc)}')
        return {
            'coordinate_frame': st.coordinate_frame.decode('utf-8', errors='replace'),
            'rdm_norm': int(st.rdm_norm),
            'selector_tier': int(st.selector_tier),
            'has_electrons': bool(st.has_electrons),
            'n_quantum_species': int(st.n_quantum_species),
            'total_species': int(st.total_species),
            'n_electrons': float(st.n_electrons),
            'tr_gamma_mc': float(st.tr_gamma_mc),
        }

    def species_info(self, idx=None):
        '''Return ``aim_mc_species_info`` for species ``idx`` or all total species.'''
        dll = _require_libaim()
        if not self._mc_ptr:
            raise RuntimeError('Direct libaim handle is not initialized')
        st_info = self.info()
        indices = [int(idx)] if idx is not None else list(range(st_info['total_species']))
        out = []
        for s_idx in indices:
            sp = AIMMCSpeciesInfo()
            rc = int(dll.aim_mc_state_get_species_info(self._mc_ptr, s_idx, ctypes.byref(sp)))
            if rc != AIM_OK:
                raise RuntimeError(f'aim_mc_state_get_species_info({s_idx}) failed, {_status_text(rc)}')
            out.append({
                'symbol': sp.symbol.decode('utf-8', errors='replace'),
                'mass_me': float(sp.mass_me),
                'charge': float(sp.charge),
                'spin': float(sp.spin),
                'statistics': int(sp.statistics),
                'is_callback': bool(sp.is_callback),
                'n_prims': int(sp.n_prims),
                'n_orb': int(sp.n_orb),
                'n_particles': float(sp.n_particles),
                'tr_rdm1': float(sp.tr_rdm1),
                'has_ea_2rdm': bool(sp.has_ea_2rdm),
                'ea_n_e_orb': int(sp.ea_n_e_orb),
                'ea_n_sp_orb': int(sp.ea_n_sp_orb),
                'tr_ea_2rdm': float(sp.tr_ea_2rdm),
            })
        return out[0] if idx is not None else out

    def eval_gamma_mc(self, coords_bohr):
        '''Evaluate ``Gamma_MC(r)``, gradient, Hessian, and per-species ``rho_s(r)``, ``G_s(r)``, ``K_s(r)``.'''
        dll = _require_libaim()
        if not self._mc_ptr:
            raise RuntimeError('Direct libaim handle is not initialized')
        pts = np.atleast_2d(np.asarray(coords_bohr, dtype=np.float64))
        n_pts = int(pts.shape[0])
        n_tot = self.info()['total_species']

        gamma_mc = np.zeros(n_pts, dtype=np.float64)
        grad = np.zeros((n_pts, 3), dtype=np.float64)
        hess = np.zeros((n_pts, 3, 3), dtype=np.float64)
        rho_sp = np.zeros((n_pts, n_tot), dtype=np.float64)
        g_sp = np.zeros((n_pts, n_tot), dtype=np.float64)
        k_sp = np.zeros((n_pts, n_tot), dtype=np.float64)

        g_val = c_double(0.0)
        grd_buf = np.zeros(3, dtype=np.float64)
        hes_buf = np.zeros(9, dtype=np.float64)
        rsp_buf = np.zeros(n_tot, dtype=np.float64)
        gsp_buf = np.zeros(n_tot, dtype=np.float64)
        ksp_buf = np.zeros(n_tot, dtype=np.float64)

        for i in range(n_pts):
            pt = np.ascontiguousarray(pts[i], dtype=np.float64)
            rc = int(dll.aim_mc_state_eval_point(
                self._mc_ptr,
                pt.ctypes.data_as(_p_f64),
                ctypes.byref(g_val),
                grd_buf.ctypes.data_as(_p_f64),
                hes_buf.ctypes.data_as(_p_f64),
                rsp_buf.ctypes.data_as(_p_f64),
                gsp_buf.ctypes.data_as(_p_f64),
                ksp_buf.ctypes.data_as(_p_f64),
            ))
            if rc != AIM_OK:
                raise RuntimeError(f'aim_mc_state_eval_point failed at point {i}, {_status_text(rc)}')
            gamma_mc[i] = float(g_val.value)
            grad[i] = grd_buf
            hess[i] = hes_buf.reshape(3, 3)
            rho_sp[i] = rsp_buf
            g_sp[i] = gsp_buf
            k_sp[i] = ksp_buf

        return {
            'gamma_mc': gamma_mc,
            'grad': grad,
            'hess': hess,
            'rho_species': rho_sp,
            'G_species': g_sp,
            'K_species': k_sp,
        }

    def integrate_basins(
        self,
        max_basins=16,
        rho_floor=0.0,
        box_margin=0.0,
        max_rounds=0,
        density_cutoff=0.0,
        flow_step_tolerance=0.0,
        population_tolerance=0.0,
        max_angular_patches=0,
        max_radial_panels=0,
    ):
        '''Integrate ``grad Gamma_MC . n = 0`` basins via ``aim_mc_integrate_basins``.'''
        dll = _require_libaim()
        if not self._mc_ptr:
            raise RuntimeError('Direct libaim handle is not initialized')
        cp_opts = AIMCPSearchOptions(float(rho_floor), float(box_margin), int(max_rounds), 0)
        fl_opts = AIMBasinFlowOptions(
            float(density_cutoff),
            float(flow_step_tolerance),
            float(population_tolerance),
            int(max_angular_patches),
            int(max_radial_panels),
        )
        basins_c = (AIMMCBasinResult * int(max_basins))()
        rep_c = AIMMCReport()
        rc = int(dll.aim_mc_integrate_basins(
            self._ctx.ptr,
            self._mc_ptr,
            ctypes.byref(cp_opts),
            ctypes.byref(fl_opts),
            int(max_basins),
            basins_c,
            ctypes.byref(rep_c),
        ))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_mc_integrate_basins failed, {_status_text(rc)}')
        nb = int(rep_c.n_basins)
        ns = int(rep_c.n_species)
        basins = []
        for b in range(nb):
            bc = basins_c[b]
            sp_list = []
            for s in range(int(bc.n_species)):
                sb = bc.species[s]
                sp_list.append({
                    'symbol': sb.symbol.decode('utf-8', errors='replace'),
                    'mass_weight': float(sb.mass_weight),
                    'N_s': float(sb.N_s),
                    'Gamma_N_s': float(sb.Gamma_N_s),
                    'G_s': float(sb.G_s),
                    'K_s': float(sb.K_s),
                    'L_s': float(sb.L_s),
                })
            basins.append({
                'attractor_index': int(bc.attractor_index),
                'atom_index': int(bc.atom_index),
                'converged': bool(bc.converged),
                'attractor_xyz': np.array([bc.attractor_xyz[0], bc.attractor_xyz[1], bc.attractor_xyz[2]], dtype=np.float64),
                'Gamma_N': float(bc.Gamma_N),
                'volume': float(bc.volume),
                'G_mc': float(bc.G_mc),
                'K_mc': float(bc.K_mc),
                'L_mc': float(bc.L_mc),
                'species': sp_list,
            })
        return {
            'n_basins': nb,
            'n_unconverged_basins': int(rep_c.n_unconverged_basins),
            'n_species': ns,
            'sum_Gamma_N': float(rep_c.sum_Gamma_N),
            'ref_Gamma_N': float(rep_c.ref_Gamma_N),
            'closure_residual_Gamma_N': float(rep_c.closure_residual_Gamma_N),
            'sum_N_species': [float(rep_c.sum_N_species[i]) for i in range(ns)],
            'ref_N_species': [float(rep_c.ref_N_species[i]) for i in range(ns)],
            'sum_L_mc': float(rep_c.sum_L_mc),
            'basins': basins,
        }

    def export_wfx(self, filename, title=None):
        '''Export this CNEO state to ``AIM-WFX-3.0`` with ``<Non-BO Quantum Species>``.'''
        if self._source is None or isinstance(self._source, (str, os.PathLike)):
            raise RuntimeError('export_wfx requires a live CNEO PySCF source object')
        return wfx_format.write_wfx(
            os.fspath(filename),
            self._source,
            state=self.state,
            title=title,
            include_2rdm=self.use_2rdm,
        )

    def export_h5(self, filename, mol_id=None, title=None, include_integrals=True, include_2e=False):
        '''Export this CNEO state to canonical 14-group ``AIM HDF5`` with ``/multicomponent``.'''
        if self._source is None or isinstance(self._source, (str, os.PathLike)):
            raise RuntimeError('export_h5 requires a live CNEO PySCF source object')
        return aimh5_format.write_aimh5(
            os.fspath(filename),
            self._source,
            mol_id=mol_id,
            state=self.state,
            title=title,
            include_integrals=include_integrals,
            include_2e=include_2e,
        )

    def close(self):
        dll = _ensure_libaim()
        if getattr(self, '_mc_ptr', None):
            if dll is not None:
                dll.aim_mc_state_destroy(self._mc_ptr)
            self._mc_ptr = None
        if getattr(self, '_e_aim', None):
            self._e_aim.close()
            self._e_aim = None
        if getattr(self, '_own_ctx', False) and getattr(self, '_ctx', None):
            self._ctx.close()
            self._ctx = None
            self._own_ctx = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()


def load_mc_state(path, backend=AIM_EXEC_OPENMP, n_threads=0):
    '''Load a multicomponent ``AIM-WFX-3.0`` or ``AIM HDF5`` file into ``NEOAIM``.'''
    return NEOAIM.from_file(path, backend=backend, n_threads=n_threads)


__all__ = [
    'NEOAIM',
    'load_mc_state',
]
