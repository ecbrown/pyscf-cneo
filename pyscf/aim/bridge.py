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
Direct in-memory ``ctypes`` bridge between PySCF wavefunctions (`SCF`, `FCI`,
`CASSCF` / `SA-CASSCF`, `KRGASSCF` / `KRCASSCF` / `KRRASSCF` / `KUGASSCF`,
`X2C` / `4c-DHF`, and ECP `<EDF>` core restoration) and the optional ISO C17
``libaim`` library (`pyscf/lib/aim/aim.{h,c}`).
'''

import ctypes
from ctypes import c_char, c_char_p, c_double, c_int32, c_int64, c_size_t, c_void_p, POINTER
import os
import tempfile
import threading
import warnings
import numpy as np
import scipy.linalg

from pyscf import gto
from pyscf import lib
from pyscf import scf
from pyscf import mcscf
from pyscf import fci
from pyscf.tools import aimh5_format
from pyscf.tools import wfx_format

# ---------------------------------------------------------------------------
# Public aim.h Constants
# ---------------------------------------------------------------------------

AIM_KGRID_AUTO = 0

AIM_EXEC_SERIAL = 0
AIM_EXEC_OPENMP = 1
AIM_EXEC_OSTHREAD = 2
AIM_EXEC_CUSTOM = 3

AIM_SYM_C1 = 0
AIM_SYM_MAXIMAL = 1

AIM_LINALG_INTERNAL = 0
AIM_LINALG_FETCH = 1
AIM_LINALG_SYSTEM = 2

AIM_FMT_UNKNOWN = 0
AIM_FMT_WFN_CLASSIC = 1
AIM_FMT_WIDE_WFN = 2
AIM_FMT_WFX_1_0 = 3
AIM_FMT_PGA_WFX_2_0 = 4
AIM_FMT_WFX_3_0 = 5
AIM_FMT_H5 = 6

AIM_OK = 0
AIM_ERR_ARG = -1
AIM_ERR_NOMEM = -2
AIM_ERR_RANGE = -3
AIM_ERR_IO = -4
AIM_ERR_PARSE = -5
AIM_ERR_CONVERGE = -6
AIM_ERR_UNSUPPORTED = -8

AIM_XC_UNAVAILABLE = 5

AIM_MC_MAX_SPECIES = 16
AIM_MC_FERMION = 1
AIM_MC_BOSON = 2
AIM_MC_DISTINGUISHABLE = 3
AIM_MC_NORM_PARTICLE_COUNTING = 1
AIM_MC_NORM_UNIT = 2

_BCC_LI_REFUSED_A = 5.728312
_ROCKSALT_LIH_REFUSED_A = 7.137742
_ROCKSALT_LIH_MAX_A = 22.0 / 3.0**0.5

_STATUS_TEXT = {
    AIM_ERR_ARG: 'invalid argument or input value',
    AIM_ERR_NOMEM: 'out of memory',
    AIM_ERR_RANGE: 'out of range',
    AIM_ERR_IO: 'input/output error',
    AIM_ERR_PARSE: 'incomplete or inconsistent data',
    AIM_ERR_CONVERGE: 'not converged',
    AIM_ERR_UNSUPPORTED: ('unsupported: the data cannot be represented, or do not '
                          'determine the requested quantity'),
}


def _status_text(rc):
    return f'status {rc}: {_STATUS_TEXT.get(rc, "unknown status")}'


AIM_CP_DEGENERATE = 0
AIM_CP_ATTRACTOR = 1
AIM_CP_BOND = 2
AIM_CP_RING = 3
AIM_CP_CAGE = 4

_CP_TYPE_NAMES = {
    AIM_CP_DEGENERATE: 'degenerate',
    AIM_CP_ATTRACTOR: 'attractor',
    AIM_CP_BOND: 'bond',
    AIM_CP_RING: 'ring',
    AIM_CP_CAGE: 'cage',
}


# ---------------------------------------------------------------------------
# C17 Struct Layouts Matching aim.h
# ---------------------------------------------------------------------------

class AIMCP(ctypes.Structure):
    _fields_ = [
        ('xyz', c_double * 3),
        ('rho', c_double),
        ('grad_norm', c_double),
        ('hess_eig', c_double * 3),
        ('laplacian', c_double),
        ('krawczyk_radius', c_double),
        ('rank', c_int32),
        ('signature', c_int32),
        ('type', c_int32),
        ('local_test_passed', c_int32),
    ]


class AIMAtomResult(ctypes.Structure):
    _fields_ = [
        ('atom_index', c_int32),
        ('nuclear_charge', c_double),
        ('center', c_double * 3),
        ('N', c_double),
        ('q', c_double),
        ('dipole', c_double * 3),
        ('volume', c_double),
        ('G', c_double),
        ('K', c_double),
        ('L', c_double),
        ('E_virial', c_double),
        ('V_IQA', c_double),
        ('E_IQA', c_double),
        ('dV_surf', c_double),
        ('lambda_loc', c_double),
    ]


class AIMCPSearchOptions(ctypes.Structure):
    _fields_ = [
        ('rho_floor', c_double),
        ('box_margin', c_double),
        ('max_rounds', c_int32),
        ('reserved', c_int32),
    ]


class AIMCPSearchReport(ctypes.Structure):
    _fields_ = [
        ('status_flags', c_int32),
        ('n_found', c_int32),
        ('n_written', c_int32),
        ('counts_nbrc', c_int32 * 4),
        ('euler', c_int32),
        ('n_degenerate', c_int32),
        ('n_local_test_failed', c_int32),
        ('rounds', c_int32),
        ('n_new_last_round', c_int32),
        ('source_status', c_int32),
        ('n_seeds', c_int64),
        ('n_unconverged', c_int64),
        ('n_left_region', c_int64),
        ('n_below_floor', c_int64),
        ('rho_floor', c_double),
        ('box_lo', c_double * 3),
        ('box_hi', c_double * 3),
        ('box_face_rho_max', c_double),
    ]


class AIMDensityBasinsReport(ctypes.Structure):
    _fields_ = [
        ('status_flags', c_int32),
        ('n_attractors', c_int32),
        ('n_nuclear', c_int32),
        ('n_non_nuclear', c_int32),
        ('n_basins', c_int32),
        ('n_nuclei_without_attractor', c_int32),
        ('n_nuclei_with_several', c_int32),
        ('n_unconverged_basins', c_int32),
        ('sum_N', c_double),
        ('n_electrons', c_double),
        ('closure_residual', c_double),
        ('sum_L', c_double),
        ('max_abs_L', c_double),
        ('search', AIMCPSearchReport),
    ]


class AIMBasinFlowOptions(ctypes.Structure):
    _fields_ = [
        ('density_cutoff', c_double),
        ('flow_step_tolerance', c_double),
        ('population_tolerance', c_double),
        ('max_angular_patches', c_int32),
        ('max_radial_panels', c_int32),
    ]


class AIMMCStateInfo(ctypes.Structure):
    _fields_ = [
        ('coordinate_frame', c_char * 64),
        ('rdm_norm', c_int32),
        ('selector_tier', c_int32),
        ('has_electrons', c_int32),
        ('n_quantum_species', c_int32),
        ('total_species', c_int32),
        ('n_electrons', c_double),
        ('tr_gamma_mc', c_double),
    ]


class AIMMCSpeciesInfo(ctypes.Structure):
    _fields_ = [
        ('symbol', c_char * 32),
        ('mass_me', c_double),
        ('charge', c_double),
        ('spin', c_double),
        ('statistics', c_int32),
        ('is_callback', c_int32),
        ('n_prims', c_int32),
        ('n_orb', c_int32),
        ('n_particles', c_double),
        ('tr_rdm1', c_double),
        ('has_ea_2rdm', c_int32),
        ('ea_n_e_orb', c_int32),
        ('ea_n_sp_orb', c_int32),
        ('tr_ea_2rdm', c_double),
    ]


class AIMMCSpeciesBasin(ctypes.Structure):
    _fields_ = [
        ('symbol', c_char * 32),
        ('mass_weight', c_double),
        ('N_s', c_double),
        ('Gamma_N_s', c_double),
        ('G_s', c_double),
        ('K_s', c_double),
        ('L_s', c_double),
    ]


class AIMMCBasinResult(ctypes.Structure):
    _fields_ = [
        ('attractor_index', c_int32),
        ('atom_index', c_int32),
        ('converged', c_int32),
        ('selector_tier', c_int32),
        ('attractor_xyz', c_double * 3),
        ('Gamma_N', c_double),
        ('volume', c_double),
        ('G_mc', c_double),
        ('K_mc', c_double),
        ('L_mc', c_double),
        ('component_sum_N_diff', c_double),
        ('n_species', c_int32),
        ('species', AIMMCSpeciesBasin * AIM_MC_MAX_SPECIES),
    ]


class AIMMCReport(ctypes.Structure):
    _fields_ = [
        ('selector_tier', c_int32),
        ('n_basins', c_int32),
        ('n_unconverged_basins', c_int32),
        ('n_species', c_int32),
        ('n_sample_points', c_int32),
        ('sum_Gamma_N', c_double),
        ('ref_Gamma_N', c_double),
        ('closure_residual_Gamma_N', c_double),
        ('sum_N_species', c_double * AIM_MC_MAX_SPECIES),
        ('ref_N_species', c_double * AIM_MC_MAX_SPECIES),
        ('sum_L_species', c_double * AIM_MC_MAX_SPECIES),
        ('sum_L_mc', c_double),
        ('bk_report', AIMDensityBasinsReport),
    ]


# ---------------------------------------------------------------------------
# Lazy Load & Bind libaim.so (optional build via -DENABLE_AIM=ON)
# ---------------------------------------------------------------------------

_p_i32 = POINTER(c_int32)
_p_f64 = POINTER(c_double)

_libaim = None
_libaim_lock = threading.Lock()


def _bind_libaim(dll):
    # 1. Version & metadata
    dll.aim_version_major.argtypes = []
    dll.aim_version_major.restype = c_int32
    dll.aim_version_minor.argtypes = []
    dll.aim_version_minor.restype = c_int32
    dll.aim_version_patch.argtypes = []
    dll.aim_version_patch.restype = c_int32
    dll.aim_has_openmp.argtypes = []
    dll.aim_has_openmp.restype = c_int32
    dll.aim_linalg_tier.argtypes = []
    dll.aim_linalg_tier.restype = c_int32
    dll.aim_shell_ncomp.argtypes = [c_int32, c_int32]
    dll.aim_shell_ncomp.restype = c_int32

    dll.aim_keith_type_to_lxyz.argtypes = [c_int32, _p_i32]
    dll.aim_keith_type_to_lxyz.restype = c_int32
    dll.aim_lxyz_to_keith_type.argtypes = [c_int32, c_int32, c_int32]
    dll.aim_lxyz_to_keith_type.restype = c_int32

    # Context
    dll.aim_ctx_create.argtypes = [c_int32, c_int32]
    dll.aim_ctx_create.restype = c_void_p
    dll.aim_ctx_backend.argtypes = [c_void_p]
    dll.aim_ctx_backend.restype = c_int32
    dll.aim_ctx_num_threads.argtypes = [c_void_p]
    dll.aim_ctx_num_threads.restype = c_int32
    dll.aim_ctx_destroy.argtypes = [c_void_p]
    dll.aim_ctx_destroy.restype = None

    # 3. Wavefunctions, AIM-WFX-3.0 & AIM HDF5
    dll.aim_wfn_create_gto.argtypes = [
        c_int32, _p_f64, _p_f64,
        c_int32, _p_i32, _p_i32, _p_i32, _p_f64, _p_f64,
        c_int32, c_int32, c_int32, _p_f64, _p_f64,
    ]
    dll.aim_wfn_create_gto.restype = c_void_p

    dll.aim_wfn_create_raw_prims.argtypes = [
        c_int32, _p_f64, _p_f64,
        c_int32, _p_i32, _p_i32, _p_i32, _p_f64,
        c_int32, _p_f64, _p_f64, _p_f64,
        c_int32, _p_f64, _p_i32, _p_i32,
    ]
    dll.aim_wfn_create_raw_prims.restype = c_void_p

    dll.aim_wfn_from_geometry.argtypes = [
        c_void_p, c_int32, _p_f64, _p_f64, c_int32, c_int32, _p_f64,
    ]
    dll.aim_wfn_from_geometry.restype = c_void_p

    dll.aim_wfn_set_edf_primitives.argtypes = [
        c_void_p, c_int32, _p_i32, _p_i32, _p_f64, _p_f64,
    ]
    dll.aim_wfn_set_edf_primitives.restype = c_int32

    dll.aim_wfn_set_cumulant_modes.argtypes = [c_void_p, c_int32, _p_f64, _p_f64]
    dll.aim_wfn_set_cumulant_modes.restype = c_int32
    dll.aim_wfn_set_1e_exact_cumulant.argtypes = [c_void_p]
    dll.aim_wfn_set_1e_exact_cumulant.restype = c_int32
    dll.aim_wfn_set_rhf_exchange_cumulant.argtypes = [c_void_p]
    dll.aim_wfn_set_rhf_exchange_cumulant.restype = c_int32

    dll.aim_wfn_set_active_2rdm.argtypes = [
        c_void_p, c_int32, _p_i32, c_int32, _p_i32, _p_f64, _p_f64, _p_f64,
    ]
    dll.aim_wfn_set_active_2rdm.restype = c_int32

    dll.aim_wfn_load_file.argtypes = [c_char_p, _p_i32, _p_f64, _p_i32, _p_i32]
    dll.aim_wfn_load_file.restype = c_void_p
    dll.aim_wfn_load_wfx.argtypes = [c_char_p, _p_i32]
    dll.aim_wfn_load_wfx.restype = c_void_p

    dll.aim_wfn_write_wide_wfn.argtypes = [c_void_p, c_char_p]
    dll.aim_wfn_write_wide_wfn.restype = c_int32
    dll.aim_wfn_write_wfx3.argtypes = [c_void_p, c_char_p]
    dll.aim_wfn_write_wfx3.restype = c_int32

    dll.aim_has_hdf5.argtypes = []
    dll.aim_has_hdf5.restype = c_int32
    dll.aim_wfx_to_h5.argtypes = [c_char_p, c_char_p]
    dll.aim_wfx_to_h5.restype = c_int32
    dll.aim_h5_to_wfx.argtypes = [c_char_p, c_char_p]
    dll.aim_h5_to_wfx.restype = c_int32

    dll.aim_wfn_nao.argtypes = [c_void_p]
    dll.aim_wfn_nao.restype = c_int32
    dll.aim_wfn_natoms.argtypes = [c_void_p]
    dll.aim_wfn_natoms.restype = c_int32
    dll.aim_wfn_nelec.argtypes = [c_void_p]
    dll.aim_wfn_nelec.restype = c_double
    dll.aim_wfn_destroy.argtypes = [c_void_p]
    dll.aim_wfn_destroy.restype = None

    # 4 & 5. Integrals & Density Jets
    dll.aim_md_int1e.argtypes = [c_void_p, _p_f64, _p_f64, _p_f64]
    dll.aim_md_int1e.restype = c_int32
    dll.aim_md_int2e_full.argtypes = [c_void_p, c_void_p, _p_f64]
    dll.aim_md_int2e_full.restype = c_int32

    dll.aim_eval_ao_jet.argtypes = [c_void_p, _p_f64, c_int32, _p_f64]
    dll.aim_eval_ao_jet.restype = c_int32

    dll.aim_eval_density_batch.argtypes = [
        c_void_p, c_void_p, c_int64, _p_f64, c_int32, c_int32,
        _p_f64, _p_f64, _p_f64, _p_f64, _p_f64, _p_f64,
    ]
    dll.aim_eval_density_batch.restype = c_int32

    # 6. Critical points & bond paths
    dll.aim_refine_and_certify_cp.argtypes = [
        c_void_p, _p_f64, c_double, POINTER(AIMCP),
    ]
    dll.aim_refine_and_certify_cp.restype = c_int32

    dll.aim_certify_cp_flat.argtypes = [c_void_p, _p_f64, c_double, _p_f64]
    dll.aim_certify_cp_flat.restype = c_int32

    dll.aim_find_critical_points.argtypes = [
        c_void_p, c_void_p, c_int32, POINTER(AIMCP), _p_i32, _p_i32,
    ]
    dll.aim_find_critical_points.restype = c_int32

    dll.aim_trace_bond_path.argtypes = [
        c_void_p, _p_f64, c_int32, c_double, c_int32, _p_f64, _p_i32,
    ]
    dll.aim_trace_bond_path.restype = c_int32

    dll.aim_spacetime_sylvester_4d.argtypes = [_p_f64, c_double, _p_i32]
    dll.aim_spacetime_sylvester_4d.restype = c_int32

    # 7. Maxwell fields
    dll.aim_eval_maxwell_fields_batch.argtypes = [
        c_void_p, c_void_p, c_int64, _p_f64, c_int32,
        _p_f64, _p_f64, _p_f64, _p_f64, _p_f64,
    ]
    dll.aim_eval_maxwell_fields_batch.restype = c_int32

    # 8. Basin + IQA integration
    dll.aim_integrate_basins_sym.argtypes = [
        c_void_p, c_void_p, c_int32, c_int32, c_int32, c_int32,
        c_int32, c_int32, POINTER(AIMAtomResult), _p_i32, _p_f64, _p_f64,
    ]
    dll.aim_integrate_basins_sym.restype = c_int32

    dll.aim_wfn_xc_info.argtypes = [c_void_p, _p_i32, _p_f64, _p_f64]
    dll.aim_wfn_xc_info.restype = c_int32

    # host adapter (lib/aim/aim_host_basins.c): every atom integrated by itself
    # with tol_E = 3e-4, keeping each basin's convergence report
    dll.aim_host_integrate_basins.argtypes = [
        c_void_p, c_void_p, _p_f64, _p_f64, c_int32, c_int32, c_int32, c_int32,
        c_int32, c_int32, POINTER(AIMAtomResult), _p_i32, _p_f64, _p_f64,
        _p_f64, _p_i32,
    ]
    dll.aim_host_integrate_basins.restype = c_int32

    dll.aim_integrate_basins.argtypes = [
        c_void_p, c_void_p, c_int32, c_int32, c_int32, c_int32,
        POINTER(AIMAtomResult), _p_f64, _p_f64,
    ]
    dll.aim_integrate_basins.restype = c_int32

    dll.aim_integrate_basins_flat.argtypes = [
        c_void_p, c_void_p, c_int32, c_int32, c_int32, c_int32, _p_f64, _p_f64,
    ]
    dll.aim_integrate_basins_flat.restype = c_int32

    # 9. Periodic solids & Auto-k
    dll.aim_select_kgrid_auto.argtypes = [
        c_int32, _p_f64, _p_f64, c_int32, _p_i32, _p_i32,
    ]
    dll.aim_select_kgrid_auto.restype = c_int32

    dll.aim_crystal_create_bcc_li.argtypes = [c_double, c_int32]
    dll.aim_crystal_create_bcc_li.restype = c_void_p
    dll.aim_crystal_create_rocksalt_lih.argtypes = [c_double, c_int32]
    dll.aim_crystal_create_rocksalt_lih.restype = c_void_p
    dll.aim_crystal_model_from_geometry.argtypes = [c_int32, _p_f64, _p_f64, _p_f64]
    dll.aim_crystal_model_from_geometry.restype = c_void_p

    dll.aim_crystal_kgrid_info.argtypes = [
        c_void_p, _p_i32, _p_i32, _p_i32, _p_f64, _p_i32,
    ]
    dll.aim_crystal_kgrid_info.restype = c_int32
    dll.aim_crystal_destroy.argtypes = [c_void_p]
    dll.aim_crystal_destroy.restype = None

    dll.aim_crystal_eval_density_batch.argtypes = [
        c_void_p, c_void_p, c_int64, _p_f64, c_int32,
        _p_f64, _p_f64, _p_f64, _p_f64,
    ]
    dll.aim_crystal_eval_density_batch.restype = c_int32

    dll.aim_crystal_verify_ws_zero_flux.argtypes = [c_void_p, c_int32, _p_f64]
    dll.aim_crystal_verify_ws_zero_flux.restype = c_int32

    dll.aim_crystal_torus_topology.argtypes = [c_void_p, _p_i32, _p_i32]
    dll.aim_crystal_torus_topology.restype = c_int32

    dll.aim_crystal_integrate_cell_flat.argtypes = [
        c_void_p, c_void_p, c_int32, c_int32, c_int32, c_int32, _p_f64, _p_f64,
    ]
    dll.aim_crystal_integrate_cell_flat.restype = c_int32

    # 10. Multicomponent Non-BO State (ga_lchem.h)
    dll.aim_mc_state_create.argtypes = [c_char_p, c_int32, _p_i32]
    dll.aim_mc_state_create.restype = c_void_p

    dll.aim_mc_state_load_file.argtypes = [c_char_p, _p_i32]
    dll.aim_mc_state_load_file.restype = c_void_p

    dll.aim_mc_state_load_buffer.argtypes = [c_char_p, c_size_t, _p_i32]
    dll.aim_mc_state_load_buffer.restype = c_void_p

    dll.aim_mc_state_destroy.argtypes = [c_void_p]
    dll.aim_mc_state_destroy.restype = None

    dll.aim_mc_state_attach_electrons_wfn.argtypes = [c_void_p, c_void_p]
    dll.aim_mc_state_attach_electrons_wfn.restype = c_int32

    dll.aim_mc_state_add_species_gto.argtypes = [
        c_void_p, c_char_p, c_double, c_double, c_double, c_int32, c_double,
        c_int32, _p_f64, _p_i32, _p_f64, c_int32, _p_f64, _p_f64, _p_f64,
    ]
    dll.aim_mc_state_add_species_gto.restype = c_int32

    dll.aim_mc_state_set_species_ea_2rdm.argtypes = [
        c_void_p, c_int32, c_int32, c_int32, _p_f64,
    ]
    dll.aim_mc_state_set_species_ea_2rdm.restype = c_int32

    dll.aim_mc_state_get_info.argtypes = [c_void_p, POINTER(AIMMCStateInfo)]
    dll.aim_mc_state_get_info.restype = c_int32

    dll.aim_mc_state_get_species_info.argtypes = [c_void_p, c_int32, POINTER(AIMMCSpeciesInfo)]
    dll.aim_mc_state_get_species_info.restype = c_int32

    dll.aim_mc_state_eval_point.argtypes = [
        c_void_p, _p_f64, _p_f64, _p_f64, _p_f64, _p_f64, _p_f64, _p_f64,
    ]
    dll.aim_mc_state_eval_point.restype = c_int32

    dll.aim_mc_integrate_basins.argtypes = [
        c_void_p, c_void_p, POINTER(AIMCPSearchOptions), POINTER(AIMBasinFlowOptions),
        c_int32, POINTER(AIMMCBasinResult), POINTER(AIMMCReport),
    ]
    dll.aim_mc_integrate_basins.restype = c_int32


def _ensure_libaim():
    global _libaim
    if _libaim is not None:
        return _libaim
    with _libaim_lock:
        if _libaim is not None:
            return _libaim
        try:
            lib_dir = os.path.dirname(os.path.abspath(lib.__file__))
            dll = np.ctypeslib.load_library('libaim', lib_dir)
        except OSError:
            return None
        _bind_libaim(dll)
        _libaim = dll
        return _libaim


def has_direct_libaim():
    '''Return True if the optional compiled ``libaim`` C17 shared library is available.'''
    return _ensure_libaim() is not None


def _require_libaim():
    dll = _ensure_libaim()
    if dll is None:
        raise RuntimeError(
            'Direct libaim C17 bridge is not built; reconfigure pyscf/lib with '
            '-DENABLE_AIM=ON or use pyscf.tools.wfx_format / pyscf.tools.aimh5_format'
        )
    return dll


# ---------------------------------------------------------------------------
# Low-Level Utility Wrappers
# ---------------------------------------------------------------------------

def _as_f64_ptr(arr):
    if arr is None:
        return None
    a = np.ascontiguousarray(arr, dtype=np.float64)
    return a, a.ctypes.data_as(_p_f64)


def _as_i32_ptr(arr):
    if arr is None:
        return None
    a = np.ascontiguousarray(arr, dtype=np.int32)
    return a, a.ctypes.data_as(_p_i32)


def get_version():
    '''Return ``(major, minor, patch)`` version tuple of ``libaim``.'''
    dll = _require_libaim()
    return (
        int(dll.aim_version_major()),
        int(dll.aim_version_minor()),
        int(dll.aim_version_patch()),
    )


def has_openmp():
    '''Return True if ``libaim`` was compiled with OpenMP support.'''
    return bool(_require_libaim().aim_has_openmp())


def has_hdf5():
    '''Return True if ``libaim`` was compiled with HDF5 support.'''
    return bool(_require_libaim().aim_has_hdf5())


def linalg_tier():
    '''Return active linear-algebra tier (`0`: C17 internal, `1`: Fetch LAPACK, `2`: System BLAS/LAPACK).'''
    return int(_require_libaim().aim_linalg_tier())


def keith_type_to_lxyz_c(ptype):
    '''Query ``aim_keith_type_to_lxyz`` in ``libaim.so`` for ``ptype`` in ``1..84``.'''
    dll = _require_libaim()
    out = np.zeros(3, dtype=np.int32)
    rc = int(dll.aim_keith_type_to_lxyz(int(ptype), out.ctypes.data_as(_p_i32)))
    if rc != AIM_OK:
        raise ValueError(f'aim_keith_type_to_lxyz({ptype}) failed with code {rc}')
    return (int(out[0]), int(out[1]), int(out[2]))


def lxyz_to_keith_type_c(lx, ly, lz):
    '''Query ``aim_lxyz_to_keith_type`` in ``libaim.so``.'''
    dll = _require_libaim()
    rc = int(dll.aim_lxyz_to_keith_type(int(lx), int(ly), int(lz)))
    if rc < 1:
        raise ValueError(f'aim_lxyz_to_keith_type({lx}, {ly}, {lz}) failed with code {rc}')
    return rc


def select_kgrid_auto(atom_xyz_bohr, lattice_bohr, is_metallic=False):
    r'''Invoke ``aim_select_kgrid_auto`` to infer periodicity
    :math:`d \in \{0, 1, 2, 3\}` (assigning :math:`N_j = 1` along zero or
    vacuum axes with gap :math:`> 12\;\mathrm{bohr}`) and symmetry-preserving
    :math:`\Gamma`-centered :math:`k`-counts (`R_k = 30` bohr for insulators,
    `R_k = 50` bohr for metals).

    Returns:
        dict with ``{'dim_periodic': int, 'nk': (nx, ny, nz), 'n_kpts': int}``.
    '''
    dll = _require_libaim()
    xyz = np.atleast_2d(np.asarray(atom_xyz_bohr, dtype=np.float64))
    if xyz.size == 0:
        n_atoms = 0
        xyz_p = None
    else:
        xyz = np.ascontiguousarray(xyz.reshape(-1, 3), dtype=np.float64)
        n_atoms = int(xyz.shape[0])
        xyz_p = xyz.ctypes.data_as(_p_f64)

    if lattice_bohr is None:
        lat_p = None
        lat_keep = None
    else:
        lat_keep = np.ascontiguousarray(np.asarray(lattice_bohr, dtype=np.float64).reshape(3, 3))
        lat_p = lat_keep.ctypes.data_as(_p_f64)

    dim_out = c_int32(0)
    nk_out = np.ones(3, dtype=np.int32)
    rc = int(dll.aim_select_kgrid_auto(
        n_atoms,
        xyz_p,
        lat_p,
        1 if is_metallic else 0,
        ctypes.byref(dim_out),
        nk_out.ctypes.data_as(_p_i32),
    ))
    _ = lat_keep
    if rc != AIM_OK:
        raise RuntimeError(f'aim_select_kgrid_auto failed with status {rc}')
    nk_tuple = (int(nk_out[0]), int(nk_out[1]), int(nk_out[2]))
    return {
        'dim_periodic': int(dim_out.value),
        'nk': nk_tuple,
        'n_kpts': int(nk_tuple[0] * nk_tuple[1] * nk_tuple[2]),
    }


def _cp_struct_to_dict(cp):
    return {
        'xyz': np.array([cp.xyz[0], cp.xyz[1], cp.xyz[2]], dtype=np.float64),
        'rho': float(cp.rho),
        'grad_norm': float(cp.grad_norm),
        'hess_eig': np.array([cp.hess_eig[0], cp.hess_eig[1], cp.hess_eig[2]], dtype=np.float64),
        'laplacian': float(cp.laplacian),
        'krawczyk_radius': float(cp.krawczyk_radius),
        'rank': int(cp.rank),
        'signature': int(cp.signature),
        'type': int(cp.type),
        'type_name': _CP_TYPE_NAMES.get(int(cp.type), 'unknown'),
        'local_test_passed': bool(cp.local_test_passed),
    }


def _atom_struct_to_dict(ar):
    return {
        'atom_index': int(ar.atom_index),
        'Z': float(ar.nuclear_charge),
        'center': np.array([ar.center[0], ar.center[1], ar.center[2]], dtype=np.float64),
        'N': float(ar.N),
        'q': float(ar.q),
        'dipole': np.array([ar.dipole[0], ar.dipole[1], ar.dipole[2]], dtype=np.float64),
        'volume': float(ar.volume),
        'G': float(ar.G),
        'K': float(ar.K),
        'L': float(ar.L),
        'E_virial': float(ar.E_virial),
        'V_IQA': float(ar.V_IQA),
        'E_IQA': float(ar.E_IQA),
        'dV_surf': float(ar.dV_surf),
        'lambda_loc': float(ar.lambda_loc),
    }


# ---------------------------------------------------------------------------
# Reentrant Execution Context Wrapper
# ---------------------------------------------------------------------------

class AIMContext:
    '''RAII wrapper around ``aim_ctx *``.'''

    def __init__(self, backend=AIM_EXEC_OPENMP, n_threads=0):
        dll = _require_libaim()
        if backend == AIM_EXEC_OPENMP and not has_openmp():
            backend = AIM_EXEC_OSTHREAD
        if n_threads <= 0:
            n_threads = int(lib.num_threads())
        self._ptr = dll.aim_ctx_create(int(backend), int(n_threads))
        if not self._ptr:
            raise MemoryError('aim_ctx_create returned NULL')

    @property
    def ptr(self):
        return self._ptr

    @property
    def backend(self):
        return int(_require_libaim().aim_ctx_backend(self._ptr)) if self._ptr else -1

    @property
    def num_threads(self):
        return int(_require_libaim().aim_ctx_num_threads(self._ptr)) if self._ptr else 0

    def close(self):
        if getattr(self, '_ptr', None):
            dll = _ensure_libaim()
            if dll is not None:
                dll.aim_ctx_destroy(self._ptr)
            self._ptr = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()


# ---------------------------------------------------------------------------
# Periodic Crystal Wrapper (aim_crystal *)
# ---------------------------------------------------------------------------

def _crystal_refusal(call, a_bohr, refused_a):
    if not (np.isfinite(a_bohr) and a_bohr > 0.0):
        why = ('the lattice constant is not a positive finite number (a lattice of zero '
               'volume, such as a slab or a wire, gives zero)')
    elif a_bohr <= refused_a:
        why = (f'the lattice sums of the model would be cut short for a <= {refused_a} bohr; '
               'libaim refuses such cells and builds no default cell in their place')
    else:
        why = 'the model could not be built'
    return f'{call} returned NULL for a = {a_bohr:.6f} bohr: {why}'


def _warn_large_rocksalt(a_bohr):
    if a_bohr > _ROCKSALT_LIH_MAX_A:
        warnings.warn(
            f'AIM rock-salt LiH at a = {a_bohr:.4f} bohr: above 22/sqrt(3) = 12.70 bohr the '
            'lattice sums drop hydrogen images and the basin populations are wrong',
            RuntimeWarning, stacklevel=3)


class AIMCrystal:
    '''Wrapper around ``aim_crystal *`` for periodic Bloch solids, Wigner-Seitz
    zero-flux verification, 3-torus topology, and cell basin integration.
    '''

    def __init__(self, ptr, ctx=None, n_basis_atoms=1):
        if not ptr:
            raise RuntimeError('Failed to construct aim_crystal handle (NULL)')
        self._ptr = ptr
        self._ctx = ctx if ctx is not None else AIMContext()
        self.n_basis_atoms = int(n_basis_atoms)

    @classmethod
    def create_bcc_li(cls, a_bohr=6.597, nk_mp=AIM_KGRID_AUTO, ctx=None):
        '''Built-in BCC lithium model with conventional lattice constant ``a_bohr``.
        Raises RuntimeError where ``libaim`` refuses the cell: ``a_bohr`` not a
        positive finite number, or ``a_bohr <= 5.728312``.
        '''
        dll = _require_libaim()
        ptr = dll.aim_crystal_create_bcc_li(float(a_bohr), int(nk_mp))
        if not ptr:
            raise RuntimeError(_crystal_refusal(
                'aim_crystal_create_bcc_li', float(a_bohr), _BCC_LI_REFUSED_A))
        return cls(ptr, ctx=ctx, n_basis_atoms=1)

    @classmethod
    def create_rocksalt_lih(cls, a_bohr=7.716, nk_mp=AIM_KGRID_AUTO, ctx=None):
        '''Built-in rock-salt LiH model with conventional lattice constant ``a_bohr``.
        Raises RuntimeError where ``libaim`` refuses the cell: ``a_bohr`` not a
        positive finite number, or ``a_bohr <= 7.137742``.  Above 12.70 bohr the
        populations are wrong and a RuntimeWarning is issued.
        '''
        dll = _require_libaim()
        ptr = dll.aim_crystal_create_rocksalt_lih(float(a_bohr), int(nk_mp))
        if not ptr:
            raise RuntimeError(_crystal_refusal(
                'aim_crystal_create_rocksalt_lih', float(a_bohr), _ROCKSALT_LIH_REFUSED_A))
        _warn_large_rocksalt(float(a_bohr))
        return cls(ptr, ctx=ctx, n_basis_atoms=2)

    @classmethod
    def from_geometry(cls, atomic_Z, atom_xyz_bohr, lattice_bohr, ctx=None):
        '''One of the two built-in crystal models: BCC Li for one atom, rock-salt LiH
        otherwise, with the lattice constant ``(2V)^(1/3)`` or ``(4V)^(1/3)`` from
        the cell volume ``V``.  The atoms and the cell shape are not used (a
        RuntimeWarning is issued when they are not those of the model).  Raises
        RuntimeError where ``libaim`` refuses the cell: a cell too small for the
        model, or a lattice of zero volume (a slab or a wire).
        '''
        dll = _require_libaim()
        z_arr, z_p = _as_f64_ptr(atomic_Z)
        xyz_arr, xyz_p = _as_f64_ptr(np.asarray(atom_xyz_bohr, dtype=np.float64).reshape(-1, 3))
        lat_arr, lat_p = _as_f64_ptr(np.asarray(lattice_bohr, dtype=np.float64).reshape(3, 3))
        n_at = int(z_arr.size)
        ptr = dll.aim_crystal_model_from_geometry(n_at, z_p, xyz_p, lat_p)
        _ = (z_arr, xyz_arr, lat_arr)
        n_bas = 1 if n_at == 1 else 2
        volume = abs(float(np.linalg.det(lat_arr.reshape(3, 3))))
        a_model = float(np.cbrt((2.0 if n_at == 1 else 4.0) * volume))
        if not ptr:
            raise RuntimeError(_crystal_refusal(
                'aim_crystal_model_from_geometry', a_model,
                _BCC_LI_REFUSED_A if n_at == 1 else _ROCKSALT_LIH_REFUSED_A))
        z_model = [3] if n_at == 1 else [1, 3]
        if sorted(int(round(z)) for z in z_arr.ravel()) != z_model:
            warnings.warn(
                'AIM: the crystal handle is libaim\'s built-in '
                f'{"BCC Li" if n_at == 1 else "rock-salt LiH"} model at a = {a_model:.4f} bohr '
                'from the cell volume; the given atoms are not used', RuntimeWarning, stacklevel=2)
        if n_at > 1:
            _warn_large_rocksalt(a_model)
        return cls(ptr, ctx=ctx, n_basis_atoms=n_bas)

    def kgrid_info(self):
        dll = _require_libaim()
        dim_p = c_int32(0)
        nk_xyz = np.zeros(3, dtype=np.int32)
        nk_tot = c_int32(0)
        gap_ha = c_double(0.0)
        is_met = c_int32(0)
        rc = int(dll.aim_crystal_kgrid_info(
            self._ptr,
            ctypes.byref(dim_p),
            nk_xyz.ctypes.data_as(_p_i32),
            ctypes.byref(nk_tot),
            ctypes.byref(gap_ha),
            ctypes.byref(is_met),
        ))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_crystal_kgrid_info failed ({rc})')
        return {
            'dim_periodic': int(dim_p.value),
            'nk': (int(nk_xyz[0]), int(nk_xyz[1]), int(nk_xyz[2])),
            'n_kpts': int(nk_tot.value),
            'band_gap_ha': float(gap_ha.value),
            'is_metallic': bool(is_met.value),
        }

    def eval_density(self, coords_bohr, deriv=2):
        dll = _require_libaim()
        pts = np.ascontiguousarray(np.atleast_2d(coords_bohr), dtype=np.float64)
        n_pts = int(pts.shape[0])
        rho = np.zeros(n_pts, dtype=np.float64)
        grad = np.zeros((n_pts, 3), dtype=np.float64) if deriv >= 1 else None
        hess = np.zeros((n_pts, 3, 3), dtype=np.float64) if deriv >= 2 else None
        lap = np.zeros(n_pts, dtype=np.float64) if deriv >= 2 else None

        rc = int(dll.aim_crystal_eval_density_batch(
            self._ctx.ptr,
            self._ptr,
            n_pts,
            pts.ctypes.data_as(_p_f64),
            int(deriv),
            rho.ctypes.data_as(_p_f64),
            grad.ctypes.data_as(_p_f64) if grad is not None else None,
            hess.ctypes.data_as(_p_f64) if hess is not None else None,
            lap.ctypes.data_as(_p_f64) if lap is not None else None,
        ))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_crystal_eval_density_batch failed ({rc})')
        return {'rho': rho, 'grad': grad, 'hess': hess, 'laplacian': lap}

    def verify_ws_zero_flux(self, n_grid_per_face=9):
        dll = _require_libaim()
        flux2 = np.zeros(2, dtype=np.float64)
        rc = int(dll.aim_crystal_verify_ws_zero_flux(
            self._ptr, int(n_grid_per_face), flux2.ctypes.data_as(_p_f64)
        ))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_crystal_verify_ws_zero_flux failed ({rc})')
        return {'max_flux_111': float(flux2[0]), 'max_flux_100': float(flux2[1])}

    def torus_topology(self):
        '''Critical points per primitive cell, ``chi = n - b + r - c``.  Raises
        RuntimeError (status -8, nothing computed) where the cubic group does not
        map the lattice, the atoms and the k set, with its weights and band
        occupations, onto themselves (a rock-salt cell with an even number of k
        points per axis, for instance).  A RuntimeWarning is issued when ``chi`` is
        not 0, which happens for large cells: the counts are then wrong.
        '''
        dll = _require_libaim()
        nbrc = np.zeros(4, dtype=np.int32)
        euler = c_int32(0)
        rc = int(dll.aim_crystal_torus_topology(
            self._ptr, nbrc.ctypes.data_as(_p_i32), ctypes.byref(euler)
        ))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_crystal_torus_topology failed, {_status_text(rc)}')
        if int(euler.value) != 0:
            warnings.warn(
                f'AIM crystal torus topology: chi = {int(euler.value)}, not 0; '
                'these critical points are wrong', RuntimeWarning, stacklevel=2)
        return {
            'counts_nbrc': (int(nbrc[0]), int(nbrc[1]), int(nbrc[2]), int(nbrc[3])),
            'n': int(nbrc[0]),
            'b': int(nbrc[1]),
            'r': int(nbrc[2]),
            'c': int(nbrc[3]),
            'euler': int(euler.value),
        }

    def integrate_cell(self, n_theta=20, n_phi=40, n_rad=32, sym_mode=AIM_SYM_MAXIMAL):
        '''Basins of the atoms of the primitive cell.  ``AIM_SYM_MAXIMAL`` uses
        one octant times eight only where the cubic group passes the tests of
        :meth:`torus_topology`; otherwise both modes integrate the full sphere and
        ``r_bcp`` is NaN.
        '''
        dll = _require_libaim()
        atoms_flat = np.zeros((self.n_basis_atoms, 8), dtype=np.float64)
        summary = np.zeros(3, dtype=np.float64)
        rc = int(dll.aim_crystal_integrate_cell_flat(
            self._ctx.ptr,
            self._ptr,
            int(n_theta),
            int(n_phi),
            int(n_rad),
            int(sym_mode),
            atoms_flat.ctypes.data_as(_p_f64),
            summary.ctypes.data_as(_p_f64),
        ))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_crystal_integrate_cell_flat failed, {_status_text(rc)}')
        atoms = []
        for ia in range(self.n_basis_atoms):
            row = atoms_flat[ia]
            atoms.append({
                'atom_index': ia,
                'Z': float(row[0]),
                'N': float(row[1]),
                'q': float(row[2]),
                'volume': float(row[3]),
                'G': float(row[4]),
                'K': float(row[5]),
                'L': float(row[6]),
                'r_bcp': float(row[7]),
            })
        return {
            'atoms': atoms,
            'N_closure_error': float(summary[0]),
            'sum_L': float(summary[1]),
            'max_abs_L': float(summary[2]),
        }

    def close(self):
        if getattr(self, '_ptr', None):
            dll = _ensure_libaim()
            if dll is not None:
                dll.aim_crystal_destroy(self._ptr)
            self._ptr = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()


# ---------------------------------------------------------------------------
# Internal Wavefunction Extraction Helpers
# ---------------------------------------------------------------------------

def _merge_large_and_small_primitives(
    prim_c_L, prim_t_L, prim_e_L, quat_L,
    prim_c_S, prim_t_S, prim_e_S, quat_S,
):
    '''Embed Large- and Small-component primitives into a single deduplicated
    primitive table without mixing Large and Small spinor subspaces (`C^2_L (+) C^2_S`).
    '''
    key_map = {}
    all_c, all_t, all_e = [], [], []

    def _reg(c_arr, t_arr, e_arr):
        idx_out = np.empty(c_arr.size, dtype=np.intp)
        for k in range(c_arr.size):
            key = (int(c_arr[k]), int(t_arr[k]), f'{float(e_arr[k]):.14e}')
            pos = key_map.get(key)
            if pos is None:
                pos = len(all_c)
                key_map[key] = pos
                all_c.append(int(c_arr[k]))
                all_t.append(int(t_arr[k]))
                all_e.append(float(e_arr[k]))
            idx_out[k] = pos
        return idx_out

    idx_L = _reg(prim_c_L, prim_t_L, prim_e_L)
    has_S = (quat_S is not None and prim_e_S.size > 0)
    idx_S = _reg(prim_c_S, prim_t_S, prim_e_S) if has_S else None

    n_tot = len(all_c)
    n_sp = quat_L.shape[1]
    qL_emb = np.zeros((n_tot, n_sp, 4), dtype=np.float64)
    qL_emb[idx_L] = quat_L
    qS_emb = None
    if has_S:
        qS_emb = np.zeros((n_tot, n_sp, 4), dtype=np.float64)
        qS_emb[idx_S] = quat_S

    return (
        np.asarray(all_c, dtype=np.int64),
        np.asarray(all_t, dtype=np.int64),
        np.asarray(all_e, dtype=np.float64),
        qL_emb,
        qS_emb,
        idx_L,
    )


def _split_spinors_to_normalized_channels(nuc_coords, prim_c, prim_t, prim_e, quat_L, quat_S, occ_sp):
    '''Convert natural spinors `(quat_L, quat_S)` with occupations `occ_sp` into
    unit-normalized real channel rows `(C_rows, occ_rows)` so both `sum(occ_rows) == N_e`
    and `sum_row occ_row * |phi_row(r)|^2 == psi^+(r) psi(r)` hold to machine precision.
    '''
    S_prim = wfx_format.compute_raw_primitive_overlap(nuc_coords, prim_c, prim_t, prim_e)
    rows = []
    occs = []
    for k in range(occ_sp.size):
        nk = float(occ_sp[k])
        if nk <= 1e-15:
            continue
        blocks = [quat_L[:, k, c] for c in range(4)]
        if quat_S is not None:
            blocks.extend([quat_S[:, k, c] for c in range(4)])
        for vec in blocks:
            w_c = float(vec @ (S_prim @ vec))
            if w_c > 1e-16:
                rows.append(vec / np.sqrt(w_c))
                occs.append(nk * w_c)
    if not rows:
        rows.append(np.zeros(prim_e.size, dtype=np.float64))
        occs.append(0.0)
    return np.vstack(rows), np.asarray(occs, dtype=np.float64)


def _build_full_spinor_1rdm_2rdm_from_krgasscf(mc, g1_act, g2_act):
    '''Assemble the full occupied `(2*(ncore+nact))` spinor 1-RDM and chemist 2-RDM.'''
    nc_sp = 2 * int(mc.ncore_pairs)
    na_sp = 2 * int(mc.nact_pairs)
    nocc_sp = nc_sp + na_sp

    D1 = np.zeros((nocc_sp, nocc_sp), dtype=np.complex128)
    G2 = np.zeros((nocc_sp, nocc_sp, nocc_sp, nocc_sp), dtype=np.complex128)

    if nc_sp > 0:
        eye_c = np.eye(nc_sp, dtype=np.complex128)
        D1[:nc_sp, :nc_sp] = eye_c
        G2[:nc_sp, :nc_sp, :nc_sp, :nc_sp] = (
            np.einsum('ij,kl->ijkl', eye_c, eye_c) - np.einsum('il,kj->ijkl', eye_c, eye_c)
        )
    if na_sp > 0:
        c_sl = slice(0, nc_sp)
        a_sl = slice(nc_sp, nocc_sp)
        D1[a_sl, a_sl] = g1_act
        G2[a_sl, a_sl, a_sl, a_sl] = g2_act
        if nc_sp > 0:
            eye_c = np.eye(nc_sp, dtype=np.complex128)
            cc_aa = np.einsum('ij,tu->ijtu', eye_c, g1_act)
            ca_ac = -np.einsum('ij,tu->ituj', eye_c, g1_act)
            G2[c_sl, c_sl, a_sl, a_sl] = cc_aa
            G2[a_sl, a_sl, c_sl, c_sl] = cc_aa.transpose(2, 3, 0, 1)
            G2[c_sl, a_sl, a_sl, c_sl] = ca_ac
            G2[a_sl, c_sl, c_sl, a_sl] = ca_ac.transpose(2, 3, 0, 1)
    return D1, G2


def _build_slater_uhf_exchange_modes(mo_a_prim_rows, occ_a, mo_b_prim_rows, occ_b):
    '''Exact alpha-alpha + beta-beta Slater exchange cumulant modes (`lambda = -n_i n_j`)
    for unrestricted / open-shell single-determinant wavefunctions.
    '''
    lams = []
    mats = []
    for rows, occs in ((mo_a_prim_rows, occ_a), (mo_b_prim_rows, occ_b)):
        n_sp = rows.shape[0]
        for i in range(n_sp):
            ni = float(occs[i])
            if ni <= 1e-12:
                continue
            ci = rows[i]
            for j in range(i, n_sp):
                nj = float(occs[j])
                if nj <= 1e-12:
                    continue
                cj = rows[j]
                fac = 1.0 if i == j else np.sqrt(2.0)
                lams.append(-ni * nj)
                mats.append(0.5 * fac * (np.outer(ci, cj) + np.outer(cj, ci)))
    if not lams:
        return np.zeros(0, dtype=np.float64), np.zeros((0, 0, 0), dtype=np.float64)
    return np.asarray(lams, dtype=np.float64), np.stack(mats, axis=0)


# ---------------------------------------------------------------------------
# Main AIM Class
# ---------------------------------------------------------------------------

class AIM:
    r'''Direct in-memory ``libaim`` wavefunction & AIM / 3D Punctured-Maxwell
    IQA analyzer for PySCF objects and wavefunction files.

    Supported ``mf_or_mc`` inputs:
      - ``scf.hf.RHF``, ``scf.rohf.ROHF``, ``scf.uhf.UHF``, ``dft.rks.RKS``, ``dft.uks.UKS``
      - ``scf.ghf.GHF``, ``x2c.SCF`` (`scf.X2C`), ``scf.dhf.DHF`` / ``scf.dhf.RDHF`` (`4c`)
      - ``fci`` solvers (`fci.FCI(mf).run()` or `(fcisolver, mf_or_mo)`)
      - ``mcscf.CASSCF`` / ``CASCI`` (single-root, ``state_average_``, and ``state_average_mix_``)
      - ``pyscf.mcscf.krgasscf.KRGASSCF`` / ``KRCASSCF`` / ``KRRASSCF`` / ``KUGASSCF``
      - Paths (`str` or `os.PathLike`) to `.wfn`, `.wwfn`, `.wfx`, `AIM-WFX-3.0`, or `.h5`/`.aimh5` files
    '''

    def __init__(
        self,
        mf_or_mc,
        state=None,
        use_2rdm=True,
        restore_ecp_edf=True,
        edf_primitives=None,
        mo_coeff=None,
        backend=AIM_EXEC_OPENMP,
        n_threads=0,
        _raw_ptr=None,
        _ctx=None,
    ):
        _require_libaim()
        self._ctx = _ctx if _ctx is not None else AIMContext(backend=backend, n_threads=n_threads)
        self._ptr = None
        self.mol = None
        self.source = mf_or_mc
        self.state = state
        self.use_2rdm = bool(use_2rdm)
        self.restore_ecp_edf = bool(restore_ecp_edf)
        self.edf_primitives = edf_primitives
        self.file_format = AIM_FMT_UNKNOWN
        self.orthonormality_error = 0.0
        self.permutation_repaired = False
        self.edf_info = None
        self._wfx_export_bundle = None
        self._pyscf_source = None
        self._nuclei = None

        if _raw_ptr is not None:
            self._ptr = _raw_ptr
            return

        if isinstance(mf_or_mc, (str, os.PathLike)):
            self._init_from_file(os.fspath(mf_or_mc))
            return

        if mo_coeff is not None and not isinstance(mf_or_mc, tuple):
            mf_or_mc = (mf_or_mc, mo_coeff)

        self._pyscf_source = mf_or_mc
        self._init_from_pyscf(
            mf_or_mc,
            state=state,
            use_2rdm=self.use_2rdm,
            restore_ecp_edf=restore_ecp_edf,
            edf_primitives=edf_primitives,
        )

    @classmethod
    def from_file(cls, path, backend=AIM_EXEC_OPENMP, n_threads=0):
        '''Load a `.wfn`, `Wide-WFN`, `.wfx`, `AIM-WFX-3.0`, or `AIM HDF5` file via `libaim`.'''
        return cls(path, backend=backend, n_threads=n_threads)

    def _init_from_file(self, path):
        dll = _require_libaim()
        fmt_c = c_int32(0)
        oerr_c = c_double(0.0)
        rep_c = c_int32(0)
        stat_c = c_int32(0)
        ptr = dll.aim_wfn_load_file(
            path.encode('utf-8'),
            ctypes.byref(fmt_c),
            ctypes.byref(oerr_c),
            ctypes.byref(rep_c),
            ctypes.byref(stat_c),
        )
        if not ptr or int(stat_c.value) != AIM_OK:
            raise RuntimeError(
                f'aim_wfn_load_file({path!r}) failed, {_status_text(int(stat_c.value))}'
            )
        self._ptr = ptr
        self.file_format = int(fmt_c.value)
        self.orthonormality_error = float(oerr_c.value)
        self.permutation_repaired = bool(rep_c.value)

    def _resolve_nuclear_charges_and_edf(self, mol, restore_ecp_edf, edf_primitives):
        if edf_primitives is not None:
            edf = dict(edf_primitives)
            if 'true_nuclear_charges' in edf and edf['true_nuclear_charges'] is not None:
                z_arr = np.asarray(edf['true_nuclear_charges'], dtype=np.float64)
            else:
                z_arr = np.array([
                    float(mol.atom_charge(ia) + (mol.atom_nelec_core(ia) if hasattr(mol, 'atom_nelec_core') else 0))
                    for ia in range(mol.natm)
                ], dtype=np.float64)
            return z_arr, edf

        has_ecp = bool(getattr(mol, 'has_ecp', lambda: False)())
        if restore_ecp_edf and has_ecp:
            edf = wfx_format.build_default_ecp_edf_primitives(mol)
            if edf is not None:
                return edf['true_nuclear_charges'], edf

        z_arr = np.asarray(mol.atom_charges(), dtype=np.float64)
        return z_arr, None

    def _attach_edf_if_present(self, edf):
        if edf is None or len(edf.get('exponents', [])) == 0:
            return
        dll = _require_libaim()
        c0_arr, c0_p = _as_i32_ptr(np.asarray(edf['centers'], dtype=np.int32) - 1)
        t_arr, t_p = _as_i32_ptr(edf['types'])
        e_arr, e_p = _as_f64_ptr(edf['exponents'])
        w_arr, w_p = _as_f64_ptr(edf['coefficients'])
        rc = int(dll.aim_wfn_set_edf_primitives(
            self._ptr, int(e_arr.size), c0_p, t_p, e_p, w_p
        ))
        _ = (c0_arr, t_arr, e_arr, w_arr)
        if rc != AIM_OK:
            raise RuntimeError(f'aim_wfn_set_edf_primitives failed ({rc})')
        self.edf_info = edf

    def _create_raw_prims_handle(
        self,
        atomic_Z,
        atom_xyz,
        prim_centers_1based,
        prim_types,
        prim_exps,
        mo_occ,
        mo_C_rowmajor,
        rdm1_mo_optional=None,
        check_unit_mos=1,
    ):
        dll = _require_libaim()
        z_arr, z_p = _as_f64_ptr(atomic_Z)
        xyz_arr, xyz_p = _as_f64_ptr(np.asarray(atom_xyz, dtype=np.float64).reshape(-1, 3))
        ctr0_arr, ctr0_p = _as_i32_ptr(np.asarray(prim_centers_1based, dtype=np.int32) - 1)
        typ_arr, typ_p = _as_i32_ptr(prim_types)
        lxyz_mat = np.array(
            [wfx_format.keith_type_to_lxyz(int(t)) for t in prim_types], dtype=np.int32
        )
        lxyz_arr, lxyz_p = _as_i32_ptr(lxyz_mat)
        exp_arr, exp_p = _as_f64_ptr(prim_exps)
        occ_arr, occ_p = _as_f64_ptr(mo_occ)
        C_arr, C_p = _as_f64_ptr(mo_C_rowmajor)
        if rdm1_mo_optional is not None:
            rdm_arr, rdm_p = _as_f64_ptr(rdm1_mo_optional)
        else:
            rdm_arr, rdm_p = None, None

        oerr_c = c_double(0.0)
        rep_c = c_int32(0)
        stat_c = c_int32(0)
        ptr = dll.aim_wfn_create_raw_prims(
            int(z_arr.size), z_p, xyz_p,
            int(exp_arr.size), ctr0_p, typ_p, lxyz_p, exp_p,
            int(occ_arr.size), occ_p, C_p, rdm_p,
            int(check_unit_mos),
            ctypes.byref(oerr_c),
            ctypes.byref(rep_c),
            ctypes.byref(stat_c),
        )
        _ = (z_arr, xyz_arr, ctr0_arr, typ_arr, lxyz_arr, exp_arr, occ_arr, C_arr, rdm_arr)
        if not ptr or int(stat_c.value) != AIM_OK:
            raise RuntimeError(
                f'aim_wfn_create_raw_prims failed, {_status_text(int(stat_c.value))}'
            )
        self._ptr = ptr
        self._nuclei = (z_arr.copy(), np.array(xyz_arr, dtype=np.float64).reshape(-1, 3))
        self.orthonormality_error = float(oerr_c.value)
        self.permutation_repaired = bool(rep_c.value)

    def _set_active_2rdm(
        self,
        n_inact,
        inact_idx,
        n_act,
        act_idx,
        ref_mo_C_rowmajor,
        rdm1_act,
        rdm2_act_chem,
    ):
        dll = _require_libaim()
        in_keep, in_p = (_as_i32_ptr(inact_idx) if inact_idx is not None else (None, None))
        ac_keep, ac_p = (_as_i32_ptr(act_idx) if act_idx is not None else (None, None))
        C_keep, C_p = (_as_f64_ptr(ref_mo_C_rowmajor) if ref_mo_C_rowmajor is not None else (None, None))
        d1_keep, d1_p = _as_f64_ptr(rdm1_act)
        p2_keep, p2_p = _as_f64_ptr(rdm2_act_chem)
        rc = int(dll.aim_wfn_set_active_2rdm(
            self._ptr,
            int(n_inact),
            in_p,
            int(n_act),
            ac_p,
            C_p,
            d1_p,
            p2_p,
        ))
        _ = (in_keep, ac_keep, C_keep, d1_keep, p2_keep)
        if rc != AIM_OK:
            raise RuntimeError(f'aim_wfn_set_active_2rdm failed, {_status_text(rc)}')

    def _set_cumulant_modes(self, lambdas, ao_mats):
        dll = _require_libaim()
        l_keep, l_p = _as_f64_ptr(lambdas)
        m_keep, m_p = _as_f64_ptr(ao_mats)
        rc = int(dll.aim_wfn_set_cumulant_modes(
            self._ptr, int(l_keep.size), l_p, m_p
        ))
        _ = (l_keep, m_keep)
        if rc != AIM_OK:
            raise RuntimeError(f'aim_wfn_set_cumulant_modes failed, {_status_text(rc)}')

    def _init_from_pyscf(self, obj, state, use_2rdm, restore_ecp_edf, edf_primitives):
        from pyscf.mcscf.krgasscf import KRGASSCF

        if isinstance(obj, tuple) and len(obj) == 2:
            fci_obj, ref_obj = obj
            self._init_from_fci(fci_obj, ref_obj, state, use_2rdm, restore_ecp_edf, edf_primitives)
            return

        if isinstance(obj, KRGASSCF):
            self._init_from_krgasscf(obj, state, use_2rdm, restore_ecp_edf, edf_primitives)
            return

        if isinstance(obj, mcscf.casci.CASBase):
            self._init_from_casscf(obj, state, use_2rdm, restore_ecp_edf, edf_primitives)
            return

        if isinstance(obj, fci.direct_spin1.FCISolver) or (
            hasattr(obj, 'ci') and hasattr(obj, 'make_rdm12') and not isinstance(obj, scf.hf.SCF)
        ):
            self._init_from_fci(obj, None, state, use_2rdm, restore_ecp_edf, edf_primitives)
            return

        if isinstance(obj, scf.hf.SCF) or hasattr(obj, 'mo_coeff'):
            self._init_from_scf(obj, use_2rdm, restore_ecp_edf, edf_primitives)
            return

        raise TypeError(f'Unsupported wavefunction object for AIM: {type(obj)!r}')

    def _init_from_casscf(self, mc, state, use_2rdm, restore_ecp_edf, edf_primitives):
        mol = mc.mol
        self.mol = mol
        atomic_Z, edf = self._resolve_nuclear_charges_and_edf(mol, restore_ecp_edf, edf_primitives)
        coords = mol.atom_coords()

        mo_coeff = np.asarray(mc.mo_coeff, dtype=np.float64)
        nao, nmo = mo_coeff.shape
        ncore = int(mc.ncore)
        ncas = int(mc.ncas)

        is_sa = isinstance(mc.ci, (list, tuple)) and hasattr(mc, 'weights')
        if is_sa:
            if hasattr(mc.fcisolver, 'states_make_rdm12'):
                dm1_list, dm2_list = mc.fcisolver.states_make_rdm12(mc.ci, ncas, mc.nelecas)
            else:
                pairs = [mc.fcisolver.make_rdm12(c, ncas, mc.nelecas) for c in mc.ci]
                dm1_list = [p[0] for p in pairs]
                dm2_list = [p[1] for p in pairs]

            if state is None:
                weights = np.asarray(mc.weights, dtype=np.float64)
                weights = weights / np.sum(weights)
                rdm1_act = np.einsum('k,kpq->pq', weights, dm1_list)
                rdm2_act = np.einsum('k,kpqrs->pqrs', weights, dm2_list)
                e_tot = float(np.dot(weights, mc.e_states)) if hasattr(mc, 'e_states') else float(mc.e_tot)
            else:
                rdm1_act = np.asarray(dm1_list[int(state)], dtype=np.float64)
                rdm2_act = np.asarray(dm2_list[int(state)], dtype=np.float64)
                e_tot = float(mc.e_states[int(state)]) if hasattr(mc, 'e_states') else float(mc.e_tot)
        else:
            ci_use = mc.ci[int(state)] if (state is not None and isinstance(mc.ci, (list, tuple))) else mc.ci
            rdm1_act, rdm2_act = mc.fcisolver.make_rdm12(ci_use, ncas, mc.nelecas)
            e_tot = float(mc.e_tot)

        rdm1_act = 0.5 * (np.asarray(rdm1_act, dtype=np.float64) + np.asarray(rdm1_act, dtype=np.float64).T)
        rdm2_act = np.asarray(rdm2_act, dtype=np.float64)

        D_mo = np.zeros((nmo, nmo), dtype=np.float64)
        if ncore > 0:
            D_mo[:ncore, :ncore] = 2.0 * np.eye(ncore)
        if ncas > 0:
            D_mo[ncore:ncore + ncas, ncore:ncore + ncas] = rdm1_act

        prim_c, prim_t, prim_e, ext_mo_prim = wfx_format.unfold_mo_to_raw_primitives(mol, mo_coeff)
        mo_C_orig = np.ascontiguousarray(ext_mo_prim.T, dtype=np.float64)
        dummy_occ = np.diag(D_mo).copy()

        self._create_raw_prims_handle(
            atomic_Z, coords, prim_c, prim_t, prim_e, dummy_occ, mo_C_orig,
            rdm1_mo_optional=D_mo, check_unit_mos=1,
        )
        if use_2rdm and (ncore + ncas > 0):
            self._set_active_2rdm(ncore, None, ncas, None, mo_C_orig, rdm1_act, rdm2_act)
        self._attach_edf_if_present(edf)

        nat_occ, nat_u = np.linalg.eigh(D_mo)
        order = np.argsort(-nat_occ)
        nat_occ = np.maximum(nat_occ[order], 0.0)
        nat_mo = mo_coeff @ nat_u[:, order]

        act_idx_1based = list(range(ncore + 1, ncore + ncas + 1))
        self._wfx_export_bundle = {
            'mol': mol,
            'mo_coeff': mo_coeff,
            'core_mo_coeff': nat_mo,
            'core_mo_occ': nat_occ,
            'energy_tot': e_tot,
            'mult': int(mol.spin) + 1,
            'model': f'SA-CASSCF({ncas}o)' if is_sa else f'CASSCF({ncas}o)',
            'state_rdms': [{'state_idx': 1, 'kind': 'CI_UNRELAXED', 'rdm': D_mo}],
            'active_2rdms': (
                {'act_idx': act_idx_1based, 'states': [{'state_idx': 1, 'rdm2': rdm2_act}]}
                if (use_2rdm and ncas > 0) else None
            ),
            'edf_primitives': edf,
            'nuclear_charges_override': atomic_Z,
        }

    def _init_from_fci(self, fci_obj, ref_obj, state, use_2rdm, restore_ecp_edf, edf_primitives):
        mol = fci_obj.mol
        if ref_obj is not None:
            if isinstance(ref_obj, scf.hf.SCF):
                mol = ref_obj.mol
                mo_coeff = np.asarray(ref_obj.mo_coeff, dtype=np.float64)
            else:
                mo_coeff = np.asarray(ref_obj, dtype=np.float64)
        elif getattr(fci_obj, 'mo_coeff', None) is not None:
            mo_coeff = np.asarray(fci_obj.mo_coeff, dtype=np.float64)
        elif getattr(fci_obj, '_scf', None) is not None:
            mo_coeff = np.asarray(fci_obj._scf.mo_coeff, dtype=np.float64)
        else:
            mf_tmp = scf.RHF(mol) if mol.spin == 0 else scf.ROHF(mol)
            mf_tmp.conv_tol = 1e-13
            mf_tmp.kernel()
            mo_coeff = np.asarray(mf_tmp.mo_coeff, dtype=np.float64).copy()
            defaults = getattr(fci_obj.kernel, '__defaults__', None)
            if defaults and isinstance(defaults[0], np.ndarray) and defaults[0].ndim == 2:
                h1_ref = defaults[0]
                h1_cur = mo_coeff.T @ mf_tmp.get_hcore() @ mo_coeff
                if h1_ref.shape == h1_cur.shape:
                    signs = np.ones(mo_coeff.shape[1], dtype=np.float64)
                    for q in range(1, mo_coeff.shape[1]):
                        p_best = int(np.argmax(np.abs(h1_ref[:q, q])))
                        if abs(h1_ref[p_best, q]) > 1e-10 and abs(h1_cur[p_best, q]) > 1e-10:
                            if (h1_cur[p_best, q] * signs[p_best]) * h1_ref[p_best, q] < 0.0:
                                signs[q] = -1.0
                    mo_coeff = mo_coeff * signs[None, :]

        self.mol = mol
        atomic_Z, edf = self._resolve_nuclear_charges_and_edf(mol, restore_ecp_edf, edf_primitives)
        coords = mol.atom_coords()
        nmo = mo_coeff.shape[1]

        e_raw = getattr(fci_obj, 'e_tot', getattr(fci_obj, 'eci', 0.0))
        ci_all = fci_obj.ci
        if isinstance(ci_all, (list, tuple)):
            if state is None:
                n_r = len(ci_all)
                w = np.ones(n_r, dtype=np.float64) / float(n_r)
                pairs = [fci_obj.make_rdm12(c, nmo, mol.nelec) for c in ci_all]
                rdm1_act = sum(wk * p[0] for wk, p in zip(w, pairs))
                rdm2_act = sum(wk * p[1] for wk, p in zip(w, pairs))
                e_tot = float(np.mean(e_raw))
            else:
                rdm1_act, rdm2_act = fci_obj.make_rdm12(ci_all[int(state)], nmo, mol.nelec)
                e_tot = float(e_raw[int(state)]) if np.ndim(e_raw) > 0 else float(e_raw)
        else:
            rdm1_act, rdm2_act = fci_obj.make_rdm12(ci_all, nmo, mol.nelec)
            e_tot = float(e_raw)

        rdm1_act = 0.5 * (np.asarray(rdm1_act, dtype=np.float64) + np.asarray(rdm1_act, dtype=np.float64).T)
        rdm2_act = np.asarray(rdm2_act, dtype=np.float64)

        prim_c, prim_t, prim_e, ext_mo_prim = wfx_format.unfold_mo_to_raw_primitives(mol, mo_coeff)
        mo_C_orig = np.ascontiguousarray(ext_mo_prim.T, dtype=np.float64)
        dummy_occ = np.diag(rdm1_act).copy()

        self._create_raw_prims_handle(
            atomic_Z, coords, prim_c, prim_t, prim_e, dummy_occ, mo_C_orig,
            rdm1_mo_optional=rdm1_act, check_unit_mos=1,
        )
        if use_2rdm:
            self._set_active_2rdm(0, None, nmo, None, mo_C_orig, rdm1_act, rdm2_act)
        self._attach_edf_if_present(edf)

        nat_occ, nat_u = np.linalg.eigh(rdm1_act)
        order = np.argsort(-nat_occ)
        nat_occ = np.maximum(nat_occ[order], 0.0)
        nat_mo = mo_coeff @ nat_u[:, order]

        self._wfx_export_bundle = {
            'mol': mol,
            'mo_coeff': mo_coeff,
            'core_mo_coeff': nat_mo,
            'core_mo_occ': nat_occ,
            'energy_tot': e_tot,
            'mult': int(mol.spin) + 1,
            'model': 'FCI',
            'state_rdms': [{'state_idx': 1, 'kind': 'CI_UNRELAXED', 'rdm': rdm1_act}],
            'active_2rdms': (
                {'act_idx': list(range(1, nmo + 1)), 'states': [{'state_idx': 1, 'rdm2': rdm2_act}]}
                if use_2rdm else None
            ),
            'edf_primitives': edf,
            'nuclear_charges_override': atomic_Z,
        }

    def _init_from_krgasscf(self, mc, state, use_2rdm, restore_ecp_edf, edf_primitives):
        mol = mc.mol
        self.mol = mol
        atomic_Z, edf = self._resolve_nuclear_charges_and_edf(mol, restore_ecp_edf, edf_primitives)
        coords = mol.atom_coords()

        if state is None:
            if mc._last_state_data is not None:
                g1_sp = mc._last_state_data['g1_sa']
                g2_sp = mc._last_state_data['g2_sa']
            else:
                pairs = [mc.fcisolver.make_rdm12(c) for c in mc.ci]
                g1_sp = sum(w * p[0] for w, p in zip(mc.weights, pairs))
                g2_sp = sum(w * p[1] for w, p in zip(mc.weights, pairs))
            e_tot = float(mc.e_tot)
        else:
            g1_sp, g2_sp = mc.fcisolver.make_rdm12(mc.ci[int(state)])
            e_tot = float(mc.e_states[int(state)])

        unf = wfx_format.unfold_spinors_to_quaternion_primitives(
            mol, mc._scf, mc.mo_coeff, c_light=mc.c_light
        )
        ua_L, ub_L = unf['ua_L'], unf['ub_L']

        if mc.basis_kind == '4c':
            D_occ_sp, _ = _build_full_spinor_1rdm_2rdm_from_krgasscf(mc, g1_sp, g2_sp)
            nocc_sp = D_occ_sp.shape[0]
            D_full_sp = np.zeros((mc.n_spinors, mc.n_spinors), dtype=np.complex128)
            D_full_sp[:nocc_sp, :nocc_sp] = D_occ_sp
            occ_sp, U_sp = scipy.linalg.eigh(0.5 * (D_full_sp + D_full_sp.conj().T))
            ord_sp = np.argsort(-occ_sp)
            occ_sp = np.maximum(occ_sp[ord_sp], 0.0)
            U_sp = U_sp[:, ord_sp]

            unf_nat = wfx_format.unfold_spinors_to_quaternion_primitives(
                mol, mc._scf, mc.mo_coeff @ U_sp, c_light=mc.c_light
            )
            p_c, p_t, p_e, qL_emb, qS_emb, _ = _merge_large_and_small_primitives(
                unf_nat['prim_centers_L'], unf_nat['prim_types_L'], unf_nat['prim_exps_L'], unf_nat['quat_L'],
                unf_nat['prim_centers_S'], unf_nat['prim_types_S'], unf_nat['prim_exps_S'], unf_nat['quat_S'],
            )
            C_rows, occ_rows = _split_spinors_to_normalized_channels(
                coords, p_c, p_t, p_e, qL_emb, qS_emb, occ_sp
            )
            self._create_raw_prims_handle(
                atomic_Z, coords, p_c, p_t, p_e, occ_rows, C_rows,
                rdm1_mo_optional=None, check_unit_mos=0,
            )
            self._attach_edf_if_present(edf)
            return

        is_collinear_real = (
            np.max(np.abs(np.imag(ua_L))) < 1e-11
            and np.max(np.abs(np.imag(ub_L))) < 1e-11
            and np.max(np.abs(ua_L[:, 1::2])) < 1e-11
            and np.max(np.abs(ub_L[:, 0::2])) < 1e-11
            and np.max(np.abs(ua_L[:, 0::2] - ub_L[:, 1::2])) < 1e-11
        )
        if is_collinear_real:
            C_spatial = np.ascontiguousarray(np.real(ua_L[:, 0::2]), dtype=np.float64)
            nmo = C_spatial.shape[1]
            ncore = int(mc.ncore_pairs)
            ncas = int(mc.nact_pairs)
            rdm1_act = np.real(g1_sp[0::2, 0::2] + g1_sp[1::2, 1::2])
            rdm1_act = 0.5 * (rdm1_act + rdm1_act.T)
            rdm2_act = np.real(
                g2_sp[0::2, 0::2, 0::2, 0::2]
                + g2_sp[0::2, 0::2, 1::2, 1::2]
                + g2_sp[1::2, 1::2, 0::2, 0::2]
                + g2_sp[1::2, 1::2, 1::2, 1::2]
            )
            D_mo = np.zeros((nmo, nmo), dtype=np.float64)
            if ncore > 0:
                D_mo[:ncore, :ncore] = 2.0 * np.eye(ncore)
            if ncas > 0:
                D_mo[ncore:ncore + ncas, ncore:ncore + ncas] = rdm1_act

            prim_c, prim_t, prim_e, ext_mo_prim = wfx_format.unfold_mo_to_raw_primitives(mol, C_spatial)
            mo_C_orig = np.ascontiguousarray(ext_mo_prim.T, dtype=np.float64)
            self._create_raw_prims_handle(
                atomic_Z, coords, prim_c, prim_t, prim_e, np.diag(D_mo).copy(), mo_C_orig,
                rdm1_mo_optional=D_mo, check_unit_mos=1,
            )
            if use_2rdm and (ncore + ncas > 0):
                self._set_active_2rdm(ncore, None, ncas, None, mo_C_orig, rdm1_act, rdm2_act)
            self._attach_edf_if_present(edf)

            nat_occ, nat_u = np.linalg.eigh(D_mo)
            order = np.argsort(-nat_occ)
            self._wfx_export_bundle = {
                'mol': mol,
                'mo_coeff': C_spatial,
                'core_mo_coeff': C_spatial @ nat_u[:, order],
                'core_mo_occ': np.maximum(nat_occ[order], 0.0),
                'energy_tot': e_tot,
                'mult': max(1, (mol.nelectron % 2) + 1),
                'model': f'{mc.hamiltonian_label}-{mc.__class__.__name__}',
                'state_rdms': [{'state_idx': 1, 'kind': 'CI_UNRELAXED', 'rdm': D_mo}],
                'active_2rdms': (
                    {
                        'act_idx': list(range(ncore + 1, ncore + ncas + 1)),
                        'states': [{'state_idx': 1, 'rdm2': rdm2_act}],
                    }
                    if (use_2rdm and ncas > 0) else None
                ),
                'edf_primitives': edf,
                'nuclear_charges_override': atomic_Z,
            }
            return

        D_occ_sp, G2_occ_sp = _build_full_spinor_1rdm_2rdm_from_krgasscf(mc, g1_sp, g2_sp)
        nocc_sp = D_occ_sp.shape[0]
        D_full_sp = np.zeros((mc.n_spinors, mc.n_spinors), dtype=np.complex128)
        D_full_sp[:nocc_sp, :nocc_sp] = D_occ_sp

        C_NO, occ_no, scalar_rdms = wfx_format._build_scalar_natural_orbitals_from_spinors(
            mol, ua_L, ub_L, [D_full_sp]
        )
        D_scalar = scalar_rdms[0]
        s_ao = mol.intor_symmetric('int1e_ovlp')
        ua_no = (C_NO.T @ s_ao) @ ua_L[:, :nocc_sp]
        ub_no = (C_NO.T @ s_ao) @ ub_L[:, :nocc_sp]

        keep_idx = (
            np.arange(C_NO.shape[1], dtype=np.int32)
            if C_NO.shape[1] <= 40
            else np.where(occ_no > 1e-16)[0].astype(np.int32)
        )
        if keep_idx.size == 0:
            keep_idx = np.arange(min(C_NO.shape[1], max(1, mol.nelectron)), dtype=np.int32)
        n_sp_act = int(keep_idx.size)

        ua_k = ua_no[keep_idx]
        ub_k = ub_no[keep_idx]
        M_pq_PQ = (
            np.einsum('pP,qQ->pqPQ', ua_k.conj(), ua_k)
            + np.einsum('pP,qQ->pqPQ', ub_k.conj(), ub_k)
        )
        rdm1_sp = np.real(np.einsum('pqPQ,PQ->pq', M_pq_PQ, D_occ_sp, optimize=True))
        rdm1_sp = 0.5 * (rdm1_sp + rdm1_sp.T)
        rdm2_sp = np.real(
            np.einsum('pqPQ,rsRS,PQRS->pqrs', M_pq_PQ, M_pq_PQ, G2_occ_sp, optimize=True)
        )

        prim_c, prim_t, prim_e, ext_mo_prim = wfx_format.unfold_mo_to_raw_primitives(mol, C_NO)
        mo_C_orig = np.ascontiguousarray(ext_mo_prim.T, dtype=np.float64)
        self._create_raw_prims_handle(
            atomic_Z, coords, prim_c, prim_t, prim_e, occ_no.copy(), mo_C_orig,
            rdm1_mo_optional=D_scalar, check_unit_mos=1,
        )
        if use_2rdm and n_sp_act > 0:
            self._set_active_2rdm(0, None, n_sp_act, keep_idx, mo_C_orig, rdm1_sp, rdm2_sp)
        self._attach_edf_if_present(edf)

        self._wfx_export_bundle = {
            'mol': mol,
            'mo_coeff': C_NO,
            'core_mo_coeff': C_NO,
            'core_mo_occ': occ_no,
            'energy_tot': e_tot,
            'mult': max(1, (mol.nelectron % 2) + 1),
            'model': f'{mc.hamiltonian_label}-{mc.__class__.__name__}',
            'state_rdms': [{'state_idx': 1, 'kind': 'CI_UNRELAXED', 'rdm': D_scalar}],
            'active_2rdms': (
                {
                    'act_idx': [int(i) + 1 for i in keep_idx],
                    'states': [{'state_idx': 1, 'rdm2': rdm2_sp}],
                }
                if (use_2rdm and n_sp_act > 0) else None
            ),
            'edf_primitives': edf,
            'nuclear_charges_override': atomic_Z,
        }

    def _init_from_scf(self, mf, use_2rdm, restore_ecp_edf, edf_primitives):
        mol = mf.mol
        self.mol = mol
        atomic_Z, edf = self._resolve_nuclear_charges_and_edf(mol, restore_ecp_edf, edf_primitives)
        coords = mol.atom_coords()
        e_tot = float(getattr(mf, 'e_tot', 0.0))

        if isinstance(mf, scf.dhf.DHF):
            n2c = mol.nao_2c()
            pos_mo = np.asarray(mf.mo_coeff[:, n2c:], dtype=np.complex128)
            pos_occ = np.asarray(mf.mo_occ[n2c:], dtype=np.float64)
            occ_mask = pos_occ > 1e-14
            unf = wfx_format.unfold_spinors_to_quaternion_primitives(mol, mf, pos_mo[:, occ_mask])
            p_c, p_t, p_e, qL_emb, qS_emb, _ = _merge_large_and_small_primitives(
                unf['prim_centers_L'], unf['prim_types_L'], unf['prim_exps_L'], unf['quat_L'],
                unf['prim_centers_S'], unf['prim_types_S'], unf['prim_exps_S'], unf['quat_S'],
            )
            C_rows, occ_rows = _split_spinors_to_normalized_channels(
                coords, p_c, p_t, p_e, qL_emb, qS_emb, pos_occ[occ_mask]
            )
            self._create_raw_prims_handle(
                atomic_Z, coords, p_c, p_t, p_e, occ_rows, C_rows,
                rdm1_mo_optional=None, check_unit_mos=0,
            )
            self._attach_edf_if_present(edf)
            return

        if isinstance(mf, scf.ghf.GHF) or (hasattr(mf, 'with_x2c') and np.iscomplexobj(mf.mo_coeff)):
            mo_sp = np.asarray(mf.mo_coeff, dtype=np.complex128)
            occ_sp = np.asarray(mf.mo_occ, dtype=np.float64)
            occ_mask = occ_sp > 1e-14
            unf = wfx_format.unfold_spinors_to_quaternion_primitives(mol, mf, mo_sp[:, occ_mask])
            C_rows, occ_rows = _split_spinors_to_normalized_channels(
                coords, unf['prim_centers_L'], unf['prim_types_L'], unf['prim_exps_L'],
                unf['quat_L'], None, occ_sp[occ_mask],
            )
            self._create_raw_prims_handle(
                atomic_Z, coords, unf['prim_centers_L'], unf['prim_types_L'], unf['prim_exps_L'],
                occ_rows, C_rows, rdm1_mo_optional=None, check_unit_mos=0,
            )
            self._attach_edf_if_present(edf)
            return

        is_uhf = isinstance(mf.mo_coeff, (tuple, list)) or (
            isinstance(mf.mo_coeff, np.ndarray) and mf.mo_coeff.ndim == 3
        )
        if is_uhf:
            mo_a = np.asarray(mf.mo_coeff[0], dtype=np.float64)
            mo_b = np.asarray(mf.mo_coeff[1], dtype=np.float64)
            occ_a = np.asarray(mf.mo_occ[0], dtype=np.float64)
            occ_b = np.asarray(mf.mo_occ[1], dtype=np.float64)
            idx_a = np.where(occ_a > 1e-14)[0]
            idx_b = np.where(occ_b > 1e-14)[0]

            mo_ab = np.hstack([mo_a[:, idx_a], mo_b[:, idx_b]])
            prim_c, prim_t, prim_e, prim_ab = wfx_format.unfold_mo_to_raw_primitives(mol, mo_ab)
            na_occ = idx_a.size
            rows_a = np.ascontiguousarray(prim_ab[:, :na_occ].T, dtype=np.float64)
            rows_b = np.ascontiguousarray(prim_ab[:, na_occ:].T, dtype=np.float64)
            C_rows = np.vstack([rows_a, rows_b])
            occ_rows = np.concatenate([occ_a[idx_a], occ_b[idx_b]])

            self._create_raw_prims_handle(
                atomic_Z, coords, prim_c, prim_t, prim_e, occ_rows, C_rows,
                rdm1_mo_optional=None, check_unit_mos=0,
            )
            if use_2rdm and occ_rows.sum() > 1.05:
                lams, mats = _build_slater_uhf_exchange_modes(rows_a, occ_a[idx_a], rows_b, occ_b[idx_b])
                self._set_cumulant_modes(lams, mats)
            self._attach_edf_if_present(edf)

            self._wfx_export_bundle = {
                'mol': mol,
                'mo_coeff': (mo_a, mo_b),
                'mo_occ': (occ_a, occ_b),
                'energy_tot': e_tot,
                'mult': int(mol.spin) + 1,
                'model': mf.__class__.__name__.upper(),
                'edf_primitives': edf,
                'nuclear_charges_override': atomic_Z,
            }
            return

        mo_coeff = np.asarray(mf.mo_coeff, dtype=np.float64)
        mo_occ = np.asarray(mf.mo_occ, dtype=np.float64)
        open_idx = np.where((mo_occ > 0.5) & (mo_occ < 1.5))[0]
        closed_idx = np.where(mo_occ >= 1.5)[0]

        if open_idx.size > 0 and use_2rdm:
            prim_c, prim_t, prim_e, ext_mo_prim = wfx_format.unfold_mo_to_raw_primitives(mol, mo_coeff)
            mo_C_orig = np.ascontiguousarray(ext_mo_prim.T, dtype=np.float64)
            D_mo = np.diag(mo_occ)
            self._create_raw_prims_handle(
                atomic_Z, coords, prim_c, prim_t, prim_e, mo_occ.copy(), mo_C_orig,
                rdm1_mo_optional=D_mo, check_unit_mos=1,
            )
            no = int(open_idx.size)
            eye_o = np.eye(no, dtype=np.float64)
            rdm2_open = np.einsum('uv,xy->uvxy', eye_o, eye_o) - np.einsum('uy,xv->uvxy', eye_o, eye_o)
            self._set_active_2rdm(
                int(closed_idx.size), closed_idx, no, open_idx, mo_C_orig, eye_o, rdm2_open
            )
            self._attach_edf_if_present(edf)
            self._wfx_export_bundle = {
                'mol': mol,
                'mo_coeff': mo_coeff,
                'core_mo_coeff': mo_coeff,
                'core_mo_occ': mo_occ,
                'energy_tot': e_tot,
                'mult': int(mol.spin) + 1,
                'model': mf.__class__.__name__.upper(),
                'state_rdms': [{'state_idx': 1, 'kind': 'CI_UNRELAXED', 'rdm': D_mo}],
                'active_2rdms': {
                    'act_idx': [int(i) + 1 for i in open_idx],
                    'states': [{'state_idx': 1, 'rdm2': rdm2_open}],
                },
                'edf_primitives': edf,
                'nuclear_charges_override': atomic_Z,
            }
            return

        occ_idx = np.where(mo_occ > 1e-14)[0]
        if occ_idx.size == 0:
            occ_idx = np.arange(min(1, mo_coeff.shape[1]))
        prim_c, prim_t, prim_e, occ_mo_prim = wfx_format.unfold_mo_to_raw_primitives(
            mol, mo_coeff[:, occ_idx]
        )
        mo_C_occ = np.ascontiguousarray(occ_mo_prim.T, dtype=np.float64)
        self._create_raw_prims_handle(
            atomic_Z, coords, prim_c, prim_t, prim_e, mo_occ[occ_idx], mo_C_occ,
            rdm1_mo_optional=None, check_unit_mos=1,
        )
        self._attach_edf_if_present(edf)
        self._wfx_export_bundle = {
            'mol': mol,
            'mo_coeff': mo_coeff,
            'mo_occ': mo_occ,
            'energy_tot': e_tot,
            'mult': int(mol.spin) + 1,
            'model': mf.__class__.__name__.upper(),
            'edf_primitives': edf,
            'nuclear_charges_override': atomic_Z,
        }

    # -----------------------------------------------------------------------
    # Basic Properties & Lifecycle
    # -----------------------------------------------------------------------

    @property
    def nao(self):
        return int(_require_libaim().aim_wfn_nao(self._ptr))

    @property
    def natoms(self):
        return int(_require_libaim().aim_wfn_natoms(self._ptr))

    @property
    def nelec(self):
        return float(_require_libaim().aim_wfn_nelec(self._ptr))

    def close(self):
        dll = _ensure_libaim()
        if getattr(self, '_ptr', None):
            if dll is not None:
                dll.aim_wfn_destroy(self._ptr)
            self._ptr = None
        if getattr(self, '_ctx', None):
            self._ctx.close()
            self._ctx = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()

    # -----------------------------------------------------------------------
    # Analytic Density, Maxwell Field, Critical Point, & Basin / IQA Kernels
    # -----------------------------------------------------------------------

    def eval_density(self, coords_bohr, deriv=2, need_kin=True):
        '''Evaluate analytic `rho(r)`, `grad_rho(r)`, `hess_rho(r)`, `laplacian(r)`,
        `G(r)`, `K(r)`, and regional Lagrangian density `L_density(r) = K(r) - G(r)`.
        '''
        dll = _require_libaim()
        pts = np.ascontiguousarray(np.atleast_2d(coords_bohr), dtype=np.float64)
        n_pts = int(pts.shape[0])
        rho = np.zeros(n_pts, dtype=np.float64)
        grad = np.zeros((n_pts, 3), dtype=np.float64) if deriv >= 1 else None
        hess = np.zeros((n_pts, 3, 3), dtype=np.float64) if deriv >= 2 else None
        lap = np.zeros(n_pts, dtype=np.float64) if (deriv >= 2 or need_kin) else None
        G_kin = np.zeros(n_pts, dtype=np.float64) if need_kin else None
        K_kin = np.zeros(n_pts, dtype=np.float64) if need_kin else None

        rc = int(dll.aim_eval_density_batch(
            self._ctx.ptr,
            self._ptr,
            n_pts,
            pts.ctypes.data_as(_p_f64),
            int(deriv),
            1 if need_kin else 0,
            rho.ctypes.data_as(_p_f64),
            grad.ctypes.data_as(_p_f64) if grad is not None else None,
            hess.ctypes.data_as(_p_f64) if hess is not None else None,
            lap.ctypes.data_as(_p_f64) if lap is not None else None,
            G_kin.ctypes.data_as(_p_f64) if G_kin is not None else None,
            K_kin.ctypes.data_as(_p_f64) if K_kin is not None else None,
        ))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_eval_density_batch failed ({rc})')
        return {
            'rho': rho,
            'grad': grad,
            'hess': hess,
            'laplacian': lap,
            'G': G_kin,
            'K': K_kin,
            'L_density': (K_kin - G_kin) if (G_kin is not None and K_kin is not None) else None,
        }

    @property
    def iqa_available(self):
        '''False when the data of this wavefunction do not determine the pair density
        (for instance fractional occupations without a 2-RDM, or spinor rows without
        explicit cumulant modes): ``libaim`` then computes no IQA quantity.
        '''
        dll = _require_libaim()
        tier = c_int32(0)
        rc = int(dll.aim_wfn_xc_info(self._ptr, ctypes.byref(tier), None, None))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_wfn_xc_info failed, {_status_text(rc)}')
        return int(tier.value) != AIM_XC_UNAVAILABLE

    def eval_maxwell_fields(self, coords_bohr, punctured_atom=0):
        '''Evaluate analytical McMurchie-Davidson / Boys-Hermite electrostatic
        potentials, electric fields, and 3D punctured-Maxwell IQA integrand `u_IQA,A(r)`.
        '''
        dll = _require_libaim()
        pts = np.ascontiguousarray(np.atleast_2d(coords_bohr), dtype=np.float64)
        n_pts = int(pts.shape[0])
        phi_tot = np.zeros(n_pts, dtype=np.float64)
        E_tot = np.zeros((n_pts, 3), dtype=np.float64)
        phi_e = np.zeros(n_pts, dtype=np.float64)
        E_e = np.zeros((n_pts, 3), dtype=np.float64)
        u_iqa = np.zeros(n_pts, dtype=np.float64)

        want_u = int(punctured_atom) >= 0
        have_u = not want_u or self.iqa_available
        if not have_u:
            u_iqa[:] = np.nan
            warnings.warn('AIM: the pair density is undetermined; u_iqa is NaN',
                          RuntimeWarning, stacklevel=2)

        rc = int(dll.aim_eval_maxwell_fields_batch(
            self._ctx.ptr,
            self._ptr,
            n_pts,
            pts.ctypes.data_as(_p_f64),
            int(punctured_atom),
            phi_tot.ctypes.data_as(_p_f64),
            E_tot.ctypes.data_as(_p_f64),
            phi_e.ctypes.data_as(_p_f64),
            E_e.ctypes.data_as(_p_f64),
            u_iqa.ctypes.data_as(_p_f64) if have_u else None,
        ))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_eval_maxwell_fields_batch failed, {_status_text(rc)}')
        return {
            'phi_tot': phi_tot,
            'E_tot': E_tot,
            'phi_e': phi_e,
            'E_e': E_e,
            'u_iqa': u_iqa,
        }

    def refine_cp(self, seed_xyz_bohr, krawczyk_box_halfwidth=1e-4):
        dll = _require_libaim()
        seed_arr, seed_p = _as_f64_ptr(np.asarray(seed_xyz_bohr, dtype=np.float64).reshape(3))
        cp = AIMCP()
        rc = int(dll.aim_refine_and_certify_cp(
            self._ptr, seed_p, float(krawczyk_box_halfwidth), ctypes.byref(cp)
        ))
        _ = seed_arr
        if rc == AIM_ERR_CONVERGE:
            last = _cp_struct_to_dict(cp)
            raise RuntimeError(
                'aim_refine_and_certify_cp: Newton refinement from this seed did not '
                f'converge ({_status_text(rc)}); the last iterate {last["xyz"]} is not a '
                'critical point. Try a seed closer to one.')
        if rc != AIM_OK:
            raise RuntimeError(f'aim_refine_and_certify_cp failed, {_status_text(rc)}')
        return _cp_struct_to_dict(cp)

    def find_critical_points(self, max_cps=128):
        dll = _require_libaim()
        max_cps = int(max_cps)
        cp_buf = (AIMCP * max_cps)()
        nbrc = np.zeros(4, dtype=np.int32)
        euler = c_int32(0)
        n_found = int(dll.aim_find_critical_points(
            self._ctx.ptr,
            self._ptr,
            max_cps,
            cp_buf,
            nbrc.ctypes.data_as(_p_i32),
            ctypes.byref(euler),
        ))
        if n_found < 0:
            raise RuntimeError(f'aim_find_critical_points failed, {_status_text(n_found)}')
        if int(euler.value) != 1:
            warnings.warn(
                f'AIM critical-point search: Poincare-Hopf sum is {int(euler.value)}, not 1; '
                'critical points are missing', RuntimeWarning, stacklevel=2)
        cps = [_cp_struct_to_dict(cp_buf[i]) for i in range(n_found)]
        return {
            'cps': cps,
            'counts_nbrc': (int(nbrc[0]), int(nbrc[1]), int(nbrc[2]), int(nbrc[3])),
            'n': int(nbrc[0]),
            'b': int(nbrc[1]),
            'r': int(nbrc[2]),
            'c': int(nbrc[3]),
            'euler': int(euler.value),
        }

    def trace_bond_path(self, bcp_xyz_bohr, direction_sign=1, step_bohr=0.05, max_steps=400):
        dll = _require_libaim()
        bcp_arr, bcp_p = _as_f64_ptr(np.asarray(bcp_xyz_bohr, dtype=np.float64).reshape(3))
        path = np.zeros((int(max_steps), 3), dtype=np.float64)
        term_atom = c_int32(-1)
        n_pts = int(dll.aim_trace_bond_path(
            self._ptr,
            bcp_p,
            int(direction_sign),
            float(step_bohr),
            int(max_steps),
            path.ctypes.data_as(_p_f64),
            ctypes.byref(term_atom),
        ))
        _ = bcp_arr
        if n_pts < 0:
            raise RuntimeError(f'aim_trace_bond_path failed ({n_pts})')
        return {'path_xyz': path[:n_pts].copy(), 'terminal_atom': int(term_atom.value)}

    def _nuclear_framework(self):
        '''``(Z, xyz_bohr)`` of the loaded wavefunction, for the atom records of the
        host basin integration.
        '''
        if self._nuclei is None:
            dll = _require_libaim()
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, 'nuclei.wfx')
                rc = int(dll.aim_wfn_write_wfx3(self._ptr, path.encode('utf-8')))
                if rc != AIM_OK:
                    raise RuntimeError(f'aim_wfn_write_wfx3 failed ({rc})')
                with open(path, encoding='utf-8') as fh:
                    text = fh.read()

            def _section(tag):
                body = text.split(f'<{tag}>', 1)[1].split(f'</{tag}>', 1)[0]
                return np.array([float(x.replace('D', 'E')) for x in body.split()])

            self._nuclei = (
                _section('Nuclear Charges'),
                _section('Nuclear Cartesian Coordinates').reshape(-1, 3),
            )
        return self._nuclei

    def integrate_basins(
        self,
        n_theta=24,
        n_phi=48,
        n_rad=40,
        compute_iqa=True,
        sym_mode=AIM_SYM_MAXIMAL,
        unfold_full_orbit=True,
    ):
        '''Integrate zero-flux atomic basins and local 3D punctured-Maxwell IQA
        energies atom by atom via ``aim_host_integrate_basins``.
        '''
        dll = _require_libaim()
        nat = self.natoms
        atoms_c = (AIMAtomResult * nat)()
        n_uniq = c_int32(0)
        delta_pair = np.zeros((nat, nat), dtype=np.float64)
        summary = np.zeros(4, dtype=np.float64)
        report = np.zeros((nat, 9), dtype=np.float64)
        n_unconv = c_int32(0)
        z_arr, xyz_arr = self._nuclear_framework()
        z_arr, z_p = _as_f64_ptr(z_arr)
        xyz_arr, xyz_p = _as_f64_ptr(xyz_arr)

        rc = int(dll.aim_host_integrate_basins(
            self._ctx.ptr,
            self._ptr,
            z_p,
            xyz_p,
            int(n_theta),
            int(n_phi),
            int(n_rad),
            1 if compute_iqa else 0,
            int(sym_mode),
            1 if unfold_full_orbit else 0,
            atoms_c,
            ctypes.byref(n_uniq),
            delta_pair.ctypes.data_as(_p_f64),
            summary.ctypes.data_as(_p_f64),
            report.ctypes.data_as(_p_f64),
            ctypes.byref(n_unconv),
        ))
        _ = (z_arr, xyz_arr)
        if rc not in (AIM_OK, AIM_ERR_UNSUPPORTED):
            raise RuntimeError(f'aim_host_integrate_basins failed, {_status_text(rc)}')
        if rc == AIM_ERR_UNSUPPORTED:
            warnings.warn(
                'AIM: IQA is not available (the data do not determine the pair density); '
                'V_IQA, E_IQA and sum_E_IQA are NaN', RuntimeWarning, stacklevel=2)

        atoms = [_atom_struct_to_dict(atoms_c[i]) for i in range(nat)]
        for i, atom in enumerate(atoms):
            if report[i, 5] == 0:
                continue
            atom.update({
                'radial_error_N': float(report[i, 0]),
                'radial_error_L': float(report[i, 1]),
                'radial_error_E': float(report[i, 2]),
                'angular_error_N': float(report[i, 3]),
                'angular_error_E': float(report[i, 4]),
                'n_rays': int(report[i, 5]),
                'n_unconverged_panels': int(report[i, 7]),
                'converged': bool(report[i, 8]),
            })
        if n_unconv.value:
            bad = [i for i, a in enumerate(atoms) if a.get('converged') is False]
            warnings.warn(
                f'AIM basin integration did NOT converge for atoms {bad} (0-based); '
                'their values and the sums are outside tolerance', RuntimeWarning, stacklevel=2)
        return {
            'converged': n_unconv.value == 0,
            'n_unconverged_atoms': int(n_unconv.value),
            'iqa_available': bool(compute_iqa) and rc == AIM_OK,
            'atoms': atoms,
            'n_unique_computed': int(n_uniq.value),
            'N_closure_error': float(summary[0]),
            'sum_N': float(sum(a['N'] for a in atoms)),
            'sum_q': float(sum(a['q'] for a in atoms)),
            'sum_L': float(summary[1]),
            'sum_E_IQA': float(summary[2]),
            'max_abs_L': float(summary[3]),
        }

    def kernel(
        self,
        n_theta=24,
        n_phi=48,
        n_rad=40,
        compute_iqa=True,
        sym_mode=AIM_SYM_MAXIMAL,
    ):
        '''Run full critical-point topology + zero-flux basin / 3D IQA integration.'''
        topo = self.find_critical_points()
        basins = self.integrate_basins(
            n_theta=n_theta,
            n_phi=n_phi,
            n_rad=n_rad,
            compute_iqa=compute_iqa,
            sym_mode=sym_mode,
        )
        return {'topology': topo, 'basins': basins}

    run = kernel

    # -----------------------------------------------------------------------
    # Lossless AIM-WFX-3.0, AIM HDF5 & Wide-WFN Export
    # -----------------------------------------------------------------------

    def export_wfx(self, filename, title=None):
        '''Export this wavefunction to an ``AIM-WFX-3.0`` file with exact bit-level
        primitive, RDM, `<EDF>`, and `<Active 2-RDMs>` parity against in-memory ``libaim``.
        '''
        path = os.fspath(filename)
        if self._wfx_export_bundle is not None:
            kw = dict(self._wfx_export_bundle)
            if title is not None:
                kw['title'] = title
            return wfx_format.write_wfx(path, **kw)

        dll = _require_libaim()
        rc = int(dll.aim_wfn_write_wfx3(self._ptr, path.encode('utf-8')))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_wfn_write_wfx3({path!r}) failed ({rc})')
        return path

    def export_h5(self, filename, mol_id=None, title=None, include_integrals=True, include_2e=False):
        '''Export this wavefunction to a canonical 14-group ``AIM HDF5`` (``aimh5`` v1.0)
        file via :func:`pyscf.tools.aimh5_format.write_aimh5` (or ``wfx_to_aimh5`` for
        file-backed handles).
        '''
        path = os.fspath(filename)
        if self._pyscf_source is not None:
            return aimh5_format.write_aimh5(
                path,
                self._pyscf_source,
                mol_id=mol_id,
                state=self.state,
                restore_ecp_edf=self.restore_ecp_edf,
                edf_primitives=self.edf_primitives,
                title=title,
                include_integrals=include_integrals,
                include_2e=include_2e,
            )
        with tempfile.TemporaryDirectory() as tmp:
            wfx_tmp = os.path.join(tmp, 'export.wfx')
            self.export_wfx(wfx_tmp, title=title)
            return aimh5_format.wfx_to_aimh5(wfx_tmp, path, mol_id=mol_id)

    def export_wide_wfn(self, filename):
        '''Export free-form arbitrary-width ``Wide-WFN`` via ``aim_wfn_write_wide_wfn``.'''
        dll = _require_libaim()
        path = os.fspath(filename)
        rc = int(dll.aim_wfn_write_wide_wfn(self._ptr, path.encode('utf-8')))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_wfn_write_wide_wfn({path!r}) failed ({rc})')
        return path
