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
Canonical 14-group AIM HDF5 (``aimh5`` v1.0, ``.h5`` / ``.aimh5``, HDF5
``libver=('v110', 'v110')``) exporter, converter, and reader for PySCF.
'''

import math
import os
from pathlib import Path
import re
import numpy as np
import scipy.linalg

import h5py

from pyscf import dft
from pyscf import fci
from pyscf import gto
from pyscf import lib
from pyscf import mcscf
from pyscf import scf
from pyscf.tools import wfx_format


AIMH5_FORMAT = 'aimh5'
AIMH5_FORMAT_NAME = 'AIM HDF5'
AIMH5_FORMAT_VERSION = '1.0.0'
AIMH5_UNITS = 'hartree_atomic_units'
AIMH5_LIBVER_ATTR = 'V110'
AIMH5_PRODUCER = 'PySCF'
AIMH5_CNEO_PRODUCER = 'CNEO-PySCF'

AIMH5_CANONICAL_GROUPS = (
    'geometry',
    'system',
    'basis',
    'orbitals',
    'rdm',
    'fields',
    'multicomponent',
    'integrals',
    'approx_density',
    'aim',
    'metadata',
    'trajectory',
    'response',
    'wfx_passthrough',
)


# ---------------------------------------------------------------------------
# HDF5 Path / String / Libver Helpers
# ---------------------------------------------------------------------------

def _validate_mol_id(mol_id):
    if mol_id is None:
        return None
    mid = str(mol_id)
    if not mid or mid in ('.', '..'):
        raise ValueError(f'Invalid AIM HDF5 molecule ID: {mol_id!r}')
    for ch in mid:
        if ch in ('/', '\\', '#') or ord(ch) < 0x20:
            raise ValueError(f'Invalid AIM HDF5 molecule ID: {mol_id!r}')
    return mid


def _split_h5_spec(h5_path, mol_id=None):
    raw = os.fspath(h5_path)
    if mol_id is not None:
        return Path(raw), _validate_mol_id(mol_id)
    if '#' in raw:
        prefix, suffix = raw.rsplit('#', 1)
        if suffix and '/' not in suffix and '\\' not in suffix:
            plow = prefix.lower()
            if plow.endswith('.h5') or plow.endswith('.aimh5') or os.path.isfile(prefix):
                return Path(prefix), _validate_mol_id(suffix)
    return Path(raw), None


def _decode_str(val):
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode('utf-8', errors='replace').rstrip('\x00 ')
    return str(val).rstrip('\x00 ')


def _decode_str_array(arr):
    return [_decode_str(x) for x in np.asarray(arr).tolist()]


def _put_str_attr(loc, name, val):
    s = '' if val is None else str(val)
    loc.attrs[name] = np.bytes_(s)


def _put_str_scalar(parent, name, val):
    s = '' if val is None else str(val)
    return parent.create_dataset(name, data=np.bytes_(s))


def _put_str_array(parent, name, vals, min_len=16):
    enc = [str(v).strip().encode('utf-8') for v in vals]
    width = max(int(min_len), max((len(b) for b in enc), default=1), 1)
    arr = np.asarray(enc, dtype=f'|S{width}')
    return parent.create_dataset(name, data=arr)


def _replace_str_array(parent, name, vals, min_len=16):
    if name in parent:
        del parent[name]
    return _put_str_array(parent, name, vals, min_len=min_len)


def _write_root_attrs(root, container_kind, title_str=None, source_format=None, producer=None):
    _put_str_attr(root, 'format', AIMH5_FORMAT)
    _put_str_attr(root, 'format_name', AIMH5_FORMAT_NAME)
    _put_str_attr(root, 'format_version', AIMH5_FORMAT_VERSION)
    _put_str_attr(root, 'container_kind', container_kind)
    _put_str_attr(root, 'units', AIMH5_UNITS)
    root.attrs['index_base'] = np.int32(0)
    _put_str_attr(root, 'producer', producer or AIMH5_PRODUCER)
    _put_str_attr(root, 'hdf5_libver', AIMH5_LIBVER_ATTR)
    if source_format is not None:
        _put_str_attr(root, 'source_format', source_format)
    if title_str is not None:
        _put_str_attr(root, 'title', title_str)


def _write_mol_attrs(grp, title_str, source_format, producer=None):
    _put_str_attr(grp, 'format', AIMH5_FORMAT)
    _put_str_attr(grp, 'format_name', AIMH5_FORMAT_NAME)
    _put_str_attr(grp, 'format_version', AIMH5_FORMAT_VERSION)
    _put_str_attr(grp, 'units', AIMH5_UNITS)
    grp.attrs['index_base'] = np.int32(0)
    _put_str_attr(grp, 'producer', producer or AIMH5_PRODUCER)
    _put_str_attr(grp, 'hdf5_libver', AIMH5_LIBVER_ATTR)
    _put_str_attr(grp, 'source_format', source_format)
    _put_str_attr(grp, 'title', title_str)


def _create_canonical_groups(mol_root):
    return {name: mol_root.create_group(name) for name in AIMH5_CANONICAL_GROUPS}


def _open_mol_root_ro(hf, mol_id=None):
    if mol_id is not None:
        if 'molecules' in hf and mol_id in hf['molecules']:
            return hf['molecules'][mol_id]
        if mol_id == 'default' and 'geometry' in hf:
            return hf
        raise KeyError(f'Molecule {mol_id!r} not found in {hf.filename}')
    if 'geometry' in hf:
        return hf
    if 'molecules' in hf:
        mols = hf['molecules']
        if 'project' in hf and 'active_molecule' in hf['project'].attrs:
            act = _decode_str(hf['project'].attrs['active_molecule'])
            if act and act in mols:
                return mols[act]
        if 'project' in hf and 'molecule_ids' in hf['project']:
            ids = [s for s in _decode_str_array(hf['project']['molecule_ids'][:]) if s]
            if ids and ids[0] in mols:
                return mols[ids[0]]
        keys = list(mols.keys())
        if keys:
            return mols[keys[0]]
    raise KeyError(f'No molecule groups found in {hf.filename}')


def _open_write_target(
    h5_p, mol_id, project_title=None, source_format='AIM-WFX-3.0',
    title_str='PySCF Wavefunction', producer=None,
):
    h5_p.parent.mkdir(parents=True, exist_ok=True)
    if mol_id is None:
        tmp_p = h5_p.with_name(f'{h5_p.name}.tmp.{os.getpid()}')
        hf = h5py.File(tmp_p, 'w', libver=('v110', 'v110'))
        _write_root_attrs(
            hf, 'single_molecule', title_str=title_str,
            source_format=source_format, producer=producer,
        )
        return hf, hf, tmp_p

    mode = 'a' if h5_p.is_file() else 'w'
    hf = h5py.File(h5_p, mode, libver=('v110', 'v110'))
    if 'geometry' in hf and 'molecules' not in hf:
        hf.close()
        raise ValueError(
            f'{h5_p} is an existing single-molecule aimh5 file; cannot add project molecule {mol_id!r}'
        )
    if 'format' not in hf.attrs:
        _write_root_attrs(
            hf, 'project',
            title_str=project_title or 'PySCF AIM HDF5 Project',
            producer=producer,
        )
    else:
        _put_str_attr(hf, 'container_kind', 'project')
    g_proj = hf.require_group('project')
    g_mols = hf.require_group('molecules')
    if mol_id in g_mols:
        del g_mols[mol_id]
    mol_root = g_mols.create_group(mol_id)
    _write_mol_attrs(mol_root, title_str, source_format, producer=producer)

    existing_ids = []
    if 'molecule_ids' in g_proj:
        existing_ids = [s for s in _decode_str_array(g_proj['molecule_ids'][:]) if s]
    if mol_id not in existing_ids:
        existing_ids.append(mol_id)
    _replace_str_array(g_proj, 'molecule_ids', existing_ids, min_len=16)
    _put_str_attr(g_proj, 'title', project_title or _decode_str(g_proj.attrs.get('title', 'PySCF AIM HDF5 Project')))
    if 'active_molecule' not in g_proj.attrs or not _decode_str(g_proj.attrs['active_molecule']):
        _put_str_attr(g_proj, 'active_molecule', mol_id)
    g_proj.attrs['molecule_count'] = np.int32(len(existing_ids))
    return hf, mol_root, None


def _write_unrolled_primitives(g_basis, sector, centers_0, lxyz, exps, coeffs=None):
    gs = g_basis.create_group(sector)
    gu = gs.create_group('unrolled_primitives')
    n_prim = int(len(exps))
    gu.create_dataset('n_primitives', data=np.int32(n_prim))
    if n_prim > 0:
        lxyz_arr = np.asarray(lxyz, dtype=np.int32).reshape(n_prim, 3)
        gu.create_dataset('center_index', data=np.asarray(centers_0, dtype=np.int32))
        gu.create_dataset('lx', data=lxyz_arr[:, 0])
        gu.create_dataset('ly', data=lxyz_arr[:, 1])
        gu.create_dataset('lz', data=lxyz_arr[:, 2])
        gu.create_dataset('exponents', data=np.asarray(exps, dtype=np.float64))
        if coeffs is not None:
            gu.create_dataset('coefficients', data=np.asarray(coeffs, dtype=np.float64))


def _write_default_placeholders(groups, aim_results=None, wfx_source_tag='AIM-WFX-3.0', producer=None):
    g_mc = groups['multicomponent']
    if 'n_species' not in g_mc:
        g_mc.create_dataset('n_species', data=np.int32(0))

    g_int = groups['integrals']
    if 'has_integrals' not in g_int:
        g_int.create_dataset('has_integrals', data=np.int32(0))

    g_approx = groups['approx_density']
    if 'present' not in g_approx.attrs:
        g_approx.attrs['present'] = np.int32(0)

    g_aim = groups['aim']
    if aim_results is None:
        _put_str_scalar(g_aim, 'status', 'pending')
        g_aim.create_dataset('has_topology', data=np.int32(0))
        g_aim.create_dataset('has_basins', data=np.int32(0))
        g_aim.create_dataset('has_iqa', data=np.int32(0))
    else:
        _write_aim_results_into_groups(groups, aim_results)

    g_meta = groups['metadata']
    _put_str_scalar(g_meta, 'producer', producer or AIMH5_PRODUCER)
    _put_str_scalar(g_meta, 'format_version', AIMH5_FORMAT_VERSION)
    _put_str_scalar(g_meta, 'wfx_source_tag', wfx_source_tag)


def _write_multicomponent_h5(g_mc, mc_data):
    '''Populate ``/multicomponent`` matching ``aim_h5_wfx.c`` bit-for-bit.'''
    species = list(mc_data.get('species', []))
    if not species:
        g_mc.create_dataset('n_species', data=np.int32(0))
        return
    frame = str(mc_data.get('coordinate_frame', 'body_frame'))
    rnorm_str = str(mc_data.get('rdm_norm', 'PARTICLE_COUNTING')).upper()
    rdm_norm = 2 if rnorm_str == 'UNIT' else 1
    _put_str_scalar(g_mc, 'coordinate_frame', frame)
    g_mc.create_dataset('rdm_norm', data=np.int32(rdm_norm))
    g_mc.create_dataset('n_species', data=np.int32(len(species)))

    for idx, sp in enumerate(species):
        gs = g_mc.create_group(f'species_{idx}')
        np_cnt = int(sp['n_prims'])
        ctr = np.asarray(sp['prim_centers'], dtype=np.float64).reshape(np_cnt, 3)
        exps = np.asarray(sp['prim_exponents'], dtype=np.float64).reshape(np_cnt)
        if sp.get('prim_lxyz') is not None:
            lxyz = np.asarray(sp['prim_lxyz'], dtype=np.int32).reshape(np_cnt, 3)
        else:
            lxyz = np.asarray(
                [wfx_format.keith_type_to_lxyz(int(t)) for t in sp['prim_types']],
                dtype=np.int32,
            ).reshape(np_cnt, 3)

        _put_str_scalar(gs, 'symbol', str(sp['symbol']))
        gs.create_dataset('mass_me', data=np.float64(sp['mass_me']))
        gs.create_dataset('charge', data=np.float64(sp['charge']))
        gs.create_dataset('spin', data=np.float64(sp['spin']))
        _put_str_scalar(gs, 'statistics', str(sp['statistics']).upper())
        gs.create_dataset('n_particles', data=np.float64(sp['n_particles']))
        gs.create_dataset('n_prims', data=np.int32(np_cnt))
        gs.create_dataset('coordinates_bohr', data=ctr)
        gs.create_dataset('lx', data=np.ascontiguousarray(lxyz[:, 0], dtype=np.int32))
        gs.create_dataset('ly', data=np.ascontiguousarray(lxyz[:, 1], dtype=np.int32))
        gs.create_dataset('lz', data=np.ascontiguousarray(lxyz[:, 2], dtype=np.int32))
        gs.create_dataset('exponents', data=exps)

        n_orb = int(sp.get('n_orb', 0))
        if n_orb > 0:
            occ = np.asarray(sp['occ'], dtype=np.float64).reshape(n_orb)
            moc = np.ascontiguousarray(sp['orb_coeffs'], dtype=np.float64).reshape(n_orb, np_cnt)
            gs.create_dataset('n_orb', data=np.int32(n_orb))
            gs.create_dataset('occ', data=occ)
            gs.create_dataset('orb_coeffs', data=moc)
        elif sp.get('rdm1') is not None:
            gs.create_dataset('n_orb', data=np.int32(0))
            gs.create_dataset('rdm1', data=np.ascontiguousarray(sp['rdm1'], dtype=np.float64).reshape(np_cnt, np_cnt))

        if sp.get('has_ea_2rdm') and sp.get('gamma_ea') is not None:
            ne_o = int(sp['ea_n_e_orb'])
            nsp_o = int(sp['ea_n_sp_orb'])
            gea = np.ascontiguousarray(sp['gamma_ea'], dtype=np.float64).ravel()
            gs.create_dataset('has_ea_2rdm', data=np.int32(1))
            gs.create_dataset('ea_n_e_orb', data=np.int32(ne_o))
            gs.create_dataset('ea_n_sp_orb', data=np.int32(nsp_o))
            gs.create_dataset('gamma_ea', data=gea)


def _write_cneo_metadata_h5(g_meta, cneo_state):
    '''Record CNEO solver/root/trace/first-moment/Gamma_MC integral provenance in ``/metadata``.'''
    if cneo_state is None:
        return
    e_info = cneo_state['electron']
    sp_list = cneo_state['quantum_species']

    _put_str_scalar(g_meta, 'solver_class', cneo_state['solver_class'])
    _put_str_scalar(g_meta, 'cneo_model', cneo_state['model'])
    g_meta.create_dataset('selected_root', data=np.int32(cneo_state['root']))
    g_meta.create_dataset('n_roots', data=np.int32(cneo_state['n_roots']))
    g_meta.create_dataset('energy_hartree', data=np.float64(cneo_state['energy_tot']))
    g_meta.create_dataset('electron_trace', data=np.float64(e_info['trace']))
    g_meta.create_dataset('tr_gamma_mc', data=np.float64(cneo_state['tr_gamma_mc']))
    g_meta.create_dataset('electron_first_moment_bohr', data=np.asarray(e_info['first_moment_bohr'], dtype=np.float64))

    if cneo_state.get('xc_e') is not None:
        _put_str_scalar(g_meta, 'xc_e', str(cneo_state['xc_e']))
    if cneo_state.get('epc') is not None:
        _put_str_scalar(g_meta, 'epc', str(cneo_state['epc']))
    if cneo_state.get('lagrange_f') is not None:
        g_meta.create_dataset('lagrange_f', data=np.asarray(cneo_state['lagrange_f'], dtype=np.float64))

    if sp_list:
        _put_str_array(g_meta, 'species_symbols', [sp['symbol'] for sp in sp_list], min_len=16)
        g_meta.create_dataset('species_mass_amu', data=np.asarray([sp['mass_amu'] for sp in sp_list], dtype=np.float64))
        g_meta.create_dataset('species_mass_me', data=np.asarray([sp['mass_me'] for sp in sp_list], dtype=np.float64))
        g_meta.create_dataset('species_traces', data=np.asarray([sp['trace'] for sp in sp_list], dtype=np.float64))
        g_meta.create_dataset(
            'species_first_moments_bohr',
            data=np.vstack([sp['first_moment_bohr'] for sp in sp_list]).astype(np.float64),
        )
        g_meta.create_dataset(
            'species_expect_positions_bohr',
            data=np.vstack([sp['expect_position_bohr'] for sp in sp_list]).astype(np.float64),
        )


def _write_aim_results_into_groups(groups, aim_results):
    g_aim = groups['aim']
    g_approx = groups['approx_density']
    summary = aim_results.get('summary') or {}
    topo = aim_results.get('topology')
    basins = aim_results.get('basins')
    iqa = aim_results.get('iqa')
    tpaths = aim_results.get('traced_paths')
    ap = aim_results.get('approx_density')
    pers = aim_results.get('persistence_peaks')

    _put_str_scalar(g_aim, 'status', summary.get('status', 'completed'))
    if summary.get('engine_version'):
        _put_str_scalar(g_aim, 'engine_version', summary['engine_version'])
    if 'wall_time_sec' in summary and math.isfinite(summary['wall_time_sec']):
        g_aim.create_dataset('wall_time_sec', data=np.float64(summary['wall_time_sec']))
    g_aim.create_dataset('has_topology', data=np.int32(1 if topo is not None else 0))
    g_aim.create_dataset('has_basins', data=np.int32(1 if basins is not None else 0))
    g_aim.create_dataset('has_iqa', data=np.int32(1 if iqa is not None else 0))

    if topo is not None:
        gtop = g_aim.create_group('topology')
        ncps = int(topo['n_cps'])
        gtop.create_dataset('n_cps', data=np.int32(ncps))
        rep = topo.get('report') or {}
        gtop.create_dataset('report_present', data=np.int32(1 if rep.get('report_present') else 0))
        gtop.create_dataset('counts_nbrc', data=np.asarray(topo['counts_nbrc'], dtype=np.int32))
        gtop.create_dataset('poincare_hopf_euler', data=np.int32(topo['euler']))
        for k in ('status_flags', 'n_found', 'n_written', 'n_degenerate', 'n_local_test_failed',
                  'rounds', 'n_new_last_round', 'source_status'):
            if k in rep:
                gtop.create_dataset(k, data=np.int32(rep[k]))
        for k in ('n_seeds', 'n_unconverged', 'n_left_region', 'n_below_floor'):
            if k in rep:
                gtop.create_dataset(k, data=np.int64(rep[k]))
        cps = topo.get('cps') or []
        if cps:
            gtop.create_dataset('xyz', data=np.asarray([c['xyz'] for c in cps], dtype=np.float64))
            gtop.create_dataset('rho', data=np.asarray([c['rho'] for c in cps], dtype=np.float64))
            gtop.create_dataset('grad_norm', data=np.asarray([c['grad_norm'] for c in cps], dtype=np.float64))
            gtop.create_dataset('hess_eig', data=np.asarray([c['hess_eig'] for c in cps], dtype=np.float64))
            gtop.create_dataset('laplacian', data=np.asarray([c['laplacian'] for c in cps], dtype=np.float64))
            gtop.create_dataset('krawczyk_radius', data=np.asarray([c['krawczyk_radius'] for c in cps], dtype=np.float64))
            gtop.create_dataset('rank', data=np.asarray([c['rank'] for c in cps], dtype=np.int32))
            gtop.create_dataset('signature', data=np.asarray([c['signature'] for c in cps], dtype=np.int32))
            gtop.create_dataset('type', data=np.asarray([c['type'] for c in cps], dtype=np.int32))
            gtop.create_dataset('local_test_passed', data=np.asarray([1 if c['local_test_passed'] else 0 for c in cps], dtype=np.int32))

    if basins is not None:
        gbas = g_aim.create_group('basins')
        atoms = basins.get('atoms') or []
        gbas.create_dataset('n_atoms', data=np.int32(basins['n_atoms']))
        gbas.create_dataset('has_iqa', data=np.int32(1 if basins.get('has_iqa') else 0))
        gbas.create_dataset('errors_present', data=np.int32(1 if basins.get('errors_present') else 0))
        if atoms:
            gbas.create_dataset('atom_index', data=np.asarray([a['atom_index'] for a in atoms], dtype=np.int32))
            for k in ('nuclear_charge', 'N', 'q', 'volume', 'G', 'K', 'L',
                      'E_virial', 'V_IQA', 'E_IQA', 'dV_surf', 'lambda_loc'):
                gbas.create_dataset(k, data=np.asarray([a[k] for a in atoms], dtype=np.float64))
            gbas.create_dataset('center', data=np.asarray([a['center'] for a in atoms], dtype=np.float64))
            gbas.create_dataset('dipole', data=np.asarray([a['dipole'] for a in atoms], dtype=np.float64))
            if basins.get('errors_present'):
                gbas.create_dataset('radial_error_N', data=np.asarray([a['radial_error_N'] for a in atoms], dtype=np.float64))
                gbas.create_dataset('radial_error_L', data=np.asarray([a['radial_error_L'] for a in atoms], dtype=np.float64))
                gbas.create_dataset('n_points', data=np.asarray([a['n_points'] for a in atoms], dtype=np.int64))
                gbas.create_dataset('n_unconverged_panels', data=np.asarray([a['n_unconverged_panels'] for a in atoms], dtype=np.int32))

    if iqa is not None:
        giqa = g_aim.create_group('iqa')
        giqa.create_dataset('n_atoms', data=np.int32(iqa['n_atoms']))
        giqa.create_dataset('is_four_component', data=np.int32(1 if iqa.get('is_four_component') else 0))
        for k in ('e_intra', 'e_inter_matrix', 'v_coul_matrix', 'v_xc_matrix',
                  'v_gaunt_matrix', 'v_breit_retard_matrix', 'v_nuc_rep_matrix', '4c_delta_ab'):
            if k in iqa:
                giqa.create_dataset(k, data=np.asarray(iqa[k], dtype=np.float64))
        if 'atoms_4c' in iqa and iqa['atoms_4c']:
            a4 = iqa['atoms_4c']
            giqa.create_dataset('4c_converged', data=np.asarray([1 if a['converged'] else 0 for a in a4], dtype=np.int32))
            for fld in ('T_dirac', 'V_ne_self', 'V_ne_other', 'V_ne_total', 'V_nn_half',
                        'V_ee_coulomb_hartree', 'V_ee_coulomb_xc', 'V_ee_coulomb_total',
                        'V_ee_gaunt_hartree', 'V_ee_gaunt_xc', 'V_ee_gaunt_total',
                        'V_ee_breit_retard_hartree', 'V_ee_breit_retard_xc', 'V_ee_breit_retard_total',
                        'V_ee_breit_total', 'E_coulomb', 'E_dcg', 'E_dcb', 'lambda_loc'):
                giqa.create_dataset(f'4c_{fld}', data=np.asarray([a[fld] for a in a4], dtype=np.float64))
        if 'report_4c' in iqa and iqa['report_4c']:
            r4 = iqa['report_4c']
            giqa.create_dataset('4c_xc_tier', data=np.int32(r4['xc_tier']))
            giqa.create_dataset('4c_finite_nucleus', data=np.int32(1 if r4['finite_nucleus'] else 0))
            giqa.create_dataset('4c_closure_verified', data=np.int32(1 if r4['closure_verified'] else 0))
            for fld in ('sum_N', 'sum_T_dirac', 'sum_V_ne', 'sum_V_nn', 'sum_V_ee_coulomb',
                        'sum_V_ee_gaunt', 'sum_V_ee_breit_retard', 'sum_V_ee_breit_total',
                        'sum_E_coulomb', 'sum_E_dcg', 'sum_E_dcb', 'ref_energy_total',
                        'closure_residual_N', 'closure_residual_T_dirac', 'closure_residual_V_ne',
                        'closure_residual_V_ee_coulomb', 'closure_residual_V_ee_gaunt',
                        'closure_residual_V_ee_breit_retard'):
                giqa.create_dataset(f'4c_{fld}', data=np.float64(r4[fld]))

    if tpaths is not None:
        gdbg = g_aim.require_group('debug')
        g_aim.create_dataset('has_debug', data=np.int32(1))
        gdbg.create_dataset('n_traced_paths', data=np.int32(tpaths['n_paths']))
        gdbg.create_dataset('total_traced_points', data=np.int32(tpaths['total_points']))
        gtp = gdbg.create_group('traced_paths')
        gtp.create_dataset('n_paths', data=np.int32(tpaths['n_paths']))
        gtp.create_dataset('total_points', data=np.int32(tpaths['total_points']))
        paths = tpaths.get('paths') or []
        if paths:
            for k in ('path_kind', 'source_cp_index', 'branch_sign',
                      'terminus_atom_index', 'terminus_cp_index', 'n_points', 'point_offset'):
                gtp.create_dataset(k, data=np.asarray([p[k] for p in paths], dtype=np.int32))
            gtp.create_dataset('converged', data=np.asarray([1 if p['converged'] else 0 for p in paths], dtype=np.int32))
            for k in ('arc_length_bohr', 'min_rho', 'max_rho'):
                gtp.create_dataset(k, data=np.asarray([p[k] for p in paths], dtype=np.float64))
        if tpaths.get('points_xyz') is not None and len(tpaths['points_xyz']) > 0:
            gtp.create_dataset('points_xyz', data=np.asarray(tpaths['points_xyz'], dtype=np.float64))
            gtp.create_dataset('has_points_rho', data=np.int32(1))
            gtp.create_dataset('points_rho', data=np.asarray(tpaths['points_rho'], dtype=np.float64))
            gtp.create_dataset('has_points_grad_norm', data=np.int32(1))
            gtp.create_dataset('points_grad_norm', data=np.asarray(tpaths['points_grad_norm'], dtype=np.float64))

    if ap is not None:
        g_approx.attrs['present'] = np.int32(0)  # summary only when reconstructed from WFX without spline arrays
        for k, v in ap.items():
            g_approx.attrs[k] = np.int32(v)

    if pers is not None and pers.get('peaks'):
        gp = g_approx.create_group('persistence')
        gp.attrs['n_peaks'] = np.int32(pers['n_peaks'])
        gp.attrs['report_present'] = np.int32(1)
        gp.attrs['n_superbasin_maxima'] = np.int32(pers['n_superbasin_maxima'])
        gp.attrs['n_folded_ripples'] = np.int32(pers['n_folded_ripples'])
        gp.attrs['n_loop_bonds'] = np.int32(pers['n_loop_bonds'])
        gp.attrs['n_loop_rings'] = np.int32(pers['n_loop_rings'])
        gp.attrs['graph_consistent'] = np.int32(1 if pers['graph_consistent'] else 0)
        gp.attrs['persistence_tol'] = np.float64(pers['persistence_tol'])
        gp.attrs['atom_capture_bohr'] = np.float64(pers['atom_capture_bohr'])
        pks = pers['peaks']
        for k in ('cp_index', 'parent_peak', 'saddle_cp_index', 'superbasin_maximum_peak', 'nearest_atom'):
            gp.create_dataset(k, data=np.asarray([pk[k] for pk in pks], dtype=np.int32))
        gp.create_dataset('is_superbasin_maximum', data=np.asarray([1 if pk['is_superbasin_maximum'] else 0 for pk in pks], dtype=np.int32))
        gp.create_dataset('xyz_bohr', data=np.asarray([pk['xyz'] for pk in pks], dtype=np.float64))
        gp.create_dataset('rho', data=np.asarray([pk['rho'] for pk in pks], dtype=np.float64))
        gp.create_dataset('persistence', data=np.asarray([pk['persistence'] for pk in pks], dtype=np.float64))


# ---------------------------------------------------------------------------
# WFX <-> AIM HDF5 Converters
# ---------------------------------------------------------------------------

def wfx_to_aimh5(wfx_path, h5_path, mol_id=None, project_title=None):
    '''Convert an ``AIM-WFX-3.0`` / ``PGA-WFX-2.0`` / AIMAll ``.wfx`` file into
    canonical 14-group ``AIM HDF5`` (``aimh5`` v1.0, ``libver=('v110', 'v110')``).
    '''
    wfx_p = Path(wfx_path)
    raw_text = wfx_p.read_text(encoding='utf-8')
    data = wfx_format.read_wfx(str(wfx_p))
    h5_p, mid = _split_h5_spec(h5_path, mol_id=mol_id)

    rel = data.get('relativistic_spinor')
    is_4c = False
    if rel is not None:
        ham_u = str(rel.get('hamiltonian', '')).upper()
        is_4c = (int(rel.get('n_prim_S', 0)) > 0) or ham_u.startswith('4C') or ham_u == 'SF-DYALL'

    mc_data = data.get('multicomponent')
    producer = AIMH5_CNEO_PRODUCER if mc_data else AIMH5_PRODUCER
    src_fmt = data.get('pga_wfx_version') or data.get('aim_wfx_version') or 'WFX-1.0'
    hf, mol_root, tmp_p = _open_write_target(
        h5_p, mid, project_title=project_title, source_format=src_fmt,
        title_str=data.get('title') or 'PySCF Wavefunction', producer=producer,
    )
    try:
        groups = _create_canonical_groups(mol_root)
        g_geom = groups['geometry']
        g_sys = groups['system']
        g_bas = groups['basis']
        g_orb = groups['orbitals']
        g_rdm = groups['rdm']
        g_fld = groups['fields']
        g_pass = groups['wfx_passthrough']

        # 1. /geometry
        n_at = int(data['n_nuclei'])
        g_geom.create_dataset('n_atoms', data=np.int32(n_at))
        g_geom.create_dataset('atomic_numbers', data=np.asarray(data['atomic_numbers'], dtype=np.float64))
        g_geom.create_dataset('nuclear_charges', data=np.asarray(data['nuclear_charges'], dtype=np.float64))
        g_geom.create_dataset('coordinates_bohr', data=np.asarray(data['nuclear_coords'], dtype=np.float64).reshape(n_at, 3))
        if data.get('nuclear_names'):
            _put_str_array(g_geom, 'nuclear_names', data['nuclear_names'], min_len=8)
        m_ncd = re.search(r'<Nuclear Charge Distribution>(.*?)</Nuclear Charge Distribution>', raw_text, re.DOTALL)
        if m_ncd:
            _put_str_scalar(g_geom, 'nuclear_charge_model', m_ncd.group(1).strip())
        m_nge = re.search(r'<Nuclear Gaussian Exponents>(.*?)</Nuclear Gaussian Exponents>', raw_text, re.DOTALL)
        if m_nge:
            nge = np.fromstring(m_nge.group(1).replace('D', 'E'), sep=' ', dtype=np.float64)
            if nge.size == n_at:
                g_geom.create_dataset('nuclear_gaussian_exponents', data=nge)

        # 2. /system
        _put_str_scalar(g_sys, 'title', data.get('title') or 'PySCF Wavefunction')
        _put_str_scalar(g_sys, 'keywords', data.get('keywords') or 'GTO')
        _put_str_scalar(g_sys, 'model', data.get('model') or 'Unknown')
        g_sys.create_dataset('net_charge', data=np.float64(data.get('net_charge', 0.0)))
        g_sys.create_dataset('n_electrons', data=np.float64(data['n_electrons']))
        na_v = float(data.get('n_alpha', 0))
        nb_v = float(data.get('n_beta', 0))
        if abs(na_v - round(na_v)) < 1e-9:
            g_sys.create_dataset('n_alpha_electrons', data=np.int32(round(na_v)))
        if abs(nb_v - round(nb_v)) < 1e-9:
            g_sys.create_dataset('n_beta_electrons', data=np.int32(round(nb_v)))
        g_sys.create_dataset('multiplicity', data=np.int32(data.get('multiplicity', 1)))
        g_sys.create_dataset('n_perturbations', data=np.int32(data.get('n_perturbations', 0)))
        g_sys.create_dataset('energy_hartree', data=np.float64(data.get('energy_tot', 0.0)))
        g_sys.create_dataset('virial_ratio', data=np.float64(data.get('virial_ratio', 2.0)))
        g_sys.create_dataset('is_four_component', data=np.int32(1 if is_4c else 0))
        g_sys.create_dataset('is_spinor', data=np.int32(1 if rel is not None else 0))
        g_sys.create_dataset('is_spin_free', data=np.int32(0 if is_4c else 1))
        c_au = float(rel.get('c_light', lib.param.LIGHT_SPEED)) if rel is not None else float(lib.param.LIGHT_SPEED)
        g_sys.create_dataset('c_au', data=np.float64(c_au))
        if rel is not None:
            _put_str_scalar(g_sys, 'relativistic_hamiltonian', rel['hamiltonian'])
            _put_str_scalar(g_sys, 'kramers_symmetry_mode', rel.get('kramers_mode', 'KR'))
        if data.get('pga_wfx_version'):
            _put_str_scalar(g_sys, 'pga_extended_wfx_version', f"{data['pga_wfx_version']}  {data.get('generator') or 'PYSCF'}")
        if data.get('aim_wfx_version'):
            _put_str_scalar(g_sys, 'aim_extended_wfx_version', f"{data['aim_wfx_version']}  {data.get('generator') or 'PYSCF'}")
        if data.get('pair_density_unavailable'):
            g_sys.create_dataset('pair_density_unavailable', data=np.int32(1))
        else:
            g_sys.create_dataset('pair_density_unavailable', data=np.int32(0))
        if data.get('xc_tier') is not None:
            g_sys.create_dataset('xc_tier', data=np.int32(data['xc_tier']))

        # 3. /basis
        n_prim = int(data['n_primitives'])
        if data.get('prim_lxyz') is not None:
            lxyz_l = np.asarray(data['prim_lxyz'], dtype=np.int32).reshape(n_prim, 3)
        else:
            lxyz_l = np.asarray(
                [wfx_format.keith_type_to_lxyz(int(t)) for t in data['prim_types']],
                dtype=np.int32,
            ).reshape(n_prim, 3)
        ctr0_l = np.asarray(data['prim_centers'], dtype=np.int32) - 1
        prim_sector = 'electronic_large' if is_4c else 'electronic_scalar'
        _write_unrolled_primitives(g_bas, prim_sector, ctr0_l, lxyz_l, data['prim_exponents'])

        if is_4c and rel is not None and int(rel.get('n_prim_S', 0)) > 0:
            n_ps = int(rel['n_prim_S'])
            lxyz_s = np.asarray(
                [wfx_format.keith_type_to_lxyz(int(t)) for t in rel['prim_types_S']],
                dtype=np.int32,
            ).reshape(n_ps, 3)
            _write_unrolled_primitives(
                g_bas, 'electronic_small',
                np.asarray(rel['prim_centers_S'], dtype=np.int32) - 1,
                lxyz_s, rel['prim_exps_S'],
            )

        edf = data.get('edf_primitives')
        if edf is not None and int(edf.get('n_edf', 0)) > 0 and 'exponents' in edf:
            n_edf = int(edf['n_edf'])
            lxyz_e = np.asarray(
                [wfx_format.keith_type_to_lxyz(int(t)) for t in edf['types']],
                dtype=np.int32,
            ).reshape(n_edf, 3)
            _write_unrolled_primitives(
                g_bas, 'edf',
                np.asarray(edf['centers'], dtype=np.int32) - 1,
                lxyz_e, edf['exponents'], coeffs=edf['coefficients'],
            )

        # 4. /orbitals
        n_occ_mo = int(data.get('n_occ_mo', 0))
        g_orb.create_dataset('mo_count', data=np.int32(n_occ_mo))
        if n_occ_mo > 0:
            g_orb.create_dataset('occupations', data=np.asarray(data['mo_occ'], dtype=np.float64))
            g_orb.create_dataset('energies_hartree', data=np.asarray(data['mo_energy'], dtype=np.float64))
            _put_str_array(g_orb, 'spin_types', data['mo_spin_types'], min_len=16)
            g_orb.create_dataset('prim_coeffs_re', data=np.ascontiguousarray(data['mo_prim_coeff'].T, dtype=np.float64))

        if data.get('ext_mo_count') is not None and data.get('ext_mo_prim_coeff') is not None:
            g_orb.create_dataset('extended_mo_count', data=np.int32(data['ext_mo_count']))
            g_orb.create_dataset('extended_prim_coeffs_re', data=np.ascontiguousarray(data['ext_mo_prim_coeff'].T, dtype=np.float64))

        if is_4c and rel is not None and rel.get('quat_L') is not None:
            qL = np.asarray(rel['quat_L'], dtype=np.float64)  # (n_prim_l, n_spinors, 4)
            n_sp = int(qL.shape[1])
            n_kp = int(rel.get('n_kramers_pairs') or (n_sp // 2))
            g_orb.create_dataset('n_spinors', data=np.int32(n_sp))
            g_orb.create_dataset('n_kramers_pairs', data=np.int32(n_kp))
            gsp = g_orb.create_group('spinor_basis')
            pair_idx = (
                np.asarray(rel['spinor_pair_indices'], dtype=np.int32) - 1
                if rel.get('spinor_pair_indices') is not None
                else (np.arange(n_sp, dtype=np.int32) // 2)
            )
            kpart = (
                np.asarray(rel['spinor_kramers_partners'], dtype=np.int32)
                if rel.get('spinor_kramers_partners') is not None
                else np.array([1 if (s % 2 == 0) else -1 for s in range(n_sp)], dtype=np.int32)
            )
            gsp.create_dataset('pair_index', data=pair_idx)
            gsp.create_dataset('kramers_partner', data=kpart)
            gsp.create_dataset('energies_hartree', data=np.asarray(rel.get('spinor_energies', np.zeros(n_sp)), dtype=np.float64))
            gsp.create_dataset('occupations', data=np.asarray(rel.get('spinor_occupations', np.zeros(n_sp)), dtype=np.float64))
            gsp.create_dataset('shell_class', data=np.zeros(n_sp, dtype=np.int32))
            gsp.create_dataset('large_alpha_beta_re_im', data=np.ascontiguousarray(np.transpose(qL, (1, 0, 2)), dtype=np.float64))
            if rel.get('quat_S') is not None and int(rel.get('n_prim_S', 0)) > 0:
                qS = np.asarray(rel['quat_S'], dtype=np.float64)
                gsp.create_dataset('small_alpha_beta_re_im', data=np.ascontiguousarray(np.transpose(qS, (1, 0, 2)), dtype=np.float64))

        # 5. /rdm
        if data.get('state_ensemble'):
            ens = data['state_ensemble']
            gens = g_rdm.create_group('state_ensemble')
            gens.create_dataset('state_count', data=np.int32(len(ens)))
            gens.create_dataset('state_index', data=np.asarray([int(s['state_idx']) - 1 for s in ens], dtype=np.int32))
            gens.create_dataset('multiplicity', data=np.asarray([int(s['mult']) for s in ens], dtype=np.int32))
            gens.create_dataset('irrep', data=np.asarray([int(s.get('irrep_id', 1)) for s in ens], dtype=np.int32))
            gens.create_dataset('weight', data=np.asarray([float(s['weight']) for s in ens], dtype=np.float64))
            gens.create_dataset('energy_hartree', data=np.asarray([float(s['energy']) for s in ens], dtype=np.float64))
            _put_str_array(gens, 'label', [str(s['label']) for s in ens], min_len=64)

        if not is_4c and data.get('state_rdms'):
            srdms = data['state_rdms']
            dim1 = int(srdms[0]['rdm'].shape[0])
            gss = g_rdm.create_group('state_specific_1rdm')
            gss.create_dataset('block_count', data=np.int32(len(srdms)))
            gss.create_dataset('dimension', data=np.int32(dim1))
            gss.create_dataset('state_index', data=np.asarray([int(b['state_idx']) - 1 for b in srdms], dtype=np.int32))
            _put_str_array(gss, 'kind', [str(b['kind']) for b in srdms], min_len=32)
            gss.create_dataset('matrices', data=np.stack([np.asarray(b['rdm'], dtype=np.float64) for b in srdms], axis=0))

        if not is_4c and data.get('active_2rdms'):
            a2 = data['active_2rdms']
            aidx = [int(x) - 1 for x in a2['act_idx']]
            n_act = len(aidx)
            ga2 = g_rdm.create_group('active_2rdm')
            ga2.create_dataset('n_active', data=np.int32(n_act))
            if n_act > 0 and a2.get('states'):
                ga2.create_dataset('active_mo_indices', data=np.asarray(aidx, dtype=np.int32))
                sts = a2['states']
                ga2.create_dataset('block_count', data=np.int32(len(sts)))
                ga2.create_dataset('state_index', data=np.asarray([int(b['state_idx']) - 1 for b in sts], dtype=np.int32))
                ga2.create_dataset('tensors', data=np.stack([np.asarray(b['rdm2'], dtype=np.float64).ravel() for b in sts], axis=0))

        if is_4c and rel is not None:
            if rel.get('spinor_state_rdms'):
                k1 = rel['spinor_state_rdms']
                gk1 = g_rdm.create_group('kramers_1rdm')
                gk1.create_dataset('block_count', data=np.int32(len(k1)))
                gk1.create_dataset('state_index', data=np.asarray([int(b['state_idx']) - 1 for b in k1], dtype=np.int32))
                _put_str_array(gk1, 'kind', [str(b['kind']) for b in k1], min_len=64)
                gk1.create_dataset('dimension', data=np.asarray([int(b['rdm'].shape[0]) for b in k1], dtype=np.int32))
                gk1.create_dataset('re', data=np.stack([np.real(b['rdm']) for b in k1], axis=0))
                gk1.create_dataset('im', data=np.stack([np.imag(b['rdm']) for b in k1], axis=0))
            if rel.get('spinor_active_2rdms') and rel['spinor_active_2rdms'].get('states'):
                ka2 = rel['spinor_active_2rdms']
                act_sp = [int(x) - 1 for x in ka2['active_spinors']]
                n_act = len(act_sp)
                sts = ka2['states']
                gk2 = g_rdm.create_group('kramers_active_2rdm')
                gk2.create_dataset('n_roots', data=np.int32(ka2.get('n_roots', len(sts))))
                gk2.create_dataset('n_active', data=np.int32(n_act))
                gk2.create_dataset('n_spinors', data=np.int32(rel['n_spinors']))
                gk2.create_dataset('active_spinor_map', data=np.asarray(act_sp, dtype=np.int32))
                gk2.create_dataset('block_count', data=np.int32(len(sts)))
                gk2.create_dataset('state_index', data=np.asarray([int(b['state_idx']) - 1 for b in sts], dtype=np.int32))
                _put_str_array(gk2, 'kind', [str(b.get('kind', 'CI_UNRELAXED')) for b in sts], min_len=64)
                gk2.create_dataset('re', data=np.stack([np.real(b['rdm2']).ravel() for b in sts], axis=0))
                gk2.create_dataset('im', data=np.stack([np.imag(b['rdm2']).ravel() for b in sts], axis=0))

        # 6. /fields
        ef = np.asarray(data['ext_fields']['E'], dtype=np.float64) if data.get('ext_fields') else np.zeros(3, dtype=np.float64)
        bf = np.asarray(data['ext_fields']['B'], dtype=np.float64) if data.get('ext_fields') else np.zeros(3, dtype=np.float64)
        g_fld.create_dataset('has_ext_field_frame', data=np.int32(0))
        g_fld.create_dataset('ext_efield_au', data=ef)
        g_fld.create_dataset('ext_bfield_au', data=bf)
        g_fld.create_dataset('london_giao', data=np.int32(0))

        # 7..14 placeholders / results / passthrough
        if mc_data:
            _write_multicomponent_h5(groups['multicomponent'], mc_data)
        _write_default_placeholders(groups, aim_results=data.get('aim_results'), wfx_source_tag=src_fmt, producer=producer)
        raw_bytes = raw_text.encode('utf-8')
        if raw_bytes:
            g_pass.create_dataset('raw_wfx_text', data=np.frombuffer(raw_bytes, dtype=np.uint8))

        hf.flush()
    finally:
        hf.close()
    if tmp_p is not None:
        os.replace(tmp_p, h5_p)
    return str(h5_p)


def aimh5_to_wfx(h5_path, wfx_path, mol_id=None):
    '''Reconstruct an ``AIM-WFX-3.0`` / ``PGA-WFX-2.0`` ``.wfx`` file from an
    ``AIM HDF5`` (``aimh5`` v1.0) container (pure Python ``h5py``).
    '''
    h5_p, mid = _split_h5_spec(h5_path, mol_id=mol_id)
    lines = []
    w = lines.append

    def _emit_ints(tag, arr):
        w(f'<{tag}>')
        vals = [int(v) for v in np.asarray(arr).ravel()]
        for i in range(0, len(vals), 5):
            w(' '.join(f'{v:10d}' for v in vals[i:i + 5]))
        w(f'</{tag}>')

    def _emit_reals(tag, arr):
        w(f'<{tag}>')
        vals = np.asarray(arr, dtype=np.float64).ravel()
        for i in range(0, vals.size, 5):
            w(' '.join(f'{float(v):22.15E}' for v in vals[i:i + 5]))
        w(f'</{tag}>')

    def _emit_lxyz(tag, lx, ly, lz):
        w(f'<{tag}>')
        for a, b, c in zip(lx, ly, lz):
            w(f' {int(a)} {int(b)} {int(c)}')
        w(f'</{tag}>')

    with h5py.File(h5_p, 'r') as hf:
        root = _open_mol_root_ro(hf, mid)
        idx_base = int(root.attrs.get('index_base', hf.attrs.get('index_base', 0)))
        shift = 1 if idx_base == 0 else 0

        geom = root['geometry']
        sys_g = root['system']
        bas = root['basis']
        orb = root['orbitals']
        rdm = root['rdm']
        fld = root['fields']

        n_atoms = int(geom['n_atoms'][()])
        z_chg = np.asarray(geom['nuclear_charges'][:], dtype=np.float64)
        atnum = np.asarray(geom['atomic_numbers'][:], dtype=np.float64) if 'atomic_numbers' in geom else np.rint(z_chg)
        coords = np.asarray(geom['coordinates_bohr'][:], dtype=np.float64).reshape(n_atoms, 3)
        n_names = _decode_str_array(geom['nuclear_names'][:]) if 'nuclear_names' in geom else [f'A{i + 1}' for i in range(n_atoms)]

        is_4c = int(sys_g['is_four_component'][()]) != 0 if 'is_four_component' in sys_g else ('electronic_small' in bas)
        sector = 'electronic_large' if (is_4c and 'electronic_large' in bas) else (
            'electronic_scalar' if 'electronic_scalar' in bas else 'electronic_large'
        )
        prim_u = bas[f'{sector}/unrolled_primitives']
        n_prim = int(prim_u['n_primitives'][()])
        ctr_1 = np.asarray(prim_u['center_index'][:], dtype=np.int64) + shift
        lx = np.asarray(prim_u['lx'][:], dtype=np.int64)
        ly = np.asarray(prim_u['ly'][:], dtype=np.int64)
        lz = np.asarray(prim_u['lz'][:], dtype=np.int64)
        exps = np.asarray(prim_u['exponents'][:], dtype=np.float64)
        ptyp = np.asarray([wfx_format.lxyz_to_keith_type(a, b, c) for a, b, c in zip(lx, ly, lz)], dtype=np.int64)

        mo_cnt = int(orb['mo_count'][()]) if 'mo_count' in orb else 0
        n_elec = float(sys_g['n_electrons'][()])

        w('<Title>')
        w(f" {_decode_str(sys_g['title'][()]) if 'title' in sys_g else 'PySCF Wavefunction'}")
        w('</Title>')
        w('<Keywords>')
        w(f" {_decode_str(sys_g['keywords'][()]) if 'keywords' in sys_g else 'GTO'}")
        w('</Keywords>')
        w('<Number of Nuclei>')
        w(f' {n_atoms}')
        w('</Number of Nuclei>')
        w('<Number of Primitives>')
        w(f' {n_prim}')
        w('</Number of Primitives>')
        if mo_cnt > 0:
            w('<Number of Occupied Molecular Orbitals>')
            w(f' {mo_cnt}')
            w('</Number of Occupied Molecular Orbitals>')
        if 'n_perturbations' in sys_g:
            w('<Number of Perturbations>')
            w(f" {int(sys_g['n_perturbations'][()])}")
            w('</Number of Perturbations>')
        w('<Net Charge>')
        w(f" {float(sys_g['net_charge'][()]):22.15E}")
        w('</Net Charge>')
        w('<Number of Electrons>')
        if abs(n_elec - round(n_elec)) < 1e-6:
            w(f' {int(round(n_elec))}')
        else:
            w(f' {n_elec:.12f}')
        w('</Number of Electrons>')
        if 'n_alpha_electrons' in sys_g:
            w('<Number of Alpha Electrons>')
            w(f" {int(sys_g['n_alpha_electrons'][()])}")
            w('</Number of Alpha Electrons>')
        if 'n_beta_electrons' in sys_g:
            w('<Number of Beta Electrons>')
            w(f" {int(sys_g['n_beta_electrons'][()])}")
            w('</Number of Beta Electrons>')
        if 'multiplicity' in sys_g:
            w('<Electronic Spin Multiplicity>')
            w(f" {int(sys_g['multiplicity'][()])}")
            w('</Electronic Spin Multiplicity>')
        w('<Model>')
        w(f" {_decode_str(sys_g['model'][()]) if 'model' in sys_g else 'Unknown'}")
        w('</Model>')
        w('<Nuclear Names>')
        for nm in n_names:
            w(f' {nm}')
        w('</Nuclear Names>')
        _emit_ints('Atomic Numbers', [int(round(v)) for v in atnum])
        _emit_reals('Nuclear Charges', z_chg)
        w('<Nuclear Cartesian Coordinates>')
        for row in coords:
            w(f' {row[0]:22.15E} {row[1]:22.15E} {row[2]:22.15E}')
        w('</Nuclear Cartesian Coordinates>')

        _emit_ints('Primitive Centers', ctr_1)
        _emit_ints('Primitive Types', ptyp)
        _emit_reals('Primitive Exponents', exps)

        if mo_cnt > 0:
            _emit_reals('Molecular Orbital Occupation Numbers', orb['occupations'][:])
            if 'energies_hartree' in orb:
                _emit_reals('Molecular Orbital Energies', orb['energies_hartree'][:])
            if 'spin_types' in orb:
                w('<Molecular Orbital Spin Types>')
                for st in _decode_str_array(orb['spin_types'][:]):
                    w(f' {st}')
                w('</Molecular Orbital Spin Types>')
            c_mo = np.asarray(orb['prim_coeffs_re'][:], dtype=np.float64).reshape(mo_cnt, n_prim)
            w('<Molecular Orbital Primitive Coefficients>')
            for im in range(mo_cnt):
                w('<MO Number>')
                w(f' {im + 1}')
                w('</MO Number>')
                for k in range(0, n_prim, 5):
                    w(' '.join(f'{float(v):22.15E}' for v in c_mo[im, k:k + 5]))
            w('</Molecular Orbital Primitive Coefficients>')

        if 'energy_hartree' in sys_g:
            w('<Energy = T + Vne + Vee + Vnn>')
            w(f" {float(sys_g['energy_hartree'][()]):22.15E}")
            w('</Energy = T + Vne + Vee + Vnn>')
        if 'virial_ratio' in sys_g:
            w('<Virial Ratio (-V/T)>')
            w(f" {float(sys_g['virial_ratio'][()]):22.15E}")
            w('</Virial Ratio (-V/T)>')

        aim_v = _decode_str(sys_g['aim_extended_wfx_version'][()]) if 'aim_extended_wfx_version' in sys_g else 'AIM-WFX-3.0  PYSCF'
        pga_v = _decode_str(sys_g['pga_extended_wfx_version'][()]) if 'pga_extended_wfx_version' in sys_g else ('PGA-WFX-2.0  PYSCF' if is_4c else '')
        w('<AIM Extended WFX Version>')
        w(f' {aim_v}')
        w('</AIM Extended WFX Version>')
        if pga_v:
            w('<PGA Extended WFX Version>')
            w(f' {pga_v}')
            w('</PGA Extended WFX Version>')
        _emit_lxyz('Primitive Exponents Lx Ly Lz', lx, ly, lz)

        if 'c_au' in sys_g:
            w('<Speed of Light au>')
            w(f" {float(sys_g['c_au'][()]):22.15E}")
            w('</Speed of Light au>')
        if 'xc_tier' in sys_g:
            w('<AIM XC Tier>')
            w(f" {int(sys_g['xc_tier'][()])}")
            w('</AIM XC Tier>')
        if 'pair_density_unavailable' in sys_g and int(sys_g['pair_density_unavailable'][()]) != 0:
            w('<AIM Pair Density Unavailable>')
            w(' 1')
            w('</AIM Pair Density Unavailable>')

        if not is_4c and 'edf/unrolled_primitives' in bas:
            eu = bas['edf/unrolled_primitives']
            n_edf = int(eu['n_primitives'][()])
            if n_edf > 0:
                ec1 = np.asarray(eu['center_index'][:], dtype=np.int64) + shift
                elx = np.asarray(eu['lx'][:], dtype=np.int64)
                ely = np.asarray(eu['ly'][:], dtype=np.int64)
                elz = np.asarray(eu['lz'][:], dtype=np.int64)
                eex = np.asarray(eu['exponents'][:], dtype=np.float64)
                ecf = np.asarray(eu['coefficients'][:], dtype=np.float64)
                etp = np.asarray([wfx_format.lxyz_to_keith_type(a, b, c) for a, b, c in zip(elx, ely, elz)], dtype=np.int64)
                w('<Number of EDF Primitives>')
                w(f' {n_edf}')
                w('</Number of EDF Primitives>')
                _emit_ints('EDF Primitive Centers', ec1)
                _emit_ints('EDF Primitive Types', etp)
                _emit_reals('EDF Primitive Exponents', eex)
                _emit_reals('EDF Primitive Coefficients', ecf)
                _emit_lxyz('EDF Primitive Exponents Lx Ly Lz', elx, ely, elz)

        if not is_4c and 'extended_mo_count' in orb and 'extended_prim_coeffs_re' in orb:
            n_ext = int(orb['extended_mo_count'][()])
            c_ext = np.asarray(orb['extended_prim_coeffs_re'][:], dtype=np.float64).reshape(n_ext, n_prim)
            w('<Extended MO Count>')
            w(f' {n_ext}')
            w('</Extended MO Count>')
            w('<Extended MO Primitive Coefficients>')
            for im in range(n_ext):
                w('<MO Number>')
                w(f' {im + 1}')
                w('</MO Number>')
                for k in range(0, n_prim, 5):
                    w(' '.join(f'{float(v):22.15E}' for v in c_ext[im, k:k + 5]))
            w('</Extended MO Primitive Coefficients>')

        if 'ext_efield_au' in fld and 'ext_bfield_au' in fld:
            ef = np.asarray(fld['ext_efield_au'][:], dtype=np.float64)
            bf = np.asarray(fld['ext_bfield_au'][:], dtype=np.float64)
            if np.any(ef != 0.0) or np.any(bf != 0.0):
                w('<External Electromagnetic Fields>')
                w(f' {ef[0]:22.15E} {ef[1]:22.15E} {ef[2]:22.15E}')
                w(f' {bf[0]:22.15E} {bf[1]:22.15E} {bf[2]:22.15E}')
                w(' 0.000000000000000E+00 0.000000000000000E+00 0.000000000000000E+00 0.000000000000000E+00 0.000000000000000E+00 0.000000000000000E+00')
                w('</External Electromagnetic Fields>')

        if 'state_ensemble' in rdm:
            gens = rdm['state_ensemble']
            n_st = int(gens['state_count'][()])
            w('<State Ensemble Metadata>')
            w(f' {n_st}')
            sidx = np.asarray(gens['state_index'][:], dtype=np.int64) + shift
            smul = np.asarray(gens['multiplicity'][:], dtype=np.int64)
            sirr = np.asarray(gens['irrep'][:], dtype=np.int64)
            swt = np.asarray(gens['weight'][:], dtype=np.float64)
            sene = np.asarray(gens['energy_hartree'][:], dtype=np.float64)
            slbl = _decode_str_array(gens['label'][:])
            for i in range(n_st):
                w(f' {int(sidx[i])} {int(smul[i])} {int(sirr[i])} {swt[i]:22.15E} {sene[i]:22.15E} {slbl[i]}')
            w('</State Ensemble Metadata>')

        if not is_4c and 'state_specific_1rdm' in rdm:
            gss = rdm['state_specific_1rdm']
            sidx = np.asarray(gss['state_index'][:], dtype=np.int64) + shift
            sknd = _decode_str_array(gss['kind'][:])
            mats = np.asarray(gss['matrices'][:], dtype=np.float64)
            w('<State Specific 1-RDMs>')
            for i in range(len(sidx)):
                w('<RDM Block>')
                w(f' {int(sidx[i])}  {sknd[i]}')
                flat = mats[i].ravel()
                for k in range(0, flat.size, 5):
                    w(' '.join(f'{float(v):22.15E}' for v in flat[k:k + 5]))
                w('</RDM Block>')
            w('</State Specific 1-RDMs>')

        if not is_4c and 'active_2rdm' in rdm:
            ga2 = rdm['active_2rdm']
            n_act = int(ga2['n_active'][()])
            w('<Active 2-RDMs>')
            w(f' {n_act}')
            if n_act > 0 and 'active_mo_indices' in ga2:
                aidx = np.asarray(ga2['active_mo_indices'][:], dtype=np.int64) + shift
                w(' ' + ' '.join(str(int(x)) for x in aidx))
                if 'tensors' in ga2 and 'state_index' in ga2:
                    sidx = np.asarray(ga2['state_index'][:], dtype=np.int64) + shift
                    tens = np.asarray(ga2['tensors'][:], dtype=np.float64)
                    for i in range(len(sidx)):
                        w('<2RDM Block>')
                        w(f' {int(sidx[i])}')
                        flat = tens[i].ravel()
                        for k in range(0, flat.size, 5):
                            w(' '.join(f'{float(v):22.15E}' for v in flat[k:k + 5]))
                        w('</2RDM Block>')
            w('</Active 2-RDMs>')

        if 'multicomponent' in root and 'n_species' in root['multicomponent'] and int(root['multicomponent']['n_species'][()]) > 0:
            g_mc = root['multicomponent']
            n_sp = int(g_mc['n_species'][()])
            frame = _decode_str(g_mc['coordinate_frame'][()]) if 'coordinate_frame' in g_mc else 'body_frame'
            rdm_norm_i = int(g_mc['rdm_norm'][()]) if 'rdm_norm' in g_mc else 1
            rdm_norm_s = 'UNIT' if rdm_norm_i == 2 else 'PARTICLE_COUNTING'
            w('<Non-BO Quantum Species>')
            w(f'<Number of Quantum Species>\n {n_sp}\n</Number of Quantum Species>')
            w(f'<Coordinate Frame>\n {frame}\n</Coordinate Frame>')
            w(f'<RDM Normalization>\n {rdm_norm_s}\n</RDM Normalization>')
            for s in range(n_sp):
                gs = g_mc[f'species_{s}']
                np_cnt = int(gs['n_prims'][()])
                ctr_s = np.asarray(gs['coordinates_bohr'][:], dtype=np.float64).reshape(np_cnt, 3)
                lx_s = np.asarray(gs['lx'][:], dtype=np.int64).reshape(np_cnt)
                ly_s = np.asarray(gs['ly'][:], dtype=np.int64).reshape(np_cnt)
                lz_s = np.asarray(gs['lz'][:], dtype=np.int64).reshape(np_cnt)
                ex_s = np.asarray(gs['exponents'][:], dtype=np.float64).reshape(np_cnt)
                ptyp_s = np.asarray([wfx_format.lxyz_to_keith_type(a, b, c) for a, b, c in zip(lx_s, ly_s, lz_s)], dtype=np.int64)
                w('<Quantum Species>')
                w(f"<Species Symbol>\n {_decode_str(gs['symbol'][()])}\n</Species Symbol>")
                w(f"<Species Mass Me>\n {float(gs['mass_me'][()]):.17e}\n</Species Mass Me>")
                w(f"<Species Charge>\n {float(gs['charge'][()]):.17e}\n</Species Charge>")
                w(f"<Species Spin>\n {float(gs['spin'][()]):.17e}\n</Species Spin>")
                w(f"<Species Statistics>\n {_decode_str(gs['statistics'][()])}\n</Species Statistics>")
                w(f"<Species Particle Count>\n {float(gs['n_particles'][()]):.17e}\n</Species Particle Count>")
                w(f'<Species Number of Primitives>\n {np_cnt}\n</Species Number of Primitives>')
                w('<Species Primitive Centers>')
                for row in ctr_s:
                    w(f' {row[0]:.17e} {row[1]:.17e} {row[2]:.17e}')
                w('</Species Primitive Centers>')
                _emit_ints('Species Primitive Types', ptyp_s)
                _emit_reals('Species Primitive Exponents', ex_s)
                _emit_lxyz('Species Primitive Exponents Lx Ly Lz', lx_s, ly_s, lz_s)
                n_orb_s = int(gs['n_orb'][()]) if 'n_orb' in gs else 0
                if n_orb_s > 0:
                    w(f'<Species Natural Orbitals Count>\n {n_orb_s}\n</Species Natural Orbitals Count>')
                    _emit_reals('Species Natural Orbital Occupations', gs['occ'][:])
                    _emit_reals('Species Natural Orbital Coefficients', gs['orb_coeffs'][:])
                elif 'rdm1' in gs:
                    _emit_reals('Species Primitive 1-RDM', gs['rdm1'][:])
                if 'has_ea_2rdm' in gs and int(gs['has_ea_2rdm'][()]) != 0:
                    ne_o = int(gs['ea_n_e_orb'][()])
                    nsp_o = int(gs['ea_n_sp_orb'][()])
                    w(f'<Species Electron-Nucleus Pair 2-RDM>\n {ne_o} {nsp_o}')
                    flat_ea = np.asarray(gs['gamma_ea'][:], dtype=np.float64).ravel()
                    for k in range(0, flat_ea.size, 5):
                        w(' '.join(f'{float(v):.17e}' for v in flat_ea[k:k + 5]))
                    w('</Species Electron-Nucleus Pair 2-RDM>')
                w('</Quantum Species>')
            w('</Non-BO Quantum Species>')

        if is_4c:
            w('<Relativistic 4c and X2C Spinor Blocks>')
            ham = _decode_str(sys_g['relativistic_hamiltonian'][()]) if 'relativistic_hamiltonian' in sys_g else '4C-DC'
            c_au = float(sys_g['c_au'][()]) if 'c_au' in sys_g else float(lib.param.LIGHT_SPEED)
            w('<Relativistic Hamiltonian>')
            w(f' {ham} {c_au:22.15E}')
            w('</Relativistic Hamiltonian>')
            if 'nuclear_charge_model' in geom:
                w('<Nuclear Charge Distribution>')
                w(f" {_decode_str(geom['nuclear_charge_model'][()])}")
                w('</Nuclear Charge Distribution>')
            if 'nuclear_gaussian_exponents' in geom:
                _emit_reals('Nuclear Gaussian Exponents', geom['nuclear_gaussian_exponents'][:])
            w('<Kramers Symmetry Mode>')
            w(f" {_decode_str(sys_g['kramers_symmetry_mode'][()]) if 'kramers_symmetry_mode' in sys_g else 'KR'}")
            w('</Kramers Symmetry Mode>')

            n_prim_s = 0
            if 'electronic_small/unrolled_primitives' in bas:
                esu = bas['electronic_small/unrolled_primitives']
                n_prim_s = int(esu['n_primitives'][()])
            w('<Small Component Primitive Count>')
            w(f' {n_prim_s}')
            w('</Small Component Primitive Count>')
            if n_prim_s > 0:
                cs1 = np.asarray(esu['center_index'][:], dtype=np.int64) + shift
                slx = np.asarray(esu['lx'][:], dtype=np.int64)
                sly = np.asarray(esu['ly'][:], dtype=np.int64)
                slz = np.asarray(esu['lz'][:], dtype=np.int64)
                sexp = np.asarray(esu['exponents'][:], dtype=np.float64)
                styp = np.asarray([wfx_format.lxyz_to_keith_type(a, b, c) for a, b, c in zip(slx, sly, slz)], dtype=np.int64)
                _emit_ints('Small Component Primitive Centers', cs1)
                _emit_ints('Small Component Primitive Types', styp)
                _emit_reals('Small Component Primitive Exponents', sexp)
                _emit_lxyz('Small Component Primitive Exponents Lx Ly Lz', slx, sly, slz)

            n_sp = int(orb['n_spinors'][()]) if 'n_spinors' in orb else 0
            n_kp = int(orb['n_kramers_pairs'][()]) if 'n_kramers_pairs' in orb else (n_sp // 2)
            w('<Kramers Spinor Count>')
            w(f' {n_sp}')
            w('</Kramers Spinor Count>')
            w('<Kramers Pair Spinor Count>')
            w(f' {n_kp}')
            w('</Kramers Pair Spinor Count>')

            if 'spinor_basis' in orb and n_sp > 0:
                gsp = orb['spinor_basis']
                s_pi = np.asarray(gsp['pair_index'][:], dtype=np.int64) + shift
                s_kp = np.asarray(gsp['kramers_partner'][:], dtype=np.int64)
                s_en = np.asarray(gsp['energies_hartree'][:], dtype=np.float64)
                s_oc = np.asarray(gsp['occupations'][:], dtype=np.float64)
                s_cl = np.asarray(gsp['shell_class'][:], dtype=np.int64) if 'shell_class' in gsp else np.zeros(n_sp, dtype=np.int64)
                sl = np.asarray(gsp['large_alpha_beta_re_im'][:], dtype=np.float64).reshape(n_sp, n_prim, 4)
                ss = (
                    np.asarray(gsp['small_alpha_beta_re_im'][:], dtype=np.float64).reshape(n_sp, n_prim_s, 4)
                    if (n_prim_s > 0 and 'small_alpha_beta_re_im' in gsp) else None
                )
                w('<Quaternion Kramers Spinor Basis>')
                for s in range(n_sp):
                    w('<Spinor Number>')
                    w(f' {s + 1}')
                    w('</Spinor Number>')
                    e_txt = 'UNAVAILABLE' if math.isnan(s_en[s]) else f'{s_en[s]:22.15E}'
                    w(f' {int(s_pi[s])} {int(s_kp[s]):+d} {e_txt} {s_oc[s]:22.15E} {int(s_cl[s])}')
                    w('<Large Spinor AlphaRe AlphaIm BetaRe BetaIm>')
                    for row in sl[s]:
                        w(f' {row[0]:22.15E} {row[1]:22.15E} {row[2]:22.15E} {row[3]:22.15E}')
                    w('</Large Spinor AlphaRe AlphaIm BetaRe BetaIm>')
                    if ss is not None:
                        w('<Small Spinor AlphaRe AlphaIm BetaRe BetaIm>')
                        for row in ss[s]:
                            w(f' {row[0]:22.15E} {row[1]:22.15E} {row[2]:22.15E} {row[3]:22.15E}')
                        w('</Small Spinor AlphaRe AlphaIm BetaRe BetaIm>')
                w('</Quaternion Kramers Spinor Basis>')

            if 'kramers_1rdm' in rdm:
                gk1 = rdm['kramers_1rdm']
                kst = np.asarray(gk1['state_index'][:], dtype=np.int64) + shift
                kkd = _decode_str_array(gk1['kind'][:])
                kdm = np.asarray(gk1['dimension'][:], dtype=np.int64)
                kre = np.asarray(gk1['re'][:], dtype=np.float64)
                kim = np.asarray(gk1['im'][:], dtype=np.float64)
                w('<Kramers State Specific Spinor 1-RDMs>')
                for b in range(len(kst)):
                    d = int(kdm[b])
                    w('<KRDM Block>')
                    w(f' {int(kst[b])}  {kkd[b]}  {d}')
                    _emit_reals('Real Part', kre[b].reshape(d, d))
                    _emit_reals('Imag Part', kim[b].reshape(d, d))
                    w('</KRDM Block>')
                w('</Kramers State Specific Spinor 1-RDMs>')

            if 'kramers_active_2rdm' in rdm:
                gk2 = rdm['kramers_active_2rdm']
                n_roots = int(gk2['n_roots'][()])
                n_act = int(gk2['n_active'][()])
                n_sph = int(gk2['n_spinors'][()])
                amap1 = np.asarray(gk2['active_spinor_map'][:], dtype=np.int64) + shift
                kst = np.asarray(gk2['state_index'][:], dtype=np.int64) + shift
                kkd = _decode_str_array(gk2['kind'][:])
                kre = np.asarray(gk2['re'][:], dtype=np.float64)
                kim = np.asarray(gk2['im'][:], dtype=np.float64)
                w('<Kramers State Specific Active 2-RDMs>')
                w(f' {n_roots} {n_act} {n_sph}')
                _emit_ints('Active Spinor Map', amap1)
                for b in range(len(kst)):
                    w('<K2RDM Block>')
                    w(f' {int(kst[b])}  {kkd[b]}  {n_act}')
                    _emit_reals('Real Part', kre[b])
                    _emit_reals('Imag Part', kim[b])
                    w('</K2RDM Block>')
                w('</Kramers State Specific Active 2-RDMs>')

            w('</Relativistic 4c and X2C Spinor Blocks>')

        w('<End of WFX File>')

    out_p = Path(wfx_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return str(out_p)


# ---------------------------------------------------------------------------
# Direct PySCF -> AIM HDF5 Writer
# ---------------------------------------------------------------------------

def _resolve_nuclear_and_edf(mol, restore_ecp_edf, edf_primitives):
    if edf_primitives is not None:
        edf = dict(edf_primitives)
        if edf.get('true_nuclear_charges') is not None:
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
    return np.asarray(mol.atom_charges(), dtype=np.float64), None


def _write_mol_geometry(g_geom, mol, atomic_charges_override=None):
    n_at = int(mol.natm)
    at_nums = np.array([
        float(int(round(mol.atom_charge(ia))) or gto.charge(mol.atom_pure_symbol(ia)))
        for ia in range(n_at)
    ], dtype=np.float64)
    z_chg = (
        np.asarray(atomic_charges_override, dtype=np.float64)
        if atomic_charges_override is not None
        else np.asarray(mol.atom_charges(), dtype=np.float64)
    )
    coords = np.asarray(mol.atom_coords(), dtype=np.float64).reshape(n_at, 3)
    names = [f'{mol.atom_pure_symbol(ia)}{ia + 1}' for ia in range(n_at)]

    g_geom.create_dataset('n_atoms', data=np.int32(n_at))
    g_geom.create_dataset('atomic_numbers', data=at_nums)
    g_geom.create_dataset('nuclear_charges', data=z_chg)
    g_geom.create_dataset('coordinates_bohr', data=coords)
    _put_str_array(g_geom, 'nuclear_names', names, min_len=8)

    zetas = np.array([float(mol._env[mol._atm[ia, gto.mole.PTR_ZETA]]) for ia in range(n_at)], dtype=np.float64)
    if np.any(zetas > 0.0):
        _put_str_scalar(g_geom, 'nuclear_charge_model', 'GAUSSIAN')
        g_geom.create_dataset('nuclear_gaussian_exponents', data=zetas)
    else:
        _put_str_scalar(g_geom, 'nuclear_charge_model', 'POINT')


def _write_pyscf_integrals(g_int, mol, mf_opt=None, include_2e=False, tau=1e-13, producer=None):
    nao = int(mol.nao)
    g_int.create_dataset('has_integrals', data=np.int32(1))
    _put_str_scalar(g_int, 'basis_space', 'contracted_ao')
    g_int.create_dataset('n_basis', data=np.int32(nao))
    _put_str_scalar(g_int, 'eri_notation', 'chemist_pq_rs')
    _put_str_scalar(g_int, 'provider', producer or AIMH5_PRODUCER)
    g_int.create_dataset('core_energy_hartree', data=np.float64(mol.energy_nuc()))

    g1e = g_int.create_group('one_electron')
    s1 = mol.intor_symmetric('int1e_ovlp')
    t1 = mol.intor_symmetric('int1e_kin')
    v1 = mol.intor_symmetric('int1e_nuc')
    g1e.create_dataset('overlap', data=np.asarray(s1, dtype=np.float64))
    g1e.create_dataset('kinetic', data=np.asarray(t1, dtype=np.float64))
    g1e.create_dataset('nuclear_attraction', data=np.asarray(v1, dtype=np.float64))

    has_ecp = bool(getattr(mol, 'has_ecp', lambda: False)())
    if has_ecp:
        ecp1 = mol.intor_symmetric('ECPscalar')
        g1e.create_dataset('ecp', data=np.asarray(ecp1, dtype=np.float64))
    else:
        ecp1 = None

    hcore = None
    if mf_opt is not None and hasattr(mf_opt, 'get_hcore'):
        try:
            hc = np.asarray(mf_opt.get_hcore())
            if hc.shape == (nao, nao) and np.isrealobj(hc):
                hcore = np.asarray(hc, dtype=np.float64)
        except Exception:
            hcore = None
    if hcore is None:
        hcore = t1 + v1 + (ecp1 if ecp1 is not None else 0.0)
    g1e.create_dataset('core_hamiltonian', data=np.asarray(hcore, dtype=np.float64))

    if mf_opt is not None and hasattr(mf_opt, 'get_fock') and getattr(mf_opt, 'mo_coeff', None) is not None:
        try:
            fock = np.asarray(mf_opt.get_fock())
            if fock.shape == (nao, nao) and np.isrealobj(fock):
                g1e.create_dataset('fock', data=np.asarray(fock, dtype=np.float64))
        except Exception:
            pass

    g1e.create_dataset('multipole_origin_bohr', data=np.zeros(3, dtype=np.float64))
    dip = mol.intor('int1e_r', comp=3)
    g1e.create_dataset('dipole', data=np.asarray(dip, dtype=np.float64))

    if include_2e:
        eri = mol.intor('int2e', aosym='s1').reshape(nao, nao, nao, nao)
        idx_list = []
        val_list = []
        tau_f = float(tau)
        for p in range(nao):
            for q in range(p + 1):
                pq = (p * (p + 1)) // 2 + q
                for r in range(nao):
                    for s in range(r + 1):
                        rs = (r * (r + 1)) // 2 + s
                        if pq < rs:
                            continue
                        v = float(eri[p, q, r, s])
                        if abs(v) > tau_f:
                            idx_list.append((p, q, r, s))
                            val_list.append(v)
        g2e = g_int.create_group('two_electron')
        _put_str_scalar(g2e, 'storage_mode', 'sparse_coo')
        g2e.create_dataset('screening_threshold', data=np.float64(tau_f))
        g2e.create_dataset('n_nonzero', data=np.int64(len(val_list)))
        g2e.create_dataset('symmetry_fold', data=np.int32(8))
        if val_list:
            g2e.create_dataset('indices', data=np.asarray(idx_list, dtype=np.int32))
            g2e.create_dataset('values_re', data=np.asarray(val_list, dtype=np.float64))


def _write_scalar_system(
    g_sys, mol, *, title_str, model_str, energy_tot, virial_ratio=2.0,
    mult=None, is_spinor=False, is_spin_free=True, c_au=None,
    pair_density_unavailable=False, xc_tier=None,
    net_charge_override=None, n_electrons_override=None,
    n_alpha_override=None, n_beta_override=None,
):
    neleca, nelecb = mol.nelec
    nelec_tot = float(n_electrons_override) if n_electrons_override is not None else float(neleca + nelecb)
    na_v = float(n_alpha_override) if n_alpha_override is not None else float(neleca)
    nb_v = float(n_beta_override) if n_beta_override is not None else float(nelecb)
    if mult is None:
        mult = int(round(abs(na_v - nb_v))) + 1
    net_chg = float(net_charge_override) if net_charge_override is not None else float(mol.charge)
    _put_str_scalar(g_sys, 'title', title_str)
    _put_str_scalar(g_sys, 'keywords', 'GTO')
    _put_str_scalar(g_sys, 'model', model_str)
    g_sys.create_dataset('net_charge', data=np.float64(net_chg))
    g_sys.create_dataset('n_electrons', data=np.float64(nelec_tot))
    if abs(na_v - round(na_v)) < 1e-9:
        g_sys.create_dataset('n_alpha_electrons', data=np.int32(round(na_v)))
    if abs(nb_v - round(nb_v)) < 1e-9:
        g_sys.create_dataset('n_beta_electrons', data=np.int32(round(nb_v)))
    g_sys.create_dataset('multiplicity', data=np.int32(mult))
    g_sys.create_dataset('n_perturbations', data=np.int32(0))
    if energy_tot is not None:
        g_sys.create_dataset('energy_hartree', data=np.float64(energy_tot))
    g_sys.create_dataset('virial_ratio', data=np.float64(virial_ratio))
    g_sys.create_dataset('is_four_component', data=np.int32(0))
    g_sys.create_dataset('is_spinor', data=np.int32(1 if is_spinor else 0))
    g_sys.create_dataset('is_spin_free', data=np.int32(1 if is_spin_free else 0))
    g_sys.create_dataset('c_au', data=np.float64(c_au if c_au is not None else lib.param.LIGHT_SPEED))
    _put_str_scalar(g_sys, 'aim_extended_wfx_version', f'{wfx_format.AIM_WFX_VERSION}  {wfx_format.PGA_WFX_GENERATOR}')
    _put_str_scalar(g_sys, 'pga_extended_wfx_version', f'{wfx_format.PGA_WFX_VERSION}  {wfx_format.PGA_WFX_GENERATOR}')
    g_sys.create_dataset('pair_density_unavailable', data=np.int32(1 if pair_density_unavailable else 0))
    if xc_tier is not None:
        g_sys.create_dataset('xc_tier', data=np.int32(xc_tier))


def _write_scalar_basis_and_edf(g_bas, mol, prim_centers_1based, prim_types, prim_exps, edf):
    n_prim = int(len(prim_exps))
    lxyz = np.asarray([wfx_format.keith_type_to_lxyz(int(t)) for t in prim_types], dtype=np.int32).reshape(n_prim, 3)
    _write_unrolled_primitives(
        g_bas, 'electronic_scalar',
        np.asarray(prim_centers_1based, dtype=np.int32) - 1,
        lxyz, prim_exps,
    )
    if edf is not None and len(edf.get('exponents', [])) > 0:
        n_edf = int(len(edf['exponents']))
        elxyz = np.asarray([wfx_format.keith_type_to_lxyz(int(t)) for t in edf['types']], dtype=np.int32).reshape(n_edf, 3)
        _write_unrolled_primitives(
            g_bas, 'edf',
            np.asarray(edf['centers'], dtype=np.int32) - 1,
            elxyz, edf['exponents'], coeffs=edf['coefficients'],
        )


def _write_fields(g_fld, ext_fields=None):
    ef = np.zeros(3, dtype=np.float64)
    bf = np.zeros(3, dtype=np.float64)
    if ext_fields is not None:
        if ext_fields.get('E') is not None:
            ef[:] = np.asarray(ext_fields['E'], dtype=np.float64)
        if ext_fields.get('B') is not None:
            bf[:] = np.asarray(ext_fields['B'], dtype=np.float64)
    g_fld.create_dataset('has_ext_field_frame', data=np.int32(0))
    g_fld.create_dataset('ext_efield_au', data=ef)
    g_fld.create_dataset('ext_bfield_au', data=bf)
    g_fld.create_dataset('london_giao', data=np.int32(0))


def _write_scalar_orbitals(g_orb, core_prim, core_occ, core_ene, core_spins, ext_mo_prim=None):
    n_occ_mo = int(core_prim.shape[1])
    g_orb.create_dataset('mo_count', data=np.int32(n_occ_mo))
    g_orb.create_dataset('occupations', data=np.asarray(core_occ, dtype=np.float64))
    g_orb.create_dataset('energies_hartree', data=np.asarray(core_ene, dtype=np.float64))
    _put_str_array(g_orb, 'spin_types', core_spins, min_len=16)
    g_orb.create_dataset('prim_coeffs_re', data=np.ascontiguousarray(core_prim.T, dtype=np.float64))
    if ext_mo_prim is not None:
        g_orb.create_dataset('extended_mo_count', data=np.int32(ext_mo_prim.shape[1]))
        g_orb.create_dataset('extended_prim_coeffs_re', data=np.ascontiguousarray(ext_mo_prim.T, dtype=np.float64))


def _is_fci_like(obj):
    return isinstance(obj, fci.direct_spin1.FCISolver) or (
        hasattr(obj, 'ci') and hasattr(obj, 'make_rdm12') and not isinstance(obj, scf.hf.SCF)
    )


def _is_ccsd_like(obj):
    return hasattr(obj, 't1') and hasattr(obj, 't2') and hasattr(obj, 'make_rdm1')


def _is_mp2_like(obj):
    return (not _is_ccsd_like(obj)) and hasattr(obj, 't2') and hasattr(obj, 'make_rdm1')


def _recover_fci_mol_and_mo(fci_obj, ref_obj=None):
    mol = getattr(fci_obj, 'mol', None)
    if ref_obj is not None:
        if isinstance(ref_obj, scf.hf.SCF):
            return ref_obj.mol, np.asarray(ref_obj.mo_coeff, dtype=np.float64), ref_obj
        return mol, np.asarray(ref_obj, dtype=np.float64), None
    if getattr(fci_obj, 'mo_coeff', None) is not None:
        return mol, np.asarray(fci_obj.mo_coeff, dtype=np.float64), getattr(fci_obj, '_scf', None)
    if getattr(fci_obj, '_scf', None) is not None:
        return mol, np.asarray(fci_obj._scf.mo_coeff, dtype=np.float64), fci_obj._scf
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
    return mol, mo_coeff, mf_tmp


def write_aimh5(
    h5_path,
    obj,
    *,
    mol_id=None,
    state=None,
    include_integrals=True,
    include_2e=False,
    tau=1e-13,
    restore_ecp_edf=True,
    edf_primitives=None,
    title=None,
    ext_fields=None,
    project_title=None,
):
    '''Export a PySCF calculation object directly into canonical 14-group
    ``AIM HDF5`` (``aimh5`` v1.0, ``libver=('v110', 'v110')``).

    Supports:
      - ``SCF``: ``RHF``, ``ROHF``, ``UHF``, ``RKS``, ``UKS``, ``sfx2c1e``, ``x2c1e``, ``GHF``, ``DHF`` (4c)
      - ``CASSCF`` / ``SA-CASSCF`` / ``CASCI`` / ``FCI`` (with active 1-RDM & 2-RDM)
      - ``KRGASSCF`` / ``KRCASSCF`` / ``KRRASSCF`` / ``KUGASSCF`` (4c spinors + Kramers 1-RDM + active 2-RDM)
      - ``MP2`` / ``CCSD`` (natural orbitals + ``pair_density_unavailable=1``)
    '''
    from pyscf.mcscf.krgasscf import KRGASSCF
    from pyscf.neo import aim_rdm

    h5_p, mid = _split_h5_spec(h5_path, mol_id=mol_id)

    if aim_rdm.is_neo_object(obj):
        cneo = aim_rdm.extract_cneo_state(obj, state=state, include_2rdm=True)
        mc_payload = wfx_format._build_cneo_multicomponent_payload(cneo, occ_tol=1e-14)
        e_info = cneo['electron']
        e_mol = e_info['mol']
        z_chg = np.asarray(e_mol.atom_charges(), dtype=np.float64)
        edf = None
        if restore_ecp_edf and bool(getattr(e_mol, 'has_ecp', lambda: False)()):
            edf = wfx_format.build_default_ecp_edf_primitives(e_mol)
        state_ensemble = cneo.get('state_ensemble')
        if e_info.get('ext_mo_coeff') is not None and e_info.get('active_2rdm') is not None:
            nc_e = int(e_info.get('ncore_e', 0))
            na_e = int(e_info.get('ncas_e', 0))
            ext_c = np.asarray(e_info['ext_mo_coeff'], dtype=np.float64)
            no_coeff = np.asarray(e_info['no_coeff'], dtype=np.float64)
            no_occ = np.asarray(e_info['no_occ'], dtype=np.float64)
            prim_c, prim_t, prim_e, ext_mo_prim = wfx_format.unfold_mo_to_raw_primitives(e_mol, ext_c)
            occ_idx = np.where(np.abs(no_occ) > 1e-14)[0]
            if occ_idx.size == 0:
                occ_idx = np.arange(no_occ.size)
            _, _, _, core_prim = wfx_format.unfold_mo_to_raw_primitives(e_mol, no_coeff[:, occ_idx])
            core_occ = no_occ[occ_idx]
            core_ene = np.zeros(occ_idx.size, dtype=np.float64)
            core_spins = ['Alpha and Beta'] * int(occ_idx.size)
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
            prim_c, prim_t, prim_e, ext_mo_prim = wfx_format.unfold_mo_to_raw_primitives(e_mol, no_coeff)
            occ_idx = np.where(np.abs(no_occ) > 1e-14)[0]
            if occ_idx.size == 0:
                occ_idx = np.arange(n_no)
            core_prim = ext_mo_prim[:, occ_idx]
            core_occ = no_occ[occ_idx]
            core_ene = np.zeros(occ_idx.size, dtype=np.float64)
            core_spins = ['Alpha and Beta'] * int(occ_idx.size)
            state_rdms = [{'state_idx': 1, 'kind': 'CI_UNRELAXED', 'rdm': np.diag(no_occ)}]
            active_2rdms = {
                'act_idx': list(range(1, n_no + 1)),
                'states': [{'state_idx': 1, 'rdm2': e_info['active_2rdm']}],
            }
        elif e_info['is_unrestricted'] or (
            isinstance(e_info['mo_coeff'], (tuple, list))
            or (isinstance(e_info['mo_coeff'], np.ndarray) and e_info['mo_coeff'].ndim == 3)
        ):
            mo_a, mo_b = np.asarray(e_info['mo_coeff'][0], dtype=np.float64), np.asarray(e_info['mo_coeff'][1], dtype=np.float64)
            occ_a, occ_b = np.asarray(e_info['mo_occ'][0], dtype=np.float64), np.asarray(e_info['mo_occ'][1], dtype=np.float64)
            ene_a, ene_b = np.asarray(e_info['mo_energy'][0], dtype=np.float64), np.asarray(e_info['mo_energy'][1], dtype=np.float64)
            prim_c, prim_t, prim_e, ext_mo_prim = wfx_format.unfold_mo_to_raw_primitives(e_mol, mo_a)
            _, _, _, mo_b_prim = wfx_format.unfold_mo_to_raw_primitives(e_mol, mo_b)
            ia = np.where(np.abs(occ_a) > 1e-14)[0]
            ib = np.where(np.abs(occ_b) > 1e-14)[0]
            core_prim = np.hstack([ext_mo_prim[:, ia], mo_b_prim[:, ib]])
            core_occ = np.concatenate([occ_a[ia], occ_b[ib]])
            core_ene = np.concatenate([ene_a[ia], ene_b[ib]])
            core_spins = ['Alpha'] * len(ia) + ['Beta'] * len(ib)
            state_rdms = None
            active_2rdms = None
        else:
            mo_c = np.asarray(e_info['mo_coeff'], dtype=np.float64)
            mo_o = np.asarray(e_info['mo_occ'], dtype=np.float64)
            mo_e = np.asarray(e_info['mo_energy'], dtype=np.float64)
            occ_idx = np.where(np.abs(mo_o) > 1e-14)[0]
            if occ_idx.size == 0:
                occ_idx = np.arange(min(1, mo_c.shape[1]))
            prim_c, prim_t, prim_e, core_prim = wfx_format.unfold_mo_to_raw_primitives(e_mol, mo_c[:, occ_idx])
            ext_mo_prim = None
            core_occ = mo_o[occ_idx]
            core_ene = mo_e[occ_idx]
            core_spins = ['Alpha and Beta'] * int(occ_idx.size)
            state_rdms = None
            active_2rdms = None

        mf_int = None
        if include_integrals:
            raw_obj = obj[0] if isinstance(obj, tuple) else obj
            if hasattr(raw_obj, 'components') and 'e' in raw_obj.components:
                mf_int = raw_obj.components['e']
            elif hasattr(raw_obj, '_scf') and hasattr(raw_obj._scf, 'components'):
                mf_int = raw_obj._scf.components['e']
            elif hasattr(raw_obj, 'mf') and hasattr(raw_obj.mf, 'components'):
                mf_int = raw_obj.mf.components['e']

        net_chg = float(np.sum(z_chg) - e_info['n_electrons'])
        return _write_scalar_payload_aimh5(
            h5_p, mid, e_mol, z_chg, edf,
            prim_c, prim_t, prim_e,
            core_prim, core_occ, core_ene, core_spins,
            ext_mo_prim=ext_mo_prim,
            state_ensemble=state_ensemble,
            state_rdms=state_rdms,
            active_2rdms=active_2rdms,
            energy_tot=cneo['energy_tot'],
            model_str=cneo['model'],
            title_str=title or f"CNEO-PySCF {cneo['model']} root {cneo['root']}",
            pair_density_unavailable=cneo['pair_density_unavailable'],
            mf_integrals=mf_int,
            include_2e=include_2e, tau=tau, ext_fields=ext_fields, project_title=project_title,
            multicomponent=mc_payload,
            cneo_state=cneo,
            producer=AIMH5_CNEO_PRODUCER,
            mult=e_info['mult'],
            net_charge_override=net_chg,
            n_electrons_override=e_info['n_electrons'],
            n_alpha_override=e_info['n_alpha'],
            n_beta_override=e_info['n_beta'],
        )

    ref_obj = None
    if isinstance(obj, tuple) and len(obj) == 2:
        obj, ref_obj = obj

    # Dispatch 1: 4c DHF / RDHF or KRGASSCF
    is_krga = isinstance(obj, KRGASSCF)
    is_dhf = isinstance(obj, scf.dhf.DHF)
    if (is_krga and obj.basis_kind == '4c') or is_dhf:
        return _write_4c_object_to_aimh5(
            h5_p, mid, obj, state=state,
            restore_ecp_edf=restore_ecp_edf, edf_primitives=edf_primitives,
            title=title, ext_fields=ext_fields, project_title=project_title,
        )

    # Dispatch 2: 2c KRGASSCF
    if is_krga:
        mol = obj.mol
        atomic_Z, edf = _resolve_nuclear_and_edf(mol, restore_ecp_edf, edf_primitives)
        if state is None:
            if getattr(obj, '_last_state_data', None) is not None:
                g1_sp = obj._last_state_data['g1_sa']
                g2_sp = obj._last_state_data['g2_sa']
            else:
                pairs = [obj.fcisolver.make_rdm12(c) for c in obj.ci]
                g1_sp = sum(w * p[0] for w, p in zip(obj.weights, pairs))
                g2_sp = sum(w * p[1] for w, p in zip(obj.weights, pairs))
            e_tot = float(obj.e_tot)
        else:
            g1_sp, g2_sp = obj.fcisolver.make_rdm12(obj.ci[int(state)])
            e_tot = float(obj.e_states[int(state)])

        unf = wfx_format.unfold_spinors_to_quaternion_primitives(
            mol, obj._scf, obj.mo_coeff, c_light=obj.c_light
        )
        n_occ_sp = 2 * (obj.ncore_pairs + obj.nact_pairs)
        D_occ_sp = np.zeros((n_occ_sp, n_occ_sp), dtype=np.complex128)
        if obj.ncore_pairs > 0:
            nc2 = 2 * obj.ncore_pairs
            D_occ_sp[:nc2, :nc2] = np.eye(nc2, dtype=np.complex128)
        if obj.nact_pairs > 0:
            nc2 = 2 * obj.ncore_pairs
            D_occ_sp[nc2:, nc2:] = g1_sp
        D_full_sp = np.zeros((obj.n_spinors, obj.n_spinors), dtype=np.complex128)
        D_full_sp[:n_occ_sp, :n_occ_sp] = D_occ_sp

        C_NO, occ_no, scalar_rdms = wfx_format._build_scalar_natural_orbitals_from_spinors(
            mol, unf['ua_L'], unf['ub_L'], [D_full_sp]
        )
        D_scalar = scalar_rdms[0]
        prim_c, prim_t, prim_e, ext_mo_prim = wfx_format.unfold_mo_to_raw_primitives(mol, C_NO)
        occ_idx = np.where(np.abs(occ_no) > 1e-14)[0]
        if occ_idx.size == 0:
            occ_idx = np.arange(C_NO.shape[1])

        model_str = f'{obj.hamiltonian_label}-{obj.__class__.__name__}'
        title_str = title or f'PySCF {model_str}'
        return _write_scalar_payload_aimh5(
            h5_p, mid, mol, atomic_Z, edf,
            prim_c, prim_t, prim_e,
            ext_mo_prim[:, occ_idx], occ_no[occ_idx], np.zeros(len(occ_idx)), ['Alpha and Beta'] * len(occ_idx),
            ext_mo_prim=ext_mo_prim,
            state_rdms=[{'state_idx': 1, 'kind': 'CI_UNRELAXED', 'rdm': D_scalar}],
            active_2rdms=None,
            energy_tot=e_tot,
            model_str=model_str,
            title_str=title_str,
            pair_density_unavailable=True,
            is_spinor=True,
            is_spin_free=(obj.hamiltonian_label == '2C-SF'),
            c_au=obj.c_light,
            mf_integrals=getattr(obj, '_scf', None) if include_integrals else None,
            include_2e=include_2e, tau=tau, ext_fields=ext_fields, project_title=project_title,
        )

    # Dispatch 3: CASSCF / SA-CASSCF / CASCI
    if isinstance(obj, mcscf.casci.CASBase):
        mol = obj.mol
        atomic_Z, edf = _resolve_nuclear_and_edf(mol, restore_ecp_edf, edf_primitives)
        mo_coeff = np.asarray(obj.mo_coeff, dtype=np.float64)
        _, nmo = mo_coeff.shape
        ncore = int(obj.ncore)
        ncas = int(obj.ncas)

        is_sa = isinstance(obj.ci, (list, tuple)) and hasattr(obj, 'weights')
        if is_sa:
            if hasattr(obj.fcisolver, 'states_make_rdm12'):
                dm1_list, dm2_list = obj.fcisolver.states_make_rdm12(obj.ci, ncas, obj.nelecas)
            else:
                pairs = [obj.fcisolver.make_rdm12(c, ncas, obj.nelecas) for c in obj.ci]
                dm1_list = [p[0] for p in pairs]
                dm2_list = [p[1] for p in pairs]
            if state is None:
                weights = np.asarray(obj.weights, dtype=np.float64)
                weights = weights / np.sum(weights)
                rdm1_act = np.einsum('k,kpq->pq', weights, dm1_list)
                rdm2_act = np.einsum('k,kpqrs->pqrs', weights, dm2_list)
                e_tot = float(np.dot(weights, obj.e_states)) if hasattr(obj, 'e_states') else float(obj.e_tot)
            else:
                rdm1_act = np.asarray(dm1_list[int(state)], dtype=np.float64)
                rdm2_act = np.asarray(dm2_list[int(state)], dtype=np.float64)
                e_tot = float(obj.e_states[int(state)]) if hasattr(obj, 'e_states') else float(obj.e_tot)
        else:
            ci_use = obj.ci[int(state)] if (state is not None and isinstance(obj.ci, (list, tuple))) else obj.ci
            rdm1_act, rdm2_act = obj.fcisolver.make_rdm12(ci_use, ncas, obj.nelecas)
            e_tot = float(obj.e_tot)

        rdm1_act = 0.5 * (np.asarray(rdm1_act, dtype=np.float64) + np.asarray(rdm1_act, dtype=np.float64).T)
        rdm2_act = np.asarray(rdm2_act, dtype=np.float64)
        D_mo = np.zeros((nmo, nmo), dtype=np.float64)
        if ncore > 0:
            D_mo[:ncore, :ncore] = 2.0 * np.eye(ncore)
        if ncas > 0:
            D_mo[ncore:ncore + ncas, ncore:ncore + ncas] = rdm1_act

        nat_occ, nat_u = np.linalg.eigh(D_mo)
        order = np.argsort(-nat_occ)
        nat_occ = np.maximum(nat_occ[order], 0.0)
        nat_mo = mo_coeff @ nat_u[:, order]
        occ_idx = np.where(nat_occ > 1e-14)[0]
        if occ_idx.size == 0:
            occ_idx = np.arange(nmo)

        prim_c, prim_t, prim_e, ext_mo_prim = wfx_format.unfold_mo_to_raw_primitives(mol, mo_coeff)
        _, _, _, nat_prim = wfx_format.unfold_mo_to_raw_primitives(mol, nat_mo[:, occ_idx])

        state_ensemble = None
        if is_sa and hasattr(obj, 'e_states'):
            state_ensemble = [
                {
                    'state_idx': k + 1,
                    'mult': int(mol.spin) + 1,
                    'irrep_id': 1,
                    'weight': float(obj.weights[k]),
                    'energy': float(obj.e_states[k]),
                    'label': f'Root_{k + 1}',
                }
                for k in range(len(obj.e_states))
            ]

        model_str = f'SA-CASSCF({ncas}o)' if is_sa else f'{obj.__class__.__name__}({ncas}o)'
        title_str = title or f'PySCF {model_str}'
        active_2rdms = (
            {'act_idx': list(range(ncore + 1, ncore + ncas + 1)), 'states': [{'state_idx': 1, 'rdm2': rdm2_act}]}
            if ncas > 0 else None
        )
        return _write_scalar_payload_aimh5(
            h5_p, mid, mol, atomic_Z, edf,
            prim_c, prim_t, prim_e,
            nat_prim, nat_occ[occ_idx], np.zeros(len(occ_idx)), ['Alpha and Beta'] * len(occ_idx),
            ext_mo_prim=ext_mo_prim,
            state_ensemble=state_ensemble,
            state_rdms=[{'state_idx': 1, 'kind': 'CI_UNRELAXED', 'rdm': D_mo}],
            active_2rdms=active_2rdms,
            energy_tot=e_tot,
            model_str=model_str,
            title_str=title_str,
            pair_density_unavailable=False,
            mf_integrals=getattr(obj, '_scf', None) if include_integrals else None,
            include_2e=include_2e, tau=tau, ext_fields=ext_fields, project_title=project_title,
        )

    # Dispatch 4: FCI solver
    if _is_fci_like(obj):
        mol, mo_coeff, mf_ref = _recover_fci_mol_and_mo(obj, ref_obj=ref_obj)
        atomic_Z, edf = _resolve_nuclear_and_edf(mol, restore_ecp_edf, edf_primitives)
        nmo = mo_coeff.shape[1]
        e_raw = getattr(obj, 'e_tot', getattr(obj, 'eci', 0.0))
        ci_all = obj.ci
        if isinstance(ci_all, (list, tuple)):
            if state is None:
                n_r = len(ci_all)
                w = np.ones(n_r, dtype=np.float64) / float(n_r)
                pairs = [obj.make_rdm12(c, nmo, mol.nelec) for c in ci_all]
                rdm1_act = sum(wk * p[0] for wk, p in zip(w, pairs))
                rdm2_act = sum(wk * p[1] for wk, p in zip(w, pairs))
                e_tot = float(np.mean(e_raw))
            else:
                rdm1_act, rdm2_act = obj.make_rdm12(ci_all[int(state)], nmo, mol.nelec)
                e_tot = float(e_raw[int(state)]) if np.ndim(e_raw) > 0 else float(e_raw)
        else:
            rdm1_act, rdm2_act = obj.make_rdm12(ci_all, nmo, mol.nelec)
            e_tot = float(e_raw)

        rdm1_act = 0.5 * (np.asarray(rdm1_act, dtype=np.float64) + np.asarray(rdm1_act, dtype=np.float64).T)
        rdm2_act = np.asarray(rdm2_act, dtype=np.float64)
        nat_occ, nat_u = np.linalg.eigh(rdm1_act)
        order = np.argsort(-nat_occ)
        nat_occ = np.maximum(nat_occ[order], 0.0)
        nat_mo = mo_coeff @ nat_u[:, order]
        occ_idx = np.where(nat_occ > 1e-14)[0]
        if occ_idx.size == 0:
            occ_idx = np.arange(nmo)

        prim_c, prim_t, prim_e, ext_mo_prim = wfx_format.unfold_mo_to_raw_primitives(mol, mo_coeff)
        _, _, _, nat_prim = wfx_format.unfold_mo_to_raw_primitives(mol, nat_mo[:, occ_idx])
        return _write_scalar_payload_aimh5(
            h5_p, mid, mol, atomic_Z, edf,
            prim_c, prim_t, prim_e,
            nat_prim, nat_occ[occ_idx], np.zeros(len(occ_idx)), ['Alpha and Beta'] * len(occ_idx),
            ext_mo_prim=ext_mo_prim,
            state_rdms=[{'state_idx': 1, 'kind': 'CI_UNRELAXED', 'rdm': rdm1_act}],
            active_2rdms={'act_idx': list(range(1, nmo + 1)), 'states': [{'state_idx': 1, 'rdm2': rdm2_act}]},
            energy_tot=e_tot,
            model_str='FCI',
            title_str=title or 'PySCF FCI',
            pair_density_unavailable=False,
            mf_integrals=mf_ref if include_integrals else None,
            include_2e=include_2e, tau=tau, ext_fields=ext_fields, project_title=project_title,
        )

    # Dispatch 5: MP2 / CCSD
    if _is_ccsd_like(obj) or _is_mp2_like(obj):
        mf_ref = getattr(obj, '_scf', None)
        mol = getattr(obj, 'mol', None) or mf_ref.mol
        atomic_Z, edf = _resolve_nuclear_and_edf(mol, restore_ecp_edf, edf_primitives)
        mo_coeff = getattr(obj, 'mo_coeff', None)
        if mo_coeff is None and mf_ref is not None:
            mo_coeff = mf_ref.mo_coeff
        dm1 = obj.make_rdm1()
        e_tot = float(getattr(obj, 'e_tot', 0.0))
        model_str = obj.__class__.__name__.upper()

        if isinstance(dm1, (tuple, list)) or (isinstance(dm1, np.ndarray) and dm1.ndim == 3):
            mo_a = np.asarray(mo_coeff[0], dtype=np.float64)
            mo_b = np.asarray(mo_coeff[1], dtype=np.float64)
            dm_a = 0.5 * (np.asarray(dm1[0], dtype=np.float64) + np.asarray(dm1[0], dtype=np.float64).T)
            dm_b = 0.5 * (np.asarray(dm1[1], dtype=np.float64) + np.asarray(dm1[1], dtype=np.float64).T)
            occ_a, u_a = np.linalg.eigh(dm_a)
            occ_b, u_b = np.linalg.eigh(dm_b)
            ord_a, ord_b = np.argsort(-occ_a), np.argsort(-occ_b)
            occ_a = np.maximum(occ_a[ord_a], 0.0)
            occ_b = np.maximum(occ_b[ord_b], 0.0)
            no_a = mo_a @ u_a[:, ord_a]
            no_b = mo_b @ u_b[:, ord_b]
            ia = np.where(occ_a > 1e-14)[0]
            ib = np.where(occ_b > 1e-14)[0]
            prim_c, prim_t, prim_e, prim_ab = wfx_format.unfold_mo_to_raw_primitives(
                mol, np.hstack([no_a[:, ia], no_b[:, ib]])
            )
            core_occ = np.concatenate([occ_a[ia], occ_b[ib]])
            core_spins = ['Alpha'] * len(ia) + ['Beta'] * len(ib)
            core_ene = np.zeros(len(core_occ), dtype=np.float64)
            core_prim = prim_ab
        else:
            mo_c = np.asarray(mo_coeff, dtype=np.float64)
            dm_r = 0.5 * (np.asarray(dm1, dtype=np.float64) + np.asarray(dm1, dtype=np.float64).T)
            occ_r, u_r = np.linalg.eigh(dm_r)
            ord_r = np.argsort(-occ_r)
            occ_r = np.maximum(occ_r[ord_r], 0.0)
            no_r = mo_c @ u_r[:, ord_r]
            ir = np.where(occ_r > 1e-14)[0]
            prim_c, prim_t, prim_e, core_prim = wfx_format.unfold_mo_to_raw_primitives(mol, no_r[:, ir])
            core_occ = occ_r[ir]
            core_spins = ['Alpha and Beta'] * len(ir)
            core_ene = np.zeros(len(core_occ), dtype=np.float64)

        return _write_scalar_payload_aimh5(
            h5_p, mid, mol, atomic_Z, edf,
            prim_c, prim_t, prim_e,
            core_prim, core_occ, core_ene, core_spins,
            energy_tot=e_tot,
            model_str=model_str,
            title_str=title or f'PySCF {model_str}',
            pair_density_unavailable=True,
            mf_integrals=mf_ref if include_integrals else None,
            include_2e=include_2e, tau=tau, ext_fields=ext_fields, project_title=project_title,
        )

    # Dispatch 6: SCF (RHF, ROHF, UHF, RKS, UKS, sfx2c1e, x2c1e, GHF)
    if isinstance(obj, scf.hf.SCF) or hasattr(obj, 'mo_coeff'):
        mol = obj.mol
        atomic_Z, edf = _resolve_nuclear_and_edf(mol, restore_ecp_edf, edf_primitives)
        e_tot = float(getattr(obj, 'e_tot', 0.0))
        is_dft = isinstance(obj, dft.rks.KohnShamDFT) or ('KS' in obj.__class__.__name__.upper())
        model_str = obj.__class__.__name__.upper()

        # 2-component complex X2C / GHF
        if isinstance(obj, scf.ghf.GHF) or (hasattr(obj, 'with_x2c') and np.iscomplexobj(obj.mo_coeff)):
            mo_sp = np.asarray(obj.mo_coeff, dtype=np.complex128)
            occ_sp = np.asarray(obj.mo_occ, dtype=np.float64)
            unf = wfx_format.unfold_spinors_to_quaternion_primitives(mol, obj, mo_sp)
            D_sp = np.diag(occ_sp.astype(np.complex128))
            C_NO, occ_no, _ = wfx_format._build_scalar_natural_orbitals_from_spinors(
                mol, unf['ua_L'], unf['ub_L'], [D_sp]
            )
            occ_idx = np.where(occ_no > 1e-14)[0]
            if occ_idx.size == 0:
                occ_idx = np.arange(min(1, C_NO.shape[1]))
            prim_c, prim_t, prim_e, core_prim = wfx_format.unfold_mo_to_raw_primitives(mol, C_NO[:, occ_idx])
            return _write_scalar_payload_aimh5(
                h5_p, mid, mol, atomic_Z, edf,
                prim_c, prim_t, prim_e,
                core_prim, occ_no[occ_idx], np.zeros(len(occ_idx)), ['Alpha and Beta'] * len(occ_idx),
                energy_tot=e_tot,
                model_str=model_str,
                title_str=title or f'PySCF {model_str}',
                pair_density_unavailable=True,
                is_spinor=True,
                is_spin_free=False,
                mf_integrals=obj if include_integrals else None,
                include_2e=include_2e, tau=tau, ext_fields=ext_fields, project_title=project_title,
            )

        is_uhf = isinstance(obj.mo_coeff, (tuple, list)) or (
            isinstance(obj.mo_coeff, np.ndarray) and obj.mo_coeff.ndim == 3
        )
        if is_uhf:
            mo_a = np.asarray(obj.mo_coeff[0], dtype=np.float64)
            mo_b = np.asarray(obj.mo_coeff[1], dtype=np.float64)
            occ_a = np.asarray(obj.mo_occ[0], dtype=np.float64)
            occ_b = np.asarray(obj.mo_occ[1], dtype=np.float64)
            ene_a = np.asarray(obj.mo_energy[0], dtype=np.float64) if getattr(obj, 'mo_energy', None) is not None else np.zeros(mo_a.shape[1])
            ene_b = np.asarray(obj.mo_energy[1], dtype=np.float64) if getattr(obj, 'mo_energy', None) is not None else np.zeros(mo_b.shape[1])
            ia = np.where(occ_a > 1e-14)[0]
            ib = np.where(occ_b > 1e-14)[0]
            prim_c, prim_t, prim_e, prim_ab = wfx_format.unfold_mo_to_raw_primitives(
                mol, np.hstack([mo_a[:, ia], mo_b[:, ib]])
            )
            core_occ = np.concatenate([occ_a[ia], occ_b[ib]])
            core_ene = np.concatenate([ene_a[ia], ene_b[ib]])
            core_spins = ['Alpha'] * len(ia) + ['Beta'] * len(ib)
            return _write_scalar_payload_aimh5(
                h5_p, mid, mol, atomic_Z, edf,
                prim_c, prim_t, prim_e,
                prim_ab, core_occ, core_ene, core_spins,
                energy_tot=e_tot,
                model_str=model_str,
                title_str=title or f'PySCF {model_str}',
                pair_density_unavailable=bool(is_dft),
                mf_integrals=obj if include_integrals else None,
                include_2e=include_2e, tau=tau, ext_fields=ext_fields, project_title=project_title,
            )

        # Restricted RHF / ROHF / RKS / ROKS / sfx2c1e
        mo_coeff = np.asarray(obj.mo_coeff, dtype=np.float64)
        mo_occ = np.asarray(obj.mo_occ, dtype=np.float64)
        mo_ene = np.asarray(obj.mo_energy, dtype=np.float64) if getattr(obj, 'mo_energy', None) is not None else np.zeros(mo_coeff.shape[1])
        open_idx = np.where((mo_occ > 0.5) & (mo_occ < 1.5))[0]
        if open_idx.size > 0 and not is_dft:
            prim_c, prim_t, prim_e, ext_mo_prim = wfx_format.unfold_mo_to_raw_primitives(mol, mo_coeff)
            occ_idx = np.where(mo_occ > 1e-14)[0]
            D_mo = np.diag(mo_occ)
            no = int(open_idx.size)
            eye_o = np.eye(no, dtype=np.float64)
            rdm2_open = np.einsum('uv,xy->uvxy', eye_o, eye_o) - np.einsum('uy,xv->uvxy', eye_o, eye_o)
            return _write_scalar_payload_aimh5(
                h5_p, mid, mol, atomic_Z, edf,
                prim_c, prim_t, prim_e,
                ext_mo_prim[:, occ_idx], mo_occ[occ_idx], mo_ene[occ_idx], ['Alpha and Beta'] * len(occ_idx),
                ext_mo_prim=ext_mo_prim,
                state_rdms=[{'state_idx': 1, 'kind': 'CI_UNRELAXED', 'rdm': D_mo}],
                active_2rdms={'act_idx': [int(i) + 1 for i in open_idx], 'states': [{'state_idx': 1, 'rdm2': rdm2_open}]},
                energy_tot=e_tot,
                model_str=model_str,
                title_str=title or f'PySCF {model_str}',
                pair_density_unavailable=False,
                mf_integrals=obj if include_integrals else None,
                include_2e=include_2e, tau=tau, ext_fields=ext_fields, project_title=project_title,
            )

        occ_idx = np.where(mo_occ > 1e-14)[0]
        if occ_idx.size == 0:
            occ_idx = np.arange(min(1, mo_coeff.shape[1]))
        prim_c, prim_t, prim_e, occ_prim = wfx_format.unfold_mo_to_raw_primitives(mol, mo_coeff[:, occ_idx])
        return _write_scalar_payload_aimh5(
            h5_p, mid, mol, atomic_Z, edf,
            prim_c, prim_t, prim_e,
            occ_prim, mo_occ[occ_idx], mo_ene[occ_idx], ['Alpha and Beta'] * len(occ_idx),
            energy_tot=e_tot,
            model_str=model_str,
            title_str=title or f'PySCF {model_str}',
            pair_density_unavailable=bool(is_dft),
            mf_integrals=obj if include_integrals else None,
            include_2e=include_2e, tau=tau, ext_fields=ext_fields, project_title=project_title,
        )

    raise TypeError(f'Unsupported PySCF object for write_aimh5: {type(obj)!r}')


def _write_scalar_payload_aimh5(
    h5_p, mid, mol, atomic_Z, edf,
    prim_c, prim_t, prim_e,
    core_prim, core_occ, core_ene, core_spins,
    *,
    ext_mo_prim=None,
    state_ensemble=None,
    state_rdms=None,
    active_2rdms=None,
    energy_tot=0.0,
    model_str='Unknown',
    title_str='PySCF Wavefunction',
    pair_density_unavailable=False,
    is_spinor=False,
    is_spin_free=True,
    c_au=None,
    mf_integrals=None,
    include_2e=False,
    tau=1e-13,
    ext_fields=None,
    project_title=None,
    multicomponent=None,
    cneo_state=None,
    producer=None,
    mult=None,
    net_charge_override=None,
    n_electrons_override=None,
    n_alpha_override=None,
    n_beta_override=None,
):
    hf, mol_root, tmp_p = _open_write_target(
        h5_p, mid, project_title=project_title, source_format=wfx_format.AIM_WFX_VERSION,
        title_str=title_str, producer=producer,
    )
    try:
        groups = _create_canonical_groups(mol_root)
        _write_mol_geometry(groups['geometry'], mol, atomic_charges_override=atomic_Z)
        _write_scalar_system(
            groups['system'], mol,
            title_str=title_str, model_str=model_str, energy_tot=energy_tot,
            mult=mult, is_spinor=is_spinor, is_spin_free=is_spin_free, c_au=c_au,
            pair_density_unavailable=pair_density_unavailable,
            net_charge_override=net_charge_override,
            n_electrons_override=n_electrons_override,
            n_alpha_override=n_alpha_override,
            n_beta_override=n_beta_override,
        )
        _write_scalar_basis_and_edf(groups['basis'], mol, prim_c, prim_t, prim_e, edf)
        _write_scalar_orbitals(groups['orbitals'], core_prim, core_occ, core_ene, core_spins, ext_mo_prim=ext_mo_prim)

        g_rdm = groups['rdm']
        if state_ensemble:
            gens = g_rdm.create_group('state_ensemble')
            gens.create_dataset('state_count', data=np.int32(len(state_ensemble)))
            gens.create_dataset('state_index', data=np.asarray([int(s['state_idx']) - 1 for s in state_ensemble], dtype=np.int32))
            gens.create_dataset('multiplicity', data=np.asarray([int(s['mult']) for s in state_ensemble], dtype=np.int32))
            gens.create_dataset('irrep', data=np.asarray([int(s.get('irrep_id', 1)) for s in state_ensemble], dtype=np.int32))
            gens.create_dataset('weight', data=np.asarray([float(s['weight']) for s in state_ensemble], dtype=np.float64))
            gens.create_dataset('energy_hartree', data=np.asarray([float(s['energy']) for s in state_ensemble], dtype=np.float64))
            _put_str_array(gens, 'label', [str(s['label']) for s in state_ensemble], min_len=64)

        if state_rdms:
            dim1 = int(state_rdms[0]['rdm'].shape[0])
            gss = g_rdm.create_group('state_specific_1rdm')
            gss.create_dataset('block_count', data=np.int32(len(state_rdms)))
            gss.create_dataset('dimension', data=np.int32(dim1))
            gss.create_dataset('state_index', data=np.asarray([int(b['state_idx']) - 1 for b in state_rdms], dtype=np.int32))
            _put_str_array(gss, 'kind', [str(b['kind']) for b in state_rdms], min_len=32)
            gss.create_dataset('matrices', data=np.stack([np.asarray(b['rdm'], dtype=np.float64) for b in state_rdms], axis=0))

        if active_2rdms:
            aidx = [int(x) - 1 for x in active_2rdms['act_idx']]
            n_act = len(aidx)
            ga2 = g_rdm.create_group('active_2rdm')
            ga2.create_dataset('n_active', data=np.int32(n_act))
            if n_act > 0 and active_2rdms.get('states'):
                sts = active_2rdms['states']
                ga2.create_dataset('active_mo_indices', data=np.asarray(aidx, dtype=np.int32))
                ga2.create_dataset('block_count', data=np.int32(len(sts)))
                ga2.create_dataset('state_index', data=np.asarray([int(b['state_idx']) - 1 for b in sts], dtype=np.int32))
                ga2.create_dataset('tensors', data=np.stack([np.asarray(b['rdm2'], dtype=np.float64).ravel() for b in sts], axis=0))

        _write_fields(groups['fields'], ext_fields=ext_fields)
        if mf_integrals is not None:
            _write_pyscf_integrals(groups['integrals'], mol, mf_opt=mf_integrals, include_2e=include_2e, tau=tau, producer=producer)

        if multicomponent is not None:
            _write_multicomponent_h5(groups['multicomponent'], multicomponent)
        _write_default_placeholders(groups, aim_results=None, wfx_source_tag=wfx_format.AIM_WFX_VERSION, producer=producer)
        if cneo_state is not None:
            _write_cneo_metadata_h5(groups['metadata'], cneo_state)
        hf.flush()
    finally:
        hf.close()
    if tmp_p is not None:
        os.replace(tmp_p, h5_p)
    return str(h5_p)


def _write_4c_object_to_aimh5(
    h5_p, mid, obj, *, state=None,
    restore_ecp_edf=True, edf_primitives=None,
    title=None, ext_fields=None, project_title=None,
):
    from pyscf.mcscf.krgasscf import KRGASSCF

    mol = obj.mol
    atomic_Z, edf = _resolve_nuclear_and_edf(mol, restore_ecp_edf, edf_primitives)

    if isinstance(obj, KRGASSCF):
        mf = obj._scf
        c_light = float(obj.c_light)
        spinor_coeff = np.asarray(obj.mo_coeff, dtype=np.complex128)
        n_sp = int(spinor_coeff.shape[1])
        sp_ene = np.asarray(obj.mo_energy, dtype=np.float64)
        ham_label = obj.hamiltonian_label
        kmode = obj.kramers_mode
        model_str = f'{ham_label}-{obj.__class__.__name__}'
        if state is None and obj.nroots == 1:
            state_indices = [0]
        elif state is not None:
            state_indices = [int(state)]
        else:
            state_indices = list(range(obj.nroots))
        e_tot = float(obj.e_states[state_indices[0]]) if len(state_indices) == 1 else float(obj.e_tot)

        k1_blocks = []
        k2_blocks = []
        act_start = 2 * int(obj.ncore_pairs)
        act_end = act_start + 2 * int(obj.nact_pairs)
        act_map_0 = list(range(act_start, act_end))
        for out_idx, r_idx in enumerate(state_indices):
            g1, g2 = obj.fcisolver.make_rdm12(obj.ci[r_idx])
            D_full = np.zeros((n_sp, n_sp), dtype=np.complex128)
            if act_start > 0:
                D_full[:act_start, :act_start] = np.eye(act_start, dtype=np.complex128)
            if obj.nact_pairs > 0:
                D_full[act_start:act_end, act_start:act_end] = g1
            D_full = 0.5 * (D_full + D_full.conj().T)
            k1_blocks.append({'state_idx_0': out_idx, 'kind': 'CI_UNRELAXED', 'rdm': D_full})
            if obj.nact_pairs > 0 and obj.nelecas >= 2:
                k2_blocks.append({'state_idx_0': out_idx, 'kind': 'CI_UNRELAXED', 'rdm2': g2})
        sp_occ = np.real(np.diag(k1_blocks[0]['rdm'])).copy()
        title_str = title or f'PySCF {model_str}'
    else:
        mf = obj
        c_light = float(getattr(mf, '_pga_c_light', lib.param.LIGHT_SPEED))
        n2c = mol.nao_2c()
        spinor_coeff = np.asarray(mf.mo_coeff[:, n2c:], dtype=np.complex128)
        n_sp = int(spinor_coeff.shape[1])
        sp_ene = np.asarray(mf.mo_energy[n2c:], dtype=np.float64)
        sp_occ = np.asarray(mf.mo_occ[n2c:], dtype=np.float64)
        if getattr(mf, 'with_breit', False):
            ham_label = '4C-DCB'
        elif getattr(mf, 'with_gaunt', False):
            ham_label = '4C-DCG'
        else:
            ham_label = '4C-DC'
        kmode = 'KR'
        model_str = f'{ham_label}-DHF'
        e_tot = float(getattr(mf, 'e_tot', 0.0))
        D_dhf = np.diag(sp_occ.astype(np.complex128))
        k1_blocks = [{'state_idx_0': 0, 'kind': 'DHF', 'rdm': D_dhf}]
        k2_blocks = []
        act_map_0 = []
        title_str = title or f'PySCF {model_str}'

    unf = wfx_format.unfold_spinors_to_quaternion_primitives(mol, mf, spinor_coeff, c_light=c_light)
    qL = np.asarray(unf['quat_L'], dtype=np.float64)  # (n_prim_l, n_sp, 4)
    qS = unf['quat_S']
    n_prim_l = int(qL.shape[0])
    n_prim_s = int(qS.shape[0]) if qS is not None else 0
    lxyz_l = np.asarray([wfx_format.keith_type_to_lxyz(int(t)) for t in unf['prim_types_L']], dtype=np.int32).reshape(n_prim_l, 3)

    hf, mol_root, tmp_p = _open_write_target(
        h5_p, mid, project_title=project_title, source_format=wfx_format.PGA_WFX_VERSION, title_str=title_str
    )
    try:
        groups = _create_canonical_groups(mol_root)
        _write_mol_geometry(groups['geometry'], mol, atomic_charges_override=atomic_Z)

        g_sys = groups['system']
        neleca, nelecb = mol.nelec
        _put_str_scalar(g_sys, 'title', title_str)
        _put_str_scalar(g_sys, 'keywords', 'GTO')
        _put_str_scalar(g_sys, 'model', model_str)
        g_sys.create_dataset('net_charge', data=np.float64(mol.charge))
        g_sys.create_dataset('n_electrons', data=np.float64(neleca + nelecb))
        g_sys.create_dataset('n_alpha_electrons', data=np.int32(neleca))
        g_sys.create_dataset('n_beta_electrons', data=np.int32(nelecb))
        g_sys.create_dataset('multiplicity', data=np.int32(abs(neleca - nelecb) + 1))
        g_sys.create_dataset('n_perturbations', data=np.int32(0))
        g_sys.create_dataset('energy_hartree', data=np.float64(e_tot))
        g_sys.create_dataset('virial_ratio', data=np.float64(2.0))
        g_sys.create_dataset('is_four_component', data=np.int32(1))
        g_sys.create_dataset('is_spinor', data=np.int32(1))
        g_sys.create_dataset('is_spin_free', data=np.int32(0))
        g_sys.create_dataset('c_au', data=np.float64(c_light))
        _put_str_scalar(g_sys, 'relativistic_hamiltonian', ham_label)
        _put_str_scalar(g_sys, 'kramers_symmetry_mode', kmode)
        _put_str_scalar(g_sys, 'pga_extended_wfx_version', f'{wfx_format.PGA_WFX_VERSION}  {wfx_format.PGA_WFX_GENERATOR}')
        _put_str_scalar(g_sys, 'aim_extended_wfx_version', f'{wfx_format.AIM_WFX_VERSION}  {wfx_format.PGA_WFX_GENERATOR}')

        g_bas = groups['basis']
        _write_unrolled_primitives(
            g_bas, 'electronic_large',
            np.asarray(unf['prim_centers_L'], dtype=np.int32) - 1,
            lxyz_l, unf['prim_exps_L'],
        )
        if n_prim_s > 0:
            lxyz_s = np.asarray([wfx_format.keith_type_to_lxyz(int(t)) for t in unf['prim_types_S']], dtype=np.int32).reshape(n_prim_s, 3)
            _write_unrolled_primitives(
                g_bas, 'electronic_small',
                np.asarray(unf['prim_centers_S'], dtype=np.int32) - 1,
                lxyz_s, unf['prim_exps_S'],
            )

        g_orb = groups['orbitals']
        g_orb.create_dataset('mo_count', data=np.int32(0))
        g_orb.create_dataset('n_spinors', data=np.int32(n_sp))
        g_orb.create_dataset('n_kramers_pairs', data=np.int32(n_sp // 2))
        gsp = g_orb.create_group('spinor_basis')
        gsp.create_dataset('pair_index', data=(np.arange(n_sp, dtype=np.int32) // 2))
        gsp.create_dataset('kramers_partner', data=np.array([1 if (s % 2 == 0) else -1 for s in range(n_sp)], dtype=np.int32))
        gsp.create_dataset('energies_hartree', data=sp_ene)
        gsp.create_dataset('occupations', data=sp_occ)
        gsp.create_dataset('shell_class', data=np.zeros(n_sp, dtype=np.int32))
        gsp.create_dataset('large_alpha_beta_re_im', data=np.ascontiguousarray(np.transpose(qL, (1, 0, 2)), dtype=np.float64))
        if n_prim_s > 0 and qS is not None:
            gsp.create_dataset('small_alpha_beta_re_im', data=np.ascontiguousarray(np.transpose(qS, (1, 0, 2)), dtype=np.float64))

        g_rdm = groups['rdm']
        gk1 = g_rdm.create_group('kramers_1rdm')
        gk1.create_dataset('block_count', data=np.int32(len(k1_blocks)))
        gk1.create_dataset('state_index', data=np.asarray([b['state_idx_0'] for b in k1_blocks], dtype=np.int32))
        _put_str_array(gk1, 'kind', [b['kind'] for b in k1_blocks], min_len=64)
        gk1.create_dataset('dimension', data=np.asarray([n_sp] * len(k1_blocks), dtype=np.int32))
        gk1.create_dataset('re', data=np.stack([np.real(b['rdm']) for b in k1_blocks], axis=0))
        gk1.create_dataset('im', data=np.stack([np.imag(b['rdm']) for b in k1_blocks], axis=0))

        if k2_blocks and act_map_0:
            n_act = len(act_map_0)
            gk2 = g_rdm.create_group('kramers_active_2rdm')
            gk2.create_dataset('n_roots', data=np.int32(len(k2_blocks)))
            gk2.create_dataset('n_active', data=np.int32(n_act))
            gk2.create_dataset('n_spinors', data=np.int32(n_sp))
            gk2.create_dataset('active_spinor_map', data=np.asarray(act_map_0, dtype=np.int32))
            gk2.create_dataset('block_count', data=np.int32(len(k2_blocks)))
            gk2.create_dataset('state_index', data=np.asarray([b['state_idx_0'] for b in k2_blocks], dtype=np.int32))
            _put_str_array(gk2, 'kind', [b['kind'] for b in k2_blocks], min_len=64)
            gk2.create_dataset('re', data=np.stack([np.real(b['rdm2']).ravel() for b in k2_blocks], axis=0))
            gk2.create_dataset('im', data=np.stack([np.imag(b['rdm2']).ravel() for b in k2_blocks], axis=0))

        _write_fields(groups['fields'], ext_fields=ext_fields)
        _write_default_placeholders(groups, aim_results=None, wfx_source_tag=wfx_format.PGA_WFX_VERSION)
        hf.flush()
    finally:
        hf.close()
    if tmp_p is not None:
        os.replace(tmp_p, h5_p)
    return str(h5_p)


# ---------------------------------------------------------------------------
# Pure-Python AIM HDF5 Results Reader
# ---------------------------------------------------------------------------

def read_aimh5_results(h5_path, mol_id=None):
    '''Read ``/aim/{topology,basins,iqa,debug/traced_paths}`` and
    ``/approx_density`` (plus ``/system``, ``/geometry``, ``/integrals`` summary)
    from an ``AIM HDF5`` (``aimh5`` v1.0) container in pure Python ``h5py``.
    '''
    h5_p, mid = _split_h5_spec(h5_path, mol_id=mol_id)
    out = {}
    with h5py.File(h5_p, 'r') as hf:
        root = _open_mol_root_ro(hf, mid)
        out['format'] = _decode_str(root.attrs.get('format', hf.attrs.get('format', '')))
        out['format_version'] = _decode_str(root.attrs.get('format_version', hf.attrs.get('format_version', '')))
        out['producer'] = _decode_str(root.attrs.get('producer', hf.attrs.get('producer', '')))
        out['index_base'] = int(root.attrs.get('index_base', hf.attrs.get('index_base', 0)))

        g_aim = root['aim']
        out['status'] = _decode_str(g_aim['status'][()]) if 'status' in g_aim else 'unknown'
        out['engine_version'] = _decode_str(g_aim['engine_version'][()]) if 'engine_version' in g_aim else None
        out['wall_time_sec'] = float(g_aim['wall_time_sec'][()]) if 'wall_time_sec' in g_aim else None
        out['has_topology'] = bool(int(g_aim['has_topology'][()])) if 'has_topology' in g_aim else ('topology' in g_aim)
        out['has_basins'] = bool(int(g_aim['has_basins'][()])) if 'has_basins' in g_aim else ('basins' in g_aim)
        out['has_iqa'] = bool(int(g_aim['has_iqa'][()])) if 'has_iqa' in g_aim else ('iqa' in g_aim)

        if 'topology' in g_aim:
            gtop = g_aim['topology']
            ncps = int(gtop['n_cps'][()])
            nbrc = tuple(int(x) for x in gtop['counts_nbrc'][:]) if 'counts_nbrc' in gtop else (0, 0, 0, 0)
            euler = int(gtop['poincare_hopf_euler'][()]) if 'poincare_hopf_euler' in gtop else (nbrc[0] - nbrc[1] + nbrc[2] - nbrc[3])
            cps = []
            type_names = {-3: 'nuclear', -1: 'bond', 1: 'ring', 3: 'cage'}
            if ncps > 0 and 'xyz' in gtop:
                xyz = np.asarray(gtop['xyz'][:], dtype=np.float64)
                rho = np.asarray(gtop['rho'][:], dtype=np.float64)
                gn = np.asarray(gtop['grad_norm'][:], dtype=np.float64)
                he = np.asarray(gtop['hess_eig'][:], dtype=np.float64)
                lap = np.asarray(gtop['laplacian'][:], dtype=np.float64)
                kr = np.asarray(gtop['krawczyk_radius'][:], dtype=np.float64)
                rk = np.asarray(gtop['rank'][:], dtype=np.int32)
                sig = np.asarray(gtop['signature'][:], dtype=np.int32)
                tp = np.asarray(gtop['type'][:], dtype=np.int32)
                lt = np.asarray(gtop['local_test_passed'][:], dtype=np.int32)
                for i in range(ncps):
                    s_val = int(sig[i])
                    cps.append({
                        'cp_index': i,
                        'rank': int(rk[i]),
                        'signature': s_val,
                        'type': int(tp[i]),
                        'type_name': type_names.get(s_val, 'unknown'),
                        'local_test_passed': bool(int(lt[i])),
                        'xyz': xyz[i],
                        'rho': float(rho[i]),
                        'grad_norm': float(gn[i]),
                        'hess_eig': he[i],
                        'laplacian': float(lap[i]),
                        'krawczyk_radius': float(kr[i]),
                    })
            out['topology'] = {
                'n_cps': ncps,
                'counts_nbrc': nbrc,
                'euler': euler,
                'cps': cps,
            }
        else:
            out['topology'] = None

        if 'basins' in g_aim:
            gbas = g_aim['basins']
            nat = int(gbas['n_atoms'][()])
            hiqa = bool(int(gbas['has_iqa'][()])) if 'has_iqa' in gbas else False
            epres = bool(int(gbas['errors_present'][()])) if 'errors_present' in gbas else False
            atoms = []
            if nat > 0 and 'N' in gbas:
                aidx = np.asarray(gbas['atom_index'][:], dtype=np.int32)
                nz = np.asarray(gbas['nuclear_charge'][:], dtype=np.float64)
                ctr = np.asarray(gbas['center'][:], dtype=np.float64)
                N_v = np.asarray(gbas['N'][:], dtype=np.float64)
                q_v = np.asarray(gbas['q'][:], dtype=np.float64)
                dip = np.asarray(gbas['dipole'][:], dtype=np.float64)
                vol = np.asarray(gbas['volume'][:], dtype=np.float64)
                G_v = np.asarray(gbas['G'][:], dtype=np.float64)
                K_v = np.asarray(gbas['K'][:], dtype=np.float64)
                L_v = np.asarray(gbas['L'][:], dtype=np.float64)
                Ev = np.asarray(gbas['E_virial'][:], dtype=np.float64)
                Vi = np.asarray(gbas['V_IQA'][:], dtype=np.float64)
                Ei = np.asarray(gbas['E_IQA'][:], dtype=np.float64)
                dV = np.asarray(gbas['dV_surf'][:], dtype=np.float64)
                lam = np.asarray(gbas['lambda_loc'][:], dtype=np.float64)
                eN = np.asarray(gbas['radial_error_N'][:], dtype=np.float64) if epres and 'radial_error_N' in gbas else np.zeros(nat)
                eL = np.asarray(gbas['radial_error_L'][:], dtype=np.float64) if epres and 'radial_error_L' in gbas else np.zeros(nat)
                npt = np.asarray(gbas['n_points'][:], dtype=np.int64) if epres and 'n_points' in gbas else np.zeros(nat, dtype=np.int64)
                nun = np.asarray(gbas['n_unconverged_panels'][:], dtype=np.int32) if epres and 'n_unconverged_panels' in gbas else np.zeros(nat, dtype=np.int32)
                for i in range(nat):
                    atoms.append({
                        'atom_index': int(aidx[i]),
                        'nuclear_charge': float(nz[i]),
                        'center': ctr[i],
                        'N': float(N_v[i]),
                        'q': float(q_v[i]),
                        'dipole': dip[i],
                        'volume': float(vol[i]),
                        'G': float(G_v[i]),
                        'K': float(K_v[i]),
                        'L': float(L_v[i]),
                        'E_virial': float(Ev[i]),
                        'V_IQA': float(Vi[i]),
                        'E_IQA': float(Ei[i]),
                        'dV_surf': float(dV[i]),
                        'lambda_loc': float(lam[i]),
                        'radial_error_N': float(eN[i]),
                        'radial_error_L': float(eL[i]),
                        'n_points': int(npt[i]),
                        'n_unconverged_panels': int(nun[i]),
                    })
            out['basins'] = {
                'n_atoms': nat,
                'has_iqa': hiqa,
                'errors_present': epres,
                'atoms': atoms,
                'sum_N': float(sum(a['N'] for a in atoms if math.isfinite(a['N']))),
                'sum_q': float(sum(a['q'] for a in atoms if math.isfinite(a['q']))),
                'sum_L': float(sum(a['L'] for a in atoms if math.isfinite(a['L']))),
            }
        else:
            out['basins'] = None

        if 'iqa' in g_aim:
            giqa = g_aim['iqa']
            iqa_d = {
                'n_atoms': int(giqa['n_atoms'][()]),
                'is_four_component': bool(int(giqa['is_four_component'][()])) if 'is_four_component' in giqa else False,
            }
            for k in ('e_intra', 'e_inter_matrix', 'v_coul_matrix', 'v_xc_matrix',
                      'v_gaunt_matrix', 'v_breit_retard_matrix', 'v_nuc_rep_matrix', '4c_delta_ab'):
                if k in giqa:
                    iqa_d[k] = np.asarray(giqa[k][:], dtype=np.float64)
            out['iqa'] = iqa_d
        else:
            out['iqa'] = None

        if 'debug/traced_paths' in g_aim:
            gtp = g_aim['debug/traced_paths']
            np_tp = int(gtp['n_paths'][()])
            npts_tp = int(gtp['total_points'][()])
            tp_d = {'n_paths': np_tp, 'total_points': npts_tp}
            if np_tp > 0 and 'path_kind' in gtp:
                tp_d['path_kind'] = np.asarray(gtp['path_kind'][:], dtype=np.int32)
                tp_d['source_cp_index'] = np.asarray(gtp['source_cp_index'][:], dtype=np.int32)
                tp_d['branch_sign'] = np.asarray(gtp['branch_sign'][:], dtype=np.int32)
                tp_d['terminus_atom_index'] = np.asarray(gtp['terminus_atom_index'][:], dtype=np.int32)
                tp_d['terminus_cp_index'] = np.asarray(gtp['terminus_cp_index'][:], dtype=np.int32)
                tp_d['n_points'] = np.asarray(gtp['n_points'][:], dtype=np.int32)
                tp_d['point_offset'] = np.asarray(gtp['point_offset'][:], dtype=np.int32)
                tp_d['converged'] = np.asarray(gtp['converged'][:], dtype=np.int32)
                tp_d['arc_length_bohr'] = np.asarray(gtp['arc_length_bohr'][:], dtype=np.float64)
                tp_d['min_rho'] = np.asarray(gtp['min_rho'][:], dtype=np.float64)
                tp_d['max_rho'] = np.asarray(gtp['max_rho'][:], dtype=np.float64)
            if npts_tp > 0 and 'points_xyz' in gtp:
                tp_d['points_xyz'] = np.asarray(gtp['points_xyz'][:], dtype=np.float64)
                if 'points_rho' in gtp:
                    tp_d['points_rho'] = np.asarray(gtp['points_rho'][:], dtype=np.float64)
                if 'points_grad_norm' in gtp:
                    tp_d['points_grad_norm'] = np.asarray(gtp['points_grad_norm'][:], dtype=np.float64)
            out['traced_paths'] = tp_d
        else:
            out['traced_paths'] = None

        g_ap = root['approx_density']
        pres_ap = bool(int(g_ap.attrs.get('present', 0)))
        ap_d = {'present': pres_ap}
        if pres_ap:
            for k in ('n_centers', 'lmax', 'nlm', 'n_angular', 'n_total_nodes'):
                if k in g_ap.attrs:
                    ap_d[k] = int(g_ap.attrs[k])
            for k in ('centers_bohr', 'n_nodes', 't_offsets', 't_nodes', 'spline_coeffs', 'tail_kappa'):
                if k in g_ap:
                    ap_d[k] = np.asarray(g_ap[k][:])
        if 'persistence' in g_ap:
            gp = g_ap['persistence']
            ap_d['persistence'] = {
                'n_peaks': int(gp.attrs.get('n_peaks', 0)),
                'graph_consistent': bool(int(gp.attrs.get('graph_consistent', 0))),
            }
        out['approx_density'] = ap_d

        g_int = root['integrals']
        out['has_integrals'] = bool(int(g_int['has_integrals'][()])) if 'has_integrals' in g_int else False

        if 'multicomponent' in root and 'n_species' in root['multicomponent'] and int(root['multicomponent']['n_species'][()]) > 0:
            g_mc = root['multicomponent']
            n_sp = int(g_mc['n_species'][()])
            sp_list = []
            for s in range(n_sp):
                gs = g_mc[f'species_{s}']
                sp_list.append({
                    'symbol': _decode_str(gs['symbol'][()]),
                    'mass_me': float(gs['mass_me'][()]),
                    'charge': float(gs['charge'][()]),
                    'spin': float(gs['spin'][()]),
                    'statistics': _decode_str(gs['statistics'][()]),
                    'n_particles': float(gs['n_particles'][()]),
                    'n_prims': int(gs['n_prims'][()]),
                    'n_orb': int(gs['n_orb'][()]) if 'n_orb' in gs else 0,
                    'has_ea_2rdm': bool(int(gs['has_ea_2rdm'][()])) if 'has_ea_2rdm' in gs else False,
                })
            out['multicomponent'] = {
                'n_species': n_sp,
                'coordinate_frame': _decode_str(g_mc['coordinate_frame'][()]) if 'coordinate_frame' in g_mc else 'body_frame',
                'rdm_norm': int(g_mc['rdm_norm'][()]) if 'rdm_norm' in g_mc else 1,
                'species': sp_list,
            }
        else:
            out['multicomponent'] = None

    return out
