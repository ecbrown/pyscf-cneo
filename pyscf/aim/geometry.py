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
Geometry-only AIM helper:
Given ONLY nuclear symbols/charges, coordinates, and optional lattice vectors
(or a ``pyscf.gto.Mole`` / ``pyscf.pbc.gto.Cell``), automatically detects periodicity
:math:`d \in \{0, 1, 2, 3\}`, selects symmetry-preserving :math:`\Gamma`-centered
odd :math:`k`-meshes (`AIM_KGRID_AUTO`), upgrades :math:`R_k = 30 \to 50` bohr
for gapless/metallic crystals, and builds tight-nucleus spherical-GTO (`cart=False`)
molecular wavefunctions for :math:`d = 0`.
'''

import ctypes
from ctypes import c_double
import numpy as np

from pyscf import gto
from pyscf import scf
from pyscf.lib import param
from pyscf.aim.bridge import (
    AIM,
    AIMContext,
    AIMCrystal,
    AIM_EXEC_OPENMP,
    AIM_KGRID_AUTO,
    AIM_SYM_MAXIMAL,
    _as_f64_ptr,
    _require_libaim,
    select_kgrid_auto,
)


def _is_pbc_cell(obj):
    return hasattr(obj, 'lattice_vectors') and hasattr(obj, 'atom_coords')


def _parse_geometry_input(atoms_or_coords, lattice=None, charge=0, spin=None, unit='Bohr'):
    '''Normalize flexible geometry inputs (``Cell``, ``Mole``, PySCF atom spec, or
    ``(atomic_Z, coords)`` tuple) into ``(atomic_Z, coords_bohr, lat_bohr, charge, spin)``.
    '''
    if _is_pbc_cell(atoms_or_coords):
        cell = atoms_or_coords
        atomic_Z = np.asarray(cell.atom_charges(), dtype=np.float64)
        for ia in range(cell.natm):
            if hasattr(cell, 'atom_nelec_core') and int(cell.atom_nelec_core(ia)) > 0:
                atomic_Z[ia] = float(cell.atom_charge(ia) + cell.atom_nelec_core(ia))
        coords_bohr = np.asarray(cell.atom_coords(), dtype=np.float64).reshape(-1, 3)
        lat_bohr = np.asarray(cell.lattice_vectors(), dtype=np.float64).reshape(3, 3).copy()
        dim_cell = int(getattr(cell, 'dimension', 3))
        if dim_cell < 3:
            for ax in range(dim_cell, 3):
                lat_bohr[ax, :] = 0.0
        chg = int(getattr(cell, 'charge', charge))
        sp = int(cell.spin) if getattr(cell, 'spin', None) is not None else spin
        return atomic_Z, coords_bohr, lat_bohr, chg, sp

    if isinstance(atoms_or_coords, gto.Mole):
        mol = atoms_or_coords
        atomic_Z = np.array([
            float(mol.atom_charge(ia) + (mol.atom_nelec_core(ia) if hasattr(mol, 'atom_nelec_core') else 0))
            for ia in range(mol.natm)
        ], dtype=np.float64)
        coords_bohr = np.asarray(mol.atom_coords(), dtype=np.float64).reshape(-1, 3)
        chg = int(mol.charge) if charge == 0 else int(charge)
        sp = int(mol.spin) if spin is None else int(spin)
    elif (
        isinstance(atoms_or_coords, tuple)
        and len(atoms_or_coords) == 2
        and np.ndim(atoms_or_coords[0]) == 1
        and np.ndim(atoms_or_coords[1]) == 2
    ):
        atomic_Z = np.asarray(atoms_or_coords[0], dtype=np.float64)
        scale = 1.0 if str(unit).lower().startswith('b') else (1.0 / param.BOHR)
        coords_bohr = np.asarray(atoms_or_coords[1], dtype=np.float64).reshape(-1, 3) * scale
        chg = int(charge)
        sp = spin
    else:
        mol_tmp = gto.Mole()
        mol_tmp.atom = atoms_or_coords
        mol_tmp.unit = unit
        mol_tmp.charge = int(charge)
        if spin is not None:
            mol_tmp.spin = int(spin)
        else:
            raw_atoms = gto.format_atom(atoms_or_coords, unit=unit)
            z_tot = sum(gto.charge(sym) for sym, _ in raw_atoms)
            mol_tmp.spin = (z_tot - int(charge)) % 2
        mol_tmp.basis = 'sto-3g'
        mol_tmp.verbose = 0
        mol_tmp.build(dump_input=False, parse_arg=False)
        atomic_Z = np.asarray(mol_tmp.atom_charges(), dtype=np.float64)
        coords_bohr = np.asarray(mol_tmp.atom_coords(), dtype=np.float64).reshape(-1, 3)
        chg = int(mol_tmp.charge)
        sp = int(mol_tmp.spin)

    lat_bohr = None
    if lattice is not None:
        scale = 1.0 if str(unit).lower().startswith('b') else (1.0 / param.BOHR)
        lat_bohr = np.asarray(lattice, dtype=np.float64).reshape(3, 3) * scale

    return atomic_Z, coords_bohr, lat_bohr, chg, sp


class GeometryPeriodicResult:
    '''Periodic solid / slab / wire result returned by :func:`geometry_aim`.'''

    def __init__(
        self,
        atomic_Z,
        coords_bohr,
        lattice_bohr,
        dim_periodic,
        nk,
        nk_insulator,
        nk_metal,
        band_gap_ha=None,
        is_metallic=False,
        crystal=None,
    ):
        self.atomic_Z = np.asarray(atomic_Z, dtype=np.float64)
        self.coords_bohr = np.asarray(coords_bohr, dtype=np.float64)
        self.lattice_bohr = np.asarray(lattice_bohr, dtype=np.float64)
        self.dim_periodic = int(dim_periodic)
        self.nk = tuple(int(x) for x in nk)
        self.n_kpts = int(self.nk[0] * self.nk[1] * self.nk[2])
        self.nk_insulator = tuple(int(x) for x in nk_insulator)
        self.nk_metal = tuple(int(x) for x in nk_metal)
        self.band_gap_ha = None if band_gap_ha is None else float(band_gap_ha)
        self.is_metallic = bool(is_metallic)
        self.crystal = crystal

    def eval_density(self, coords_bohr, deriv=2):
        if self.crystal is None:
            raise RuntimeError('No 3D crystal Bloch handle attached to this periodic geometry.')
        return self.crystal.eval_density(coords_bohr, deriv=deriv)

    def verify_ws_zero_flux(self, n_grid_per_face=9):
        if self.crystal is None:
            raise RuntimeError('No 3D crystal Bloch handle attached to this periodic geometry.')
        return self.crystal.verify_ws_zero_flux(n_grid_per_face=n_grid_per_face)

    def torus_topology(self):
        if self.crystal is None:
            raise RuntimeError('No 3D crystal Bloch handle attached to this periodic geometry.')
        return self.crystal.torus_topology()

    def integrate_cell(self, n_theta=20, n_phi=40, n_rad=32, sym_mode=AIM_SYM_MAXIMAL):
        if self.crystal is None:
            raise RuntimeError('No 3D crystal Bloch handle attached to this periodic geometry.')
        return self.crystal.integrate_cell(
            n_theta=n_theta, n_phi=n_phi, n_rad=n_rad, sym_mode=sym_mode
        )

    def close(self):
        if self.crystal is not None:
            self.crystal.close()
            self.crystal = None


def geometry_aim(
    atoms_or_coords,
    lattice=None,
    charge=0,
    spin=None,
    unit='Bohr',
    is_metallic=None,
    use_pyscf_scf=False,
    basis='pcseg-1',
    backend=AIM_EXEC_OPENMP,
    n_threads=0,
):
    r'''Geometry-only AIM constructor (using ``libaim`` auto-periodicity and auto-SCF).

    - **Periodic inputs** (``pyscf.pbc.gto.Cell`` or ``lattice != None`` with :math:`d \ge 1`):
      Uses ``aim_select_kgrid_auto`` (``AIM_KGRID_AUTO``) to infer periodicity
      :math:`d \in \{0, 1, 2, 3\}` (setting :math:`N_j = 1` along vacuum axes with gap
      :math:`> 12` bohr), constructs a point-group-preserving :math:`\Gamma`-centered
      odd :math:`k`-mesh, and automatically upgrades :math:`R_k = 30 \to 50` bohr when
      the Bloch band gap satisfies :math:`\Delta\varepsilon_{\mathrm{gap}} \le 0.02\;\mathrm{Ha}`.
      For :math:`d = 3` with one or two atoms and ``is_metallic`` unset, the crystal handle is
      one of ``libaim``'s two built-in models (BCC Li or rock-salt LiH) made from the cell
      volume only, and compressed cells are refused: see :meth:`AIMCrystal.from_geometry`.
    - **Molecular inputs** (:math:`d = 0`):
      Builds a tight-nucleus real spherical-harmonic GTO basis (``cart = False``) and solves
      analytical McMurchie-Davidson RHF/ROHF (``aim_wfn_from_geometry``, or PySCF spherical
      GTO SCF when ``use_pyscf_scf=True``), returning a ready-to-integrate :class:`AIM` handle.
    '''
    dll = _require_libaim()
    ctx = AIMContext(backend=backend, n_threads=n_threads)
    atomic_Z, coords_bohr, lat_bohr, chg, sp = _parse_geometry_input(
        atoms_or_coords, lattice=lattice, charge=charge, spin=spin, unit=unit
    )

    if lat_bohr is not None:
        auto_ins = select_kgrid_auto(coords_bohr, lat_bohr, is_metallic=False)
        auto_met = select_kgrid_auto(coords_bohr, lat_bohr, is_metallic=True)
        dim_p = int(auto_ins['dim_periodic'])

        if dim_p == 3 and atomic_Z.size in (1, 2) and is_metallic is None:
            cr = AIMCrystal.from_geometry(atomic_Z, coords_bohr, lat_bohr, ctx=ctx)
            info = cr.kgrid_info()
            return GeometryPeriodicResult(
                atomic_Z=atomic_Z,
                coords_bohr=coords_bohr,
                lattice_bohr=lat_bohr,
                dim_periodic=info['dim_periodic'],
                nk=info['nk'],
                nk_insulator=auto_ins['nk'],
                nk_metal=auto_met['nk'],
                band_gap_ha=info['band_gap_ha'],
                is_metallic=info['is_metallic'],
                crystal=cr,
            )

        if dim_p >= 1:
            met_flag = bool(is_metallic) if is_metallic is not None else False
            chosen_nk = auto_met['nk'] if met_flag else auto_ins['nk']
            ctx.close()
            return GeometryPeriodicResult(
                atomic_Z=atomic_Z,
                coords_bohr=coords_bohr,
                lattice_bohr=lat_bohr,
                dim_periodic=dim_p,
                nk=chosen_nk,
                nk_insulator=auto_ins['nk'],
                nk_metal=auto_met['nk'],
                band_gap_ha=(0.0 if met_flag else None),
                is_metallic=met_flag,
                crystal=None,
            )

    z_sum = int(round(float(np.sum(atomic_Z))))
    nelec = z_sum - int(chg)
    if nelec < 1:
        ctx.close()
        raise ValueError(f'Geometry molecule has {nelec} < 1 electrons (Z_sum={z_sum}, charge={chg})')

    if sp is None:
        sp = nelec % 2
    mult = int(sp) + 1

    if use_pyscf_scf:
        ctx.close()
        atom_spec = [
            (int(round(atomic_Z[i])), tuple(float(v) for v in coords_bohr[i]))
            for i in range(atomic_Z.size)
        ]
        mol = gto.M(
            atom=atom_spec,
            unit='Bohr',
            basis=basis,
            charge=int(chg),
            spin=int(sp),
            cart=False,
            verbose=0,
        )
        mf = scf.RHF(mol) if int(sp) == 0 else scf.ROHF(mol)
        mf.conv_tol = 1e-12
        mf.kernel()
        res = AIM(mf, backend=backend, n_threads=n_threads)
        res.scf_energy = float(mf.e_tot)
        res.cart = False
        return res

    z_arr, z_p = _as_f64_ptr(atomic_Z)
    xyz_arr, xyz_p = _as_f64_ptr(coords_bohr)
    e_scf = c_double(0.0)
    ptr = dll.aim_wfn_from_geometry(
        ctx.ptr,
        int(z_arr.size),
        z_p,
        xyz_p,
        int(chg),
        int(mult),
        ctypes.byref(e_scf),
    )
    _ = (z_arr, xyz_arr)
    if not ptr:
        ctx.close()
        raise RuntimeError('aim_wfn_from_geometry returned NULL (SCF did not converge, '
                           'or the input was rejected)')

    res = AIM(None, _raw_ptr=ptr, _ctx=ctx)
    res._nuclei = (np.array(z_arr, dtype=np.float64),
                   np.array(coords_bohr, dtype=np.float64).reshape(-1, 3))
    res.scf_energy = float(e_scf.value)
    res.cart = False
    return res


__all__ = [
    'GeometryPeriodicResult',
    'geometry_aim',
    'AIM_KGRID_AUTO',
]
