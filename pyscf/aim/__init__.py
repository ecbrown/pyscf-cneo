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
PySCF Atoms in Molecules (`AIM`) and 3D Punctured-Maxwell Interacting Quantum
Atoms (`IQA`) Module (optional ``libaim`` ISO C17 Amalgamation).
'''

from pyscf.aim.bridge import (
    AIM,
    AIMContext,
    AIMCrystal,
    AIMCP,
    AIMAtomResult,
    AIMMCStateInfo,
    AIMMCSpeciesInfo,
    AIMMCSpeciesBasin,
    AIMMCBasinResult,
    AIMMCReport,
    AIM_KGRID_AUTO,
    AIM_MC_MAX_SPECIES,
    AIM_MC_FERMION,
    AIM_MC_BOSON,
    AIM_MC_DISTINGUISHABLE,
    AIM_MC_NORM_PARTICLE_COUNTING,
    AIM_MC_NORM_UNIT,
    AIM_EXEC_SERIAL,
    AIM_EXEC_OPENMP,
    AIM_EXEC_OSTHREAD,
    AIM_EXEC_CUSTOM,
    AIM_SYM_C1,
    AIM_SYM_MAXIMAL,
    AIM_LINALG_INTERNAL,
    AIM_LINALG_FETCH,
    AIM_LINALG_SYSTEM,
    AIM_FMT_UNKNOWN,
    AIM_FMT_WFN_CLASSIC,
    AIM_FMT_WIDE_WFN,
    AIM_FMT_WFX_1_0,
    AIM_FMT_PGA_WFX_2_0,
    AIM_FMT_WFX_3_0,
    AIM_FMT_H5,
    AIM_CP_DEGENERATE,
    AIM_CP_ATTRACTOR,
    AIM_CP_BOND,
    AIM_CP_RING,
    AIM_CP_CAGE,
    has_direct_libaim,
    get_version,
    has_openmp,
    has_hdf5,
    linalg_tier,
    keith_type_to_lxyz_c,
    lxyz_to_keith_type_c,
    select_kgrid_auto,
)
from pyscf.aim.geometry import (
    GeometryPeriodicResult,
    geometry_aim,
)

__all__ = [
    'AIM',
    'AIMContext',
    'AIMCrystal',
    'AIMCP',
    'AIMAtomResult',
    'AIMMCStateInfo',
    'AIMMCSpeciesInfo',
    'AIMMCSpeciesBasin',
    'AIMMCBasinResult',
    'AIMMCReport',
    'GeometryPeriodicResult',
    'geometry_aim',
    'has_direct_libaim',
    'select_kgrid_auto',
    'get_version',
    'has_openmp',
    'has_hdf5',
    'linalg_tier',
    'keith_type_to_lxyz_c',
    'lxyz_to_keith_type_c',
    'AIM_KGRID_AUTO',
    'AIM_MC_MAX_SPECIES',
    'AIM_MC_FERMION',
    'AIM_MC_BOSON',
    'AIM_MC_DISTINGUISHABLE',
    'AIM_MC_NORM_PARTICLE_COUNTING',
    'AIM_MC_NORM_UNIT',
    'AIM_EXEC_SERIAL',
    'AIM_EXEC_OPENMP',
    'AIM_EXEC_OSTHREAD',
    'AIM_EXEC_CUSTOM',
    'AIM_SYM_C1',
    'AIM_SYM_MAXIMAL',
    'AIM_LINALG_INTERNAL',
    'AIM_LINALG_FETCH',
    'AIM_LINALG_SYSTEM',
    'AIM_FMT_UNKNOWN',
    'AIM_FMT_WFN_CLASSIC',
    'AIM_FMT_WIDE_WFN',
    'AIM_FMT_WFX_1_0',
    'AIM_FMT_PGA_WFX_2_0',
    'AIM_FMT_WFX_3_0',
    'AIM_FMT_H5',
    'AIM_CP_DEGENERATE',
    'AIM_CP_ATTRACTOR',
    'AIM_CP_BOND',
    'AIM_CP_RING',
    'AIM_CP_CAGE',
]
