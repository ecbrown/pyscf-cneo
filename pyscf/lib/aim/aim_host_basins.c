/* Copyright (C) 2026 Eric Brown */
/*
 * aim_host_basins.c -- host adapter over the public libaim 0.0.1 API.
 *
 * Integrates every atom by itself with aim_integrate_atom_adaptive_flat and
 * returns each atom's report. Unlike legacy whole-frame calls it converges
 * atomic energies to tol_E = 3e-4 hartree per atom, returns each basin's
 * achieved error estimates and converged flag, and integrates a wavefunction
 * whose data do not determine the pair density without IQA.
 *
 * sym_mode and unfold_full_orbit are accepted for caller compatibility and
 * ignored: every atom is integrated independently without assuming symmetry.
 *
 * Returns AIM_OK with every output written, also when basins are not converged
 * (*n_unconverged_atoms_out counts them). When compute_iqa is asked of a
 * wavefunction whose data do not determine the pair density
 * (AIM_XC_UNAVAILABLE), the basins are integrated without IQA, V_IQA, E_IQA,
 * their sum and their error estimates are NaN, and AIM_ERR_UNSUPPORTED is
 * returned with every output written. On any other non-zero status the outputs
 * are not results.
 *
 * SPDX-License-Identifier: MIT
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "aim.h"

#define HOST_TOL_N    5e-5 /* electrons per atom */
#define HOST_TOL_E    3e-4 /* hartree per atom */
#define HOST_MAX_RAYS 400000

AIM_API int32_t aim_host_integrate_basins(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    const double *atomic_Z,         /* [natom], or NULL: nuclear_charge is N + q */
    const double *atom_xyz,         /* [3 * natom], or NULL: center is left zero */
    int32_t n_theta,
    int32_t n_phi,
    int32_t n_rad,
    int32_t compute_iqa,
    int32_t sym_mode,               /* ignored */
    int32_t unfold_full_orbit,      /* ignored: every atom is integrated */
    aim_atom_result *atoms_out,
    int32_t *n_unique_computed_out, /* may be NULL; the number of atoms */
    double *delta_pair_out,         /* may be NULL */
    double *summary_out4,           /* may be NULL */
    double *report_out9,            /* [9 * natom], rows as aim_integrate_atom_adaptive_flat */
    int32_t *n_unconverged_atoms_out);

int32_t aim_host_integrate_basins(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    const double *atomic_Z,
    const double *atom_xyz,
    int32_t n_theta,
    int32_t n_phi,
    int32_t n_rad,
    int32_t compute_iqa,
    int32_t sym_mode,
    int32_t unfold_full_orbit,
    aim_atom_result *atoms_out,
    int32_t *n_unique_computed_out,
    double *delta_pair_out,
    double *summary_out4,
    double *report_out9,
    int32_t *n_unconverged_atoms_out)
{
    (void)sym_mode;
    (void)unfold_full_orbit;
    if (!wfn || !atoms_out || !report_out9 || !n_unconverged_atoms_out || n_theta < 2 || n_phi < 4 || n_rad < 4) {
        return AIM_ERR_ARG;
    }
    *n_unconverged_atoms_out = 0;
    int32_t no_pair_density = 0;
    if (compute_iqa) {
        int32_t tier = 0;
        int32_t rc_xc = aim_wfn_xc_info(wfn, &tier, NULL, NULL);
        if (rc_xc != AIM_OK) return rc_xc;
        if (tier == AIM_XC_UNAVAILABLE) {
            no_pair_density = 1;
            compute_iqa = 0;
        }
    }
    int32_t nat = aim_wfn_natoms(wfn);
    if (nat <= 0) return AIM_ERR_ARG;
    memset(atoms_out, 0, (size_t)nat * sizeof(aim_atom_result));
    memset(report_out9, 0, 9u * (size_t)nat * sizeof(double));

    double sum_N = 0.0, sum_L = 0.0, sum_E = 0.0, max_L = 0.0;
    for (int32_t a = 0; a < nat; ++a) {
        double row[14];
        int32_t rc = aim_integrate_atom_adaptive_flat(ctx, wfn, a, n_theta, n_phi, HOST_TOL_N, HOST_TOL_E,
                                                      HOST_MAX_RAYS, compute_iqa, row, &report_out9[9 * a]);
        if (rc != AIM_OK) return rc;
        aim_atom_result *r = &atoms_out[a];
        r->atom_index = a;
        r->N = row[0]; r->q = row[1];
        r->dipole[0] = row[2]; r->dipole[1] = row[3]; r->dipole[2] = row[4];
        r->volume = row[5]; r->G = row[6]; r->K = row[7]; r->L = row[8];
        r->E_virial = row[9]; r->V_IQA = row[10]; r->E_IQA = row[11];
        r->dV_surf = row[12]; r->lambda_loc = row[13];
        r->nuclear_charge = atomic_Z ? atomic_Z[a] : row[0] + row[1];
        if (atom_xyz) memcpy(r->center, &atom_xyz[3 * a], 3u * sizeof(double));
        if (no_pair_density) { /* not computed: never E_IQA = G */
            r->V_IQA = r->E_IQA = NAN;
            report_out9[9 * a + 2] = report_out9[9 * a + 4] = NAN;
        }
        sum_N += r->N;
        sum_L += r->L;
        sum_E += r->E_IQA;
        if (fabs(r->L) > max_L) max_L = fabs(r->L);
        if (report_out9[9 * a + 8] == 0.0) ++*n_unconverged_atoms_out;
    }
    if (n_unique_computed_out) *n_unique_computed_out = nat;
    if (delta_pair_out) memset(delta_pair_out, 0, (size_t)nat * (size_t)nat * sizeof(double));
    if (summary_out4) {
        summary_out4[0] = sum_N - aim_wfn_nelec(wfn);
        summary_out4[1] = sum_L;
        summary_out4[2] = no_pair_density ? NAN : sum_E;
        summary_out4[3] = max_L;
    }
    return no_pair_density ? AIM_ERR_UNSUPPORTED : AIM_OK;
}
