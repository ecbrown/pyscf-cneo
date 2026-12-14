/*
 * aim.h — Single-File Public ISO C17 / C++17 Amalgamated Header (Generated Out-of-Source by CMake)
 * Authoritative specification: CONVENTIONS.md (aim.conventions.v1 / AIM-WFX-3.0)
 * SPDX-License-Identifier: MIT
 */

#ifndef AIM_H
#define AIM_H

#include <stddef.h>
#include <stdint.h>

/* ==================== BEGIN include/aim/export.h ==================== */
/*
 * aim/export.h — Visibility macros, versions, physical constants, enums & status codes
 *
 * Part of the libaim public API (umbrella header: aim.h).
 * SPDX-License-Identifier: MIT
 */

#ifndef AIM_EXPORT_H
#define AIM_EXPORT_H


#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(AIM_BUILD_SHARED)
#  define AIM_API __declspec(dllexport)
#elif defined(_WIN32) && defined(AIM_USE_SHARED)
#  define AIM_API __declspec(dllimport)
#elif defined(__GNUC__) || defined(__clang__)
#  define AIM_API __attribute__((visibility("default")))
#else
#  define AIM_API
#endif

/* Semantic version (mirrors CONVENTIONS.md aim.conventions.v1) */
#define AIM_VERSION_MAJOR 0
#define AIM_VERSION_MINOR 0
#define AIM_VERSION_PATCH 1

/* Automatic symmetry-preserving Gamma-centered k-point selector sentinel */
#define AIM_KGRID_AUTO 0

/* Fundamental constants in Gaussian atomic units (CONVENTIONS.md Section 3) */
#define AIM_C_AU                  137.035999084
#define AIM_LAMBDA_COMPTON_AU     (1.0 / 137.035999084)   /* alpha * a_0 = 1 / c */
#define AIM_POISSON_RHS_FACTOR    12.56637061435917295385 /* 4 * pi */
#define AIM_MAXWELL_ENERGY_DIV    25.13274122871834590770 /* 8 * pi */
#define AIM_KATO_SLOPE_PER_Z      (-2.0)
#define AIM_MAX_ANGULAR_MOMENTUM  6                       /* s, p, d, f, g, h, i */
#define AIM_KEITH_MAX_WFX_TYPE    84

/* Jets of the basis functions (aim_eval_ao_jet, Section 5): the highest derivative order, the number of components
 * of a jet to order d, and the component of d^lx/dx^lx d^ly/dy^ly d^lz/dz^lz. Arguments are evaluated more than
 * once. */
#define AIM_AO_JET_MAX_ORDER      6
#define AIM_AO_JET_NCOMP(d)       (((d) + 1) * ((d) + 2) * ((d) + 3) / 6)
#define AIM_AO_JET_INDEX(lx, ly, lz)                                                                   \
    (((lx) + (ly) + (lz)) * ((lx) + (ly) + (lz) + 1) * ((lx) + (ly) + (lz) + 2) / 6 +                   \
     ((ly) + (lz)) * ((ly) + (lz) + 1) / 2 + (lz))

/* The precision judgment of aim_eval_density_jet (CONVENTIONS.md Section 4.6): the length an order that vanishes as a
 * whole is judged over, and the bound below which no derivative is imprecise */
#define AIM_DENSITY_JET_LENGTH    1e-3                    /* bohr */
#define AIM_DENSITY_JET_FLOOR     1e-250

/* Execution backends (CONVENTIONS.md Section 1) */
enum aim_exec_backend {
    AIM_EXEC_SERIAL   = 0,
    AIM_EXEC_OPENMP   = 1,
    AIM_EXEC_OSTHREAD = 2,
    AIM_EXEC_CUSTOM   = 3
};

/* Symmetry modes (CONVENTIONS.md Principle 1: Do not compute what you can project). The legacy atom-grid
 * aim_integrate_basins_sym path remains C1. aim_integrate_density_basins_flow_sym can use only exact supported
 * signed-coordinate operations on the represented scalar field; all other molecular paths retain C1 behavior.
 * Crystals keep the octant rule only where the cubic group passes the tests of aim_crystal_integrate_cell_flat. */
enum aim_sym_mode {
    AIM_SYM_C1      = 0, /* Explicit "dumb way" C1 reference evaluation */
    AIM_SYM_MAXIMAL = 1  /* Exact supported projection for the selected calculation path */
};

/* Three-tier linear algebra active backend (CONVENTIONS.md Section 1.5) */
enum aim_linalg_backend {
    AIM_LINALG_INTERNAL = 0, /* Built-in pure-C17 mathlib */
    AIM_LINALG_FETCH    = 1, /* CMake FetchContent Reference-LAPACK */
    AIM_LINALG_SYSTEM   = 2  /* System BLAS / LAPACK */
};

/* Wavefunction file formats (CONVENTIONS.md Section 4) */
enum aim_wfn_format {
    AIM_FMT_UNKNOWN     = 0,
    AIM_FMT_WFN_CLASSIC = 1,
    AIM_FMT_WIDE_WFN    = 2,
    AIM_FMT_WFX_1_0     = 3,
    AIM_FMT_PGA_WFX_2_0 = 4,
    AIM_FMT_WFX_3_0 = 5,
    AIM_FMT_H5       = 6
};

/* Status codes */
enum aim_status {
    AIM_OK            =  0,
    AIM_ERR_ARG       = -1,
    AIM_ERR_NOMEM     = -2,
    AIM_ERR_RANGE     = -3,
    AIM_ERR_IO        = -4,
    AIM_ERR_PARSE     = -5,
    AIM_ERR_CONVERGE  = -6,
    AIM_ERR_UNSUPPORTED = -8, /* the data cannot be represented, or do not determine the requested quantity */
    AIM_ERR_PRECISION = -9    /* a derivative may have lost more than half its digits, by its rounding bound
                                   (aim_eval_density_jet); every output is written */
};

/* Critical-point signatures (3, s) */
enum aim_cp_type {
    AIM_CP_DEGENERATE = 0,
    AIM_CP_ATTRACTOR  = 1, /* (3, -3) */
    AIM_CP_BOND       = 2, /* (3, -1) */
    AIM_CP_RING       = 3, /* (3, +1) */
    AIM_CP_CAGE       = 4  /* (3, +3) */
};

#ifdef __cplusplus
}
#endif

#endif /* AIM_EXPORT_H */

/* ==================== END include/aim/export.h ==================== */

/* ==================== BEGIN include/aim/types.h ==================== */
/*
 * aim/types.h — Fundamental integer, handle, callback, CP & basin result types
 *
 * Part of the libaim public API (umbrella header: aim.h).
 * SPDX-License-Identifier: MIT
 */

#ifndef AIM_TYPES_H
#define AIM_TYPES_H


#ifdef __cplusplus
extern "C" {
#endif

typedef int64_t aim_int;

/* Optional caller-provided parallel executor hook for host QC packages. The library calls a custom executor
 * (aim_ctx_set_custom_executor) from the thread that called it, as exec_fn(n_items, n_threads, body, arg, user_pool),
 * with n_items >= 2 and 2 <= n_threads <= n_items. The executor calls body(begin, end, tid, arg) for ranges that are
 * disjoint, lie within [0, n_items) and together cover every item once, on as many threads as it likes, and returns
 * after every call of body has returned. The kernels write the result of an item only in the call whose range holds it
 * and do not use tid; the library does not check the ranges. */
typedef void (*aim_range_fn)(aim_int begin, aim_int end, int32_t tid, void *arg);
typedef void (*aim_executor_fn)(aim_int n_items, int32_t n_threads, aim_range_fn body, void *arg, void *user_pool);

/* Opaque reentrant handles */
typedef struct aim_ctx     aim_ctx;
typedef struct aim_wfn     aim_wfn;
typedef struct aim_crystal aim_crystal;
typedef struct aim_wfx_4c_density aim_wfx_4c_density;
typedef struct aim_multipole_approx_density aim_multipole_approx_density;

/* Critical-point record. local_test_passed is a contraction test sampled at 27 points of a small box: it is not an
 * interval enclosure and not a proof of existence, uniqueness or completeness. */
typedef struct aim_cp {
    double  xyz[3];
    double  rho;
    double  grad_norm;
    double  hess_eig[3];      /* ascending: eig[0] <= eig[1] <= eig[2] */
    double  laplacian;
    double  krawczyk_radius;  /* radius estimate of the sampled test when it passed, else -1 */
    int32_t rank;
    int32_t signature;        /* n_pos - n_neg in {-3, -1, +1, +3} */
    int32_t type;             /* enum aim_cp_type */
    int32_t local_test_passed; /* 1 if the iteration converged and the sampled test passed; not a proof */
} aim_cp;

/* Per-atom basin & 3D punctured-Maxwell IQA result (honest unforced values) */
typedef struct aim_atom_result {
    int32_t atom_index;
    double  nuclear_charge;
    double  center[3];
    double  N;                /* basin electron population int_{Omega_A} rho dV */
    double  q;                /* net atomic charge Z_A - N(Omega_A) */
    double  dipole[3];        /* atomic polarization moment -int_{Omega_A} (r - R_A) rho dV */
    double  volume;           /* rho >= 0.001 a.u. isodensity basin volume */
    double  G;                /* positive-definite kinetic integral >= 0 */
    double  K;                /* Schrodinger Laplacian kinetic integral */
    double  L;                /* raw unforced Bader Lagrangian K(Omega_A) - G(Omega_A) */
    double  E_virial;         /* equilibrium regional virial estimate -G(Omega_A) */
    double  V_IQA;            /* local 3D punctured-Maxwell potential energy; NaN unless IQA was requested */
    double  E_IQA;            /* G(Omega_A) + V_IQA(Omega_A); NaN unless IQA was requested */
    double  dV_surf;          /* interatomic Maxwell surface flux across partial Omega_A */
    double  lambda_loc;       /* 2-RDM localization index lambda(A); NaN: no integrator of this version computes it */
} aim_atom_result;

#ifdef __cplusplus
}
#endif

#endif /* AIM_TYPES_H */

/* ==================== END include/aim/types.h ==================== */

/* ==================== BEGIN include/aim/ctx.h ==================== */
/*
 * aim/ctx.h — Context lifecycle, Three-Tier linear algebra & Boys batch evaluator
 *
 * Part of the libaim public API (umbrella header: aim.h).
 * SPDX-License-Identifier: MIT
 */

#ifndef AIM_CTX_H
#define AIM_CTX_H


#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------
 * 1. Version, Conventions Metadata, & Reentrant Context Lifecycle
 * ------------------------------------------------------------------------- */
AIM_API int32_t aim_version_major(void);
AIM_API int32_t aim_version_minor(void);
AIM_API int32_t aim_version_patch(void);
AIM_API int32_t aim_has_openmp(void);
AIM_API int32_t aim_linalg_tier(void);
AIM_API int32_t aim_shell_ncomp(int32_t l, int32_t is_cartesian);

/* Canonical Keith 1..84 (s..i) <-> (lx, ly, lz) mapping (CONVENTIONS.md Section 4.2) */
AIM_API int32_t aim_keith_type_to_lxyz(int32_t keith_type, int32_t *lxyz_out3);
AIM_API int32_t aim_lxyz_to_keith_type(int32_t lx, int32_t ly, int32_t lz);

/* n_threads <= 0 uses every processor the system reports (4 where it reports none); n_threads == 1 runs serially. */
AIM_API aim_ctx *aim_ctx_create(int32_t backend, int32_t n_threads);
AIM_API int32_t    aim_ctx_set_custom_executor(aim_ctx *ctx, aim_executor_fn exec_fn, void *user_pool);
AIM_API int32_t    aim_ctx_backend(const aim_ctx *ctx);
AIM_API int32_t    aim_ctx_num_threads(const aim_ctx *ctx);
AIM_API void       aim_ctx_destroy(aim_ctx *ctx);

/* -------------------------------------------------------------------------
 * 2. Three-Tier Linear Algebra (System BLAS/LAPACK -> Fetch -> C17 Mathlib)
 * ------------------------------------------------------------------------- */
/* Row-major C[m x n] = alpha * op(A)[m x k] * op(B)[k x n] + beta * C[m x n] */
AIM_API int32_t aim_dgemm(
    int32_t trans_a,
    int32_t trans_b,
    int32_t m,
    int32_t n,
    int32_t k,
    double alpha,
    const double *A,
    const double *B,
    double beta,
    double *C);

/* Real symmetric eigensolver (ascending evals[n], row-major evecs[n*n] with V[:,j] = eigenvector j) */
AIM_API int32_t aim_dsyev(
    int32_t n,
    const double *A_sym,
    double *evals_out,
    double *evecs_out);

/* Zero-_Complex Hermitian eigensolver (H = A_re + i A_im, evals[n] ascending, U_re[n*n], U_im[n*n]),
 * preserving repeated and nearly degenerate eigenvalues. */
AIM_API int32_t aim_hermitian_eig(
    int32_t n,
    const double *A_re,
    const double *A_im,
    double *evals_out,
    double *U_re_out,
    double *U_im_out);

/* Zero-_Complex Quaternion Kramers Hermitian eigensolver (Q = Q0 + i Q1 + j Q2 + k Q3):
 * returns n Kramers-pair eigenvalues evals_out[n] and quaternion eigenvectors Q_vecs_out[4 * n * n]. */
AIM_API int32_t aim_quat_eig(
    int32_t n,
    const double *Q_blocks4, /* [4 * n * n]: Q0 (sym), Q1, Q2, Q3 (skew-sym) */
    double *evals_out,
    double *Q_vecs_out);

/* Cholesky SPD linear solver A * X = B (row-major A[n*n], B[n*nrhs], X_out[n*nrhs]) */
AIM_API int32_t aim_cholesky_solve(
    int32_t n,
    int32_t nrhs,
    const double *A_spd,
    const double *B_rhs,
    double *X_out);

/* -------------------------------------------------------------------------
 * 3. Boys Function, Wavefunctions, .wfn / Wide-WFN / AIM-WFX-3.0, & <EDF>
 * ------------------------------------------------------------------------- */
AIM_API int32_t aim_boys_batch(
    int32_t m_max,
    aim_int n_pts,
    const double *T_arr,
    double *F_out);

#ifdef __cplusplus
}
#endif

#endif /* AIM_CTX_H */

/* ==================== END include/aim/ctx.h ==================== */

/* ==================== BEGIN include/aim/wfn.h ==================== */
/*
 * aim/wfn.h — Wavefunctions, WFN/WFX/4C-spinor loaders, EM/freq/frames, state checks & selectors
 *
 * Part of the libaim public API (umbrella header: aim.h).
 * SPDX-License-Identifier: MIT
 */

#ifndef AIM_WFN_H
#define AIM_WFN_H


#ifdef __cplusplus
extern "C" {
#endif

AIM_API aim_wfn *aim_wfn_create_gto(
    int32_t n_atoms,
    const double *nuclear_charges,
    const double *atom_xyz,
    int32_t n_shells,
    const int32_t *shell_atom,
    const int32_t *shell_l,
    const int32_t *shell_nprim,
    const double *prim_exponents,
    const double *prim_coeffs,
    int32_t is_cartesian,
    int32_t coeffs_are_norm,
    int32_t n_orbitals,
    const double *orbital_occupations,
    const double *orbital_coeffs);

/* Direct in-memory raw-primitive constructor for host quantum-chemistry packages
 * (DIRAC, Dalton, OpenMolcas, PySCF) — produces the exact same aim_wfn handle as
 * exporting AIM-WFX-3.0 without touching disk:
 *   prim_center_0based : [n_prims] 0-based atom index (0 .. n_atoms - 1)
 *   prim_keith_type    : [n_prims] Keith primitive type 1..84 (ignored if prim_lxyz_explicit != NULL)
 *   prim_lxyz_explicit : nullable [3 * n_prims] explicit (lx, ly, lz) triples, used instead of prim_keith_type
 *   prim_exponents     : [n_prims] Gaussian exponents alpha_p
 *   mo_occ             : [n_mo] spin-summed orbital/channel occupations
 *   mo_prim_coeffs     : [n_mo * n_prims] row-major unnormalized primitive coefficients
 *   rdm1_mo_optional   : nullable [n_mo * n_mo] non-diagonal 1-RDM (e.g. ZVEC_RELAXED / CI_UNRELAXED)
 *   check_unit_mos     : 1 for scalar orthonormal MOs/NOs; 0 for split multi-channel 2c/4c spinor rows
 *                        (with more than one electron such a handle starts at AIM_XC_UNAVAILABLE)
 * Angular momentum: a primitive used by an orbital of non-zero occupation is limited to lx + ly + lz <=
 * AIM_MAX_ANGULAR_MOMENTUM (6). Primitives of total 7 or 8 are accepted only where every such orbital has a zero
 * coefficient (they serve the integral engine). A negative lx, ly or lz gives AIM_ERR_ARG; a total above 8, or
 * above 6 on an occupied orbital, AIM_ERR_UNSUPPORTED. With rdm1_mo_optional the condition applies to the natural
 * orbitals computed from it, whose zeros need not stay exact: an empty high primitive may then be refused unless it
 * belongs to the first two or the last orbital.
 * aim_wfn_set_cumulant_modes and aim_wfn_set_active_2rdm refuse with AIM_ERR_UNSUPPORTED any matrix or listed
 * orbital that touches a primitive above 6. The writers do write a
 * handle with unused primitives of total 7 or 8, and the loader refuses the file.
 * Numbers: every Gaussian exponent must be finite and within [1e-30, 1e30], and every charge, coordinate, occupation,
 * coefficient and 1-RDM element finite, and no coordinate beyond 1e6 bohr; otherwise the result is NULL with
 * AIM_ERR_ARG (a file with such a coordinate: AIM_ERR_PARSE). The Wolfram mirror and bridge do not apply the
 * 1e6 bohr bound themselves. At most 46340 primitives
 * and orbitals (AIM_ERR_RANGE). aim_wfn_create_gto applies the same rules to its numbers, takes at most 46340
 * orbitals and AO functions, and returns NULL otherwise.
 * aim_wfn_set_edf_primitives and aim_wfn_set_cumulant_modes return AIM_ERR_ARG for such values and leave the
 * handle as it was. */
AIM_API aim_wfn *aim_wfn_create_raw_prims(
    int32_t n_atoms,
    const double *nuclear_charges,
    const double *atom_xyz,
    int32_t n_prims,
    const int32_t *prim_center_0based,
    const int32_t *prim_keith_type,
    const int32_t *prim_lxyz_explicit,
    const double *prim_exponents,
    int32_t n_mo,
    const double *mo_occ,
    const double *mo_prim_coeffs,
    const double *rdm1_mo_optional,
    int32_t check_unit_mos,
    double *ortho_err_out,
    int32_t *perm_repaired_out,
    int32_t *status_out);

/* Auto mode for molecules (d = 0).
 * Given ONLY atomic charges Z[n_atoms] and Cartesian coordinates atom_xyz[3*n_atoms] in bohr
 * (with net_charge = 0 and multiplicity = 0 selecting neutral lowest spin automatically),
 * builds a tight-nucleus Spherical-Harmonic GTO basis, evaluates analytical McMurchie-Davidson
 * 1e/2e integrals, solves RHF/ROHF SCF with direct J/K (no nao^4 storage; exact 1e for N_e = 1), and returns
 * aim_wfn*, or NULL if the SCF did not converge. */
AIM_API aim_wfn *aim_wfn_from_geometry(
    aim_ctx *ctx,
    int32_t n_atoms,
    const double *nuclear_charges,
    const double *atom_xyz,
    int32_t net_charge,
    int32_t multiplicity,
    double *scf_energy_out);

/* Attach AIMAll / ECP <EDF> core electron density primitives:
 * rho_EDF(r) = sum_k edf_coeff[k] * |r - R_{edf_atom[k]}|^0 * x^lx y^ly z^lz exp(-edf_exp[k] |r - R|^2) */
AIM_API int32_t aim_wfn_set_edf_primitives(
    aim_wfn *wfn,
    int32_t n_edf,
    const int32_t *edf_atom,
    const int32_t *edf_type,
    const double *edf_exp,
    const double *edf_coeff);

AIM_API int32_t aim_wfn_set_cumulant_modes(
    aim_wfn *wfn,
    int32_t n_modes,
    const double *mode_lambdas,
    const double *mode_ao_mats);

AIM_API int32_t aim_wfn_set_1e_exact_cumulant(aim_wfn *wfn);
/* Exchange cumulant -sum_spin |gamma_spin(r1, r2)|^2 of the single determinant fixed by the occupations (and, for
 * handles from a spin-labelled .wfx or aim_wfn_from_geometry, the orbital spins): occupations 0 or 2 (within 1e-6), at most one
 * singly occupied orbital without a spin label, or spin-labelled orbitals of occupation 0 or 1. Anything else
 * (fractional occupations, several unlabelled singly occupied orbitals) returns AIM_ERR_UNSUPPORTED and leaves
 * the handle at AIM_XC_UNAVAILABLE. The orbitals must be orthonormal within each spin; this call does not test it.
 * A handle withheld for a reason the occupations do not show (spin-orbit spinors, spinor channel rows,
 * non-orthonormal orbitals, unreadable pair data in the file) refuses this call as well. A refused call leaves a
 * handle with an exact 2-RDM unchanged. aim_wfn_set_1e_exact_cumulant refuses more than one electron.
 * aim_wfn_set_cumulant_modes is taken at the caller's word; with n_modes = 0 it asks for Hartree only.
 * While a handle is unavailable, aim_wfn_xc_info reports AIM_XC_UNAVAILABLE and every IQA request returns
 * AIM_ERR_UNSUPPORTED; explicit aim_wfn_set_cumulant_modes or aim_wfn_set_active_2rdm supply a pair density.
 * A handle from aim_wfn_create_gto with more than one electron carries no cumulant (AIM_XC_NONE, Hartree only)
 * until one is set. */
AIM_API int32_t aim_wfn_set_rhf_exchange_cumulant(aim_wfn *wfn);

/* Attach correlated active-space 1-RDM & chemist 2-RDM P2[p,q,r,s] (e.g. KS-SA-GASSCF / CASSCF / FCI):
 *   n_inact       : number of doubly-occupied inactive core MOs
 *   inact_mo_idx  : nullable [n_inact] 0-based MO indices (NULL => 0 .. n_inact - 1)
 *   n_act         : number of correlated active MOs
 *   act_mo_idx    : nullable [n_act] 0-based MO indices (NULL => n_inact .. n_inact + n_act - 1)
 *   ref_mo_C      : nullable [n_ref_mo * nao] reference MO matrix if wfn->no_C was rotated to NOs
 *   rdm1_act      : [n_act * n_act] spin-summed active 1-RDM (trace = N_act)
 *   rdm2_act_chem : [n_act^4] chemist (pq|rs) spin-summed active 2-RDM (trace P2[p,p,r,r] = N_act*(N_act-1);
 *                   0.5*N_act*(N_act-1) PV-scaled tensors are auto-detected and normalized)
 * Non-finite matrices, a 2-RDM trace that is neither of the two (to 1e-6 relative), or 2 n_inact + N_act differing
 * from the electron count of the handle by more than 1e-3 are refused with AIM_ERR_UNSUPPORTED; a handle without
 * an earlier exact 2-RDM is then unavailable. */
AIM_API int32_t aim_wfn_set_active_2rdm(
    aim_wfn *wfn,
    int32_t n_inact,
    const int32_t *inact_mo_idx,
    int32_t n_act,
    const int32_t *act_mo_idx,
    const double *ref_mo_C,
    const double *rdm1_act,
    const double *rdm2_act_chem);

/* Unified loader for classic .wfn, arbitrary-width free-form Wide-WFN, and .wfx / AIM-WFX-3.0:
 * automatically computes analytic primitive overlap S and verifies MO/NO orthonormality
 * (detecting and repairing third-party f/g/h shell permutations when present).
 * Files with small-component (four-component) spinor blocks are refused with AIM_ERR_UNSUPPORTED: the scalar
 * orbitals hold the large component only. Two-component spinor files load (density and kinetic energy), but unless
 * the Hamiltonian is spin free and the shells are closed (or a spin-free file carries <Active 2-RDMs>) the handle is
 * AIM_XC_UNAVAILABLE. So is any file whose occupations, <Molecular Orbital Spin Types>, alpha/beta electron
 * counts and <Active 2-RDMs> do not determine the pair density (see aim_wfn_set_rhf_exchange_cumulant); an
 * <Active 2-RDMs> section with values missing, non-finite or inconsistent is such a case.
 * A <2RDM Block> is used only with the unrelaxed (CI_UNRELAXED) 1-RDM of the same state ordinal. When the selected
 * 1-RDM is ZVEC_RELAXED (a plain load prefers it), or the ordinals differ, the file's pair density is not used: the
 * load succeeds, the handle is AIM_XC_UNAVAILABLE (aim_wfn_xc_info), and IQA requests return
 * AIM_ERR_UNSUPPORTED, while the density, its derivatives and the basins stay available.
 * Incomplete one-particle data are refused with AIM_ERR_PARSE: a block with too few or too many or non-finite
 * values, a block opened and not closed, a .wfn without END DATA, an extended .wfx without <End of WFX File>, or a
 * handle whose electron count differs from <Number of Electrons> by more than 1e-3. A file without the optional
 * markers that is cut exactly between blocks cannot be recognised. In spin-free X2C files the orbitals give the
 * determinant and its exchange, but G and E_IQA use non-relativistic operators: E_IQA is not the source energy.
 * Known limits: a self-consistent .wfx that stores a density as non-orthonormal rows (for instance a picture-change
 * corrected density) is refused with AIM_ERR_PARSE, because the electron count is compared with the sum of the row
 * occupations. In a .wfn the mark of an unavailable pair density is the line after END DATA: a file cut there, or
 * rewritten by a tool that stops at END DATA, loads with exchange if its occupations look like a determinant.
 * Orthonormality is judged to 1e-3. */
AIM_API aim_wfn *aim_wfn_load_file(
    const char *path,
    int32_t *format_out,
    double *ortho_err_out,
    int32_t *perm_repaired_out,
    int32_t *status_out);

AIM_API aim_wfn *aim_wfn_load_wfx(const char *wfx_path, int32_t *status_out);

typedef enum {
    AIM_WFX_CI_UNRELAXED = 1,
    AIM_WFX_ZVEC_RELAXED = 2
} aim_wfx_density_kind;

/* Select one <State Specific 1-RDMs> block of a scalar or supported two-component WFX.
 * wfx_state is the positive file-local ordinal in the RDM block header. Solver root and symmetry belong to
 * the producer's state metadata. AIM_ERR_UNSUPPORTED means the requested state/kind is absent or the file
 * representation is unsupported. AIM_ERR_PARSE means the records are malformed or the selection is duplicated.
 * The ordinary loader continues to prefer the first ZVEC_RELAXED block, followed by the first CI_UNRELAXED block. */
AIM_API aim_wfn *aim_wfn_load_wfx_state(const char *path, int32_t wfx_state, int32_t density_kind,
                                             int32_t *status_out);

/* Report the 1-RDM source selected during loading. Both outputs are required. When the original file did not
 * supply a selected 1-RDM, both outputs are zero and the function returns AIM_ERR_UNSUPPORTED. */
AIM_API int32_t aim_wfn_get_wfx_state(const aim_wfn *wfn, int32_t *wfx_state_out, int32_t *density_kind_out);

/* Load one explicitly selected state-specific 1-RDM from a four-component WFX as a density-only J^0 field.
 * This returns a distinct handle, never aim_wfn: its scalar output is J^0 = psi^dagger psi, formed from both
 * large and small components. wfx_state is a positive file-local <KRDM Block> ordinal; density_kind is the exact,
 * case-sensitive token in that block. There is no implicit first-block or occupation-only selection. The handle
 * retains that identity; source root/symmetry are reported only when the WFX contains matching COSCI provenance.
 * The direct field API provides rho and analytic Cartesian derivatives through order two. It does not supply the
 * relativistic kinetic operator, G/K, exchange, IQA energy, or source-solver energy. */
AIM_API aim_wfx_4c_density *aim_wfx_4c_density_load_state(
    const char *wfx_path, int32_t wfx_state, const char *density_kind, int32_t *status_out);
AIM_API void aim_wfx_4c_density_destroy(aim_wfx_4c_density *density);
AIM_API int32_t aim_wfx_4c_density_get_state(
    const aim_wfx_4c_density *density,
    int32_t *wfx_state_out,
    char *density_kind_out,
    int32_t density_kind_capacity,
    int32_t *source_root_out,
    int32_t *source_symmetry_out,
    double *electron_count_out,
    double *rdm_trace_out);

/* Copy the selected state's spinor 1-RDM exactly as the loader read it: element (i, j) of the file's <Real Part> and
 * <Imag Part> goes to re_out[i * n + j] and im_out[i * n + j], with spinors in the file's order. n_spinors_out is
 * required and receives n. Pass both arrays NULL to query n; otherwise both are required, and capacity, the length of
 * each, must be at least n * n (AIM_ERR_RANGE if not). */
AIM_API int32_t aim_wfx_4c_density_get_rdm(
    const aim_wfx_4c_density *density,
    int32_t *n_spinors_out,
    int32_t capacity,
    double *re_out,  /* nullable together with im_out: [n * n] */
    double *im_out); /* nullable together with re_out: [n * n] */

AIM_API int32_t aim_wfx_4c_density_xc_info(
    const aim_wfx_4c_density *density,
    int32_t *xc_tier_out,
    double *trunc_residual_out,
    double *lambda_c_out);

AIM_API int32_t aim_wfx_4c_density_eval_pair_density(
    const aim_wfx_4c_density *density,
    aim_int n_pts,
    const double *r1_xyz_bohr,
    const double *r2_xyz_bohr,
    double *rho2_out,
    double *rho2_hartree_out,
    double *rho2_xc_out);

/* -------------------------------------------------------------------------
 * State checks: an exported state against the source program's own data
 * ------------------------------------------------------------------------- */
/* These functions compare arrays the caller supplies; reading the source program's files is the caller's task.
 * Complex matrices are row-major, with real and imaginary parts in separate arrays, and a modulus is hypot(re, im).
 * Each function returns AIM_OK whenever its inputs are valid, whatever the verdict, which is in the report; invalid
 * or non-finite inputs give AIM_ERR_ARG. */

/* The source matrix N is given in the WFX spinor order (n x n), */
#define AIM_STATE_NATIVE_SPINOR 1
/* or as a real (n/2) x (n/2) Kramers-pair matrix P, expanded to N(2p, 2q) = N(2p+1, 2q+1) = P(p, q)/2 and zero
 * elsewhere: spinors 2p and 2p+1 form pair p (a spin-free density summed over spin, as for MP2 with nz = 1). */
#define AIM_STATE_NATIVE_KRAMERS_PAIR 2

typedef struct aim_state_rdm_report {
    int32_t n_spinors;
    int32_t matches;                    /* max_abs_difference <= tolerance */
    int32_t control_supplied;
    int32_t control_rejected;           /* a control was supplied and its difference exceeds the tolerance */
    double  max_abs_difference;         /* max over i, j of |W(i,j) - N(i,j)| */
    double  control_max_abs_difference; /* the same for the control; 0 when none was supplied */
    double  wfx_hermiticity;            /* max over i, j of |W(i,j) - conj(W(j,i))| */
    double  native_hermiticity;         /* the same for N */
    double  wfx_trace_re, wfx_trace_im;
    double  native_trace_re, native_trace_im;
} aim_state_rdm_report;

/* Spinor 1-RDM check, for any route that exports one selected state (MP2, CCSDG, COSCI, LUCIAREL): compares the WFX
 * matrix W (n x n; from aim_wfx_4c_density_get_rdm, for instance) with the source program's matrix N, given in
 * native_form. An optional control, a deliberately wrong matrix in the same form, must be rejected. native_im and
 * control_im may be NULL for a real matrix and must be NULL in the Kramers-pair form; control_re NULL means no
 * control. tolerance must be positive. */
AIM_API int32_t aim_state_check_rdm(
    int32_t n_spinors,
    const double *wfx_re,
    const double *wfx_im,
    int32_t native_form,
    const double *native_re,
    const double *native_im,  /* nullable */
    const double *control_re, /* nullable */
    const double *control_im, /* nullable */
    double tolerance,
    aim_state_rdm_report *report_out);

typedef struct aim_state_spectral_report {
    int32_t n_negative_occupations;
    int32_t occupations_admissible; /* negative_occupation_l1 and -occupation_min are <= occupation_bound */
    int32_t within_bound;           /* residual_max and residual_frobenius <= residual_bound */
    int32_t n_negative_weights;
    double  occupation_min, occupation_max;
    double  negative_occupation_l1; /* minus the sum of the negative occupations */
    double  residual_max;           /* max over i, j of |R(i,j) - D(i,j)|, with R = V diag(occupations) V^H */
    double  residual_frobenius;     /* Frobenius norm of R - D */
    double  residual_bound;         /* 100 DBL_EPSILON n max(1, max over i, j of |D(i,j)|) */
    double  negative_weight_sum;    /* sum of the negative channel weights */
} aim_state_spectral_report;

/* Spectral check (COSCI): the recorded natural occupations and natural spinors must rebuild the source 1-RDM D
 * (n x n). V is n x n_support, row-major (V(i,k) at v[i * n_support + k]), with 1 <= n_support <= n. weights are the
 * signed channel weights (n_weights >= 0, NULL when n_weights is 0); their negative entries are counted and summed.
 * occupation_bound must be positive. */
AIM_API int32_t aim_state_check_spectral(
    int32_t n,
    int32_t n_support,
    const double *d_re,
    const double *d_im,
    const double *v_re,
    const double *v_im,
    const double *occupations,
    double occupation_bound,
    int32_t n_weights,
    const double *weights, /* nullable when n_weights is 0 */
    aim_state_spectral_report *report_out);

/* Tolerances of the SCF reference check. A scaled comparison of two numbers a and b has the value
 * |a - b| / (atol + rtol max(|a|, |b|)) and passes when the maximum of its values is <= 1. The fifth tolerance bounds
 * a relative Frobenius difference directly. The numbers in brackets are the published bounds, which a NULL pointer
 * selects; a tolerance that is supplied must be finite and positive. */
typedef struct aim_state_scf_tolerances {
    double occupation_atol, occupation_rtol; /* pair occupations (1e-13, 1e-13) */
    double energy_atol, energy_rtol;         /* pair energies (1e-10, 1e-12) */
    double rdm_relative_frobenius;           /* primitive 1-RDMs, large and small component each (1e-12) */
    double density_atol, density_rtol;       /* density at the probe points (2e-10, 2e-11) */
} aim_state_scf_tolerances;

/* Every difference is the WFX side minus the native side, and the report gives its absolute value. A "_scaled" field is
 * the maximum of the scaled differences described at aim_state_scf_tolerances. */
typedef struct aim_state_scf_report {
    int32_t n_pairs;
    int32_t n_probes;
    int32_t occupations_match;  /* occupation_max_scaled <= 1 */
    int32_t energies_match;     /* energy_max_scaled <= 1 */
    int32_t rdm_match;          /* large_relative_frobenius and small_relative_frobenius <= rdm_relative_frobenius */
    int32_t density_match;      /* density_max_scaled <= 1 */
    double  occupation_max_abs, occupation_max_scaled; /* over the pairs k: |WFX n_k - native n_k| */
    double  energy_max_abs, energy_max_scaled;         /* over the pairs k: |WFX energy - native energy| */
    double  large_max_abs;                             /* max over p, q of |D_WFX(p, q) - D_native(p, q)|, large */
    double  large_relative_frobenius;                  /* ||D_WFX - D_native||_F / max(1, ||D_WFX||_F, ||D_native||_F) */
    double  small_max_abs;                             /* the same two numbers for the small component */
    double  small_relative_frobenius;
    double  density_max_abs, density_max_scaled;       /* over the probes j: |rho_WFX(j) - rho_native(j)| */
    double  wfx_electrons, native_electrons;           /* the sums of the WFX and of the native pair occupations */
} aim_state_scf_report;

/* SCF reference check, for a Kramers-restricted four-component SCF reference exported as Kramers pairs: compares the
 * pair occupations, the pair energies, the spin-summed primitive 1-RDMs and the density at fixed probe points of the
 * WFX with those of the source program's own orbitals.
 *
 * n_large and n_small are the numbers of primitives of the large and the small component, one shared primitive basis
 * for both sides. The caller has already unfolded the source program's contracted orbitals onto the WFX primitives, so
 * that wfx_large and native_large (and wfx_small and native_small) have the same shape [n_pairs][n_prim][4] and refer
 * to the same primitives in the same order; large_values and small_values are the primitives themselves, evaluated at
 * the probe points, [n_probes][n_prim] (the caller fixes the points). This function does no unfolding and reads no
 * files. All arrays are row-major; the four numbers of a primitive are the quaternion components Q0 to Q3 of one pair.
 * The pairs are the electronic Kramers pairs, in the same order on both sides. Occupations are in electrons (2 for a
 * filled pair), so that they sum to the electron count.
 *
 * For each side and for each component the primitive 1-RDM is D(p, q) = sum over the pairs k of n_k times the sum over
 * c = 0..3 of Q[k][p][c] Q[k][q][c], with n_k the occupation of that side's pair k. It does not change when the
 * quaternion components of a pair are rotated by a phase, (Q0, Q1) and (Q2, Q3) each as a plane rotation by that
 * phase, so the arbitrary phase of each pair cannot make a correct export fail. The density at probe j is
 * rho(j) = sum over p, q of chi_L[j][p] D_L(p, q) chi_L[j][q] plus the same sum for the small component.
 *
 * tolerances is nullable: NULL selects the published bounds named in aim_state_scf_tolerances, which are, for the
 * occupations 1e-13 absolute and 1e-13 relative, for the energies 1e-10 absolute and 1e-12 relative, for the
 * primitive 1-RDM relative Frobenius difference 1e-12, and for the density 2e-10 absolute and 2e-11 relative. Each
 * scaled difference is |a - b| / (atol + rtol max(|a|, |b|)) and passes when its maximum is <= 1, with the comparison
 * done on the doubles themselves.
 *
 * Every sum runs in a fixed serial order (pairs, then primitives, then probes, each in ascending index), so repeated
 * calls agree bit for bit. Memory beyond the inputs is O(n_large + n_small + n_probes): the 1-RDMs are built one row at
 * a time. The function returns AIM_OK for valid input, whatever the verdicts, which are in the report; a null
 * pointer, a count below 1, a size that overflows, a non-finite input or an invalid tolerance gives AIM_ERR_ARG, and
 * a failed allocation AIM_ERR_NOMEM. */
AIM_API int32_t aim_state_check_scf(
    int32_t n_pairs,
    int32_t n_large,
    int32_t n_small,
    int32_t n_probes,
    const double *wfx_occupations,    /* [n_pairs] */
    const double *native_occupations, /* [n_pairs] */
    const double *wfx_energies,       /* [n_pairs] */
    const double *native_energies,    /* [n_pairs] */
    const double *wfx_large,          /* [n_pairs][n_large][4] */
    const double *native_large,       /* [n_pairs][n_large][4] */
    const double *wfx_small,          /* [n_pairs][n_small][4] */
    const double *native_small,       /* [n_pairs][n_small][4] */
    const double *large_values,       /* [n_probes][n_large] */
    const double *small_values,       /* [n_probes][n_small] */
    const aim_state_scf_tolerances *tolerances, /* nullable: the published bounds */
    aim_state_scf_report *report_out);

/* ---- The registry of candidate selector fields (First Principles page, section 9) -----------------------------------
 * A selector is the scalar field whose gradient flow defines the atoms. A candidate is scored by five marks:
 * M1 its boundary term is the one a deformation class of the axioms produces; M2 the regional kinetic and virial
 * energies close without anomaly; M3 it is nonnegative; M4 its basins partition space and are fixed by their peaks;
 * M5 charge may cross its boundary. A mark counts when it is shown to hold or does not apply to the field;
 * an open or failed mark does not count. Five marks: green (an admissible
 * selector); four: yellow (provisional: use it only with the failed mark reported on every result); three or fewer: red
 * (a diagnostic, never an atom definition). best_case_tier is the tier if every open mark were shown. The data is
 * site/first-principles/selectors.json and the table is generated from it; the functions evaluate no field. All
 * strings are static and owned by the library. */
enum { AIM_MARK_NO = 0, AIM_MARK_YES = 1, AIM_MARK_NA = 2, AIM_MARK_OPEN = 3 };
enum { AIM_TIER_RED = 0, AIM_TIER_YELLOW = 1, AIM_TIER_GREEN = 2 };

typedef struct aim_selector_info {
    const char *id;           /* short identifier, for example "rho" or "rho_u" */
    const char *alias;        /* the project's other name for the field, or "" */
    const char *field;        /* the field in words and symbols */
    const char *slice;        /* the slice it needs: "none", "named u" or "body frame" */
    int32_t     marks[5];     /* M1..M5: AIM_MARK_NO, _YES, _NA or _OPEN */
    int32_t     marks_met;    /* the number of marks equal to AIM_MARK_YES or AIM_MARK_NA */
    int32_t     tier;         /* AIM_TIER_GREEN, _YELLOW or _RED, from marks_met */
    int32_t     best_case_tier; /* the tier if every open mark were shown to hold */
    const char *verdict;      /* "admissible", "provisional", "diagnostic" or "open" */
    const char *note;         /* a remark, or "" */
} aim_selector_info;

AIM_API int32_t aim_selector_count(void);
/* Copy entry `index` (0 .. count-1) into *out. AIM_OK, or AIM_ERR_ARG for a null pointer or a bad index. */
AIM_API int32_t aim_selector_get(int32_t index, aim_selector_info *out);
/* The index of the entry with this id, or -1 if there is none. */
AIM_API int32_t aim_selector_find(const char *id);
/* The tier that five marks give under the rule above (a pure function of the marks), or AIM_ERR_ARG for null. */
AIM_API int32_t aim_selector_tier_of_marks(const int32_t marks[5]);

/* Export free-form Wide-WFN (no Fortran *** column overflow) and AIM-WFX-3.0 */
AIM_API int32_t aim_wfn_write_wide_wfn(const aim_wfn *wfn, const char *path);
AIM_API int32_t aim_wfn_write_wfx3(const aim_wfn *wfn, const char *path);

/* AIM-WFX-3.0 Electromagnetic Fields, Pulses, Frequency Response RDMs & Trajectory Frames */
enum aim_em_envelope {
    AIM_EM_ENV_STATIC      = 0,
    AIM_EM_ENV_CW          = 1, /* A * cos(omega*(t - t0) + phase) */
    AIM_EM_ENV_GAUSSIAN    = 2, /* A * exp(-0.5*((t - t0)/sigma)^2) * cos(...) */
    AIM_EM_ENV_SIN2        = 3, /* A * sin^2(pi*(t - t0)/dur) * cos(...) inside [t0, t0+dur] */
    AIM_EM_ENV_TRAPEZOIDAL = 4  /* 10% ramp-up, 80% flat-top, 10% ramp-down over [t0, t0+dur] */
};

typedef struct aim_em_pulse_mode {
    int32_t envelope;        /* enum aim_em_envelope */
    double  omega_au;
    double  damping_au;
    double  t0_au;
    double  duration_au;     /* sigma (GAUSSIAN) or full pulse width (SIN2 / TRAPEZOIDAL) */
    double  phase_rad;
    double  e_re[3];
    double  e_im[3];
    double  b_re[3];
    double  b_im[3];
    double  a_re[3];
    double  a_im[3];
} aim_em_pulse_mode;

typedef struct aim_em_field_spec {
    double   efield[3];
    double   bfield[3];
    double   gauge_origin[3];
    int32_t  has_gauge_origin;
    double   vec_potential[3];
    int32_t  has_vec_potential;
    int32_t  london_giao;
    double   time_au;
    int32_t  time_step_index;
    int32_t  n_pulse_modes;
} aim_em_field_spec;

typedef struct aim_freq_response_meta {
    int32_t block_index;
    char    label[64];
    double  omega_au;
    double  damping_au;
    int32_t is_4c;
    int32_t dim;
} aim_freq_response_meta;

typedef struct aim_wfx_frame_meta {
    int32_t frame_index;
    int32_t time_step_index;
    double  time_au;
    int32_t has_nuclear_velocities;
    int32_t has_external_field;
} aim_wfx_frame_meta;

AIM_API int32_t aim_wfn_get_em_field(const aim_wfn *wfn, aim_em_field_spec *spec_out);
AIM_API int32_t aim_wfn_set_em_field(aim_wfn *wfn, const aim_em_field_spec *spec);
AIM_API int32_t aim_wfn_get_em_pulse_modes(
    const aim_wfn *wfn, int32_t *n_modes_out, int32_t capacity, aim_em_pulse_mode *modes_out);
AIM_API int32_t aim_wfn_set_em_pulse_modes(
    aim_wfn *wfn, int32_t n_modes, const aim_em_pulse_mode *modes);

AIM_API int32_t aim_wfx_4c_density_get_em_field(
    const aim_wfx_4c_density *density, aim_em_field_spec *spec_out);
AIM_API int32_t aim_wfx_4c_density_get_em_pulse_modes(
    const aim_wfx_4c_density *density, int32_t *n_modes_out, int32_t capacity, aim_em_pulse_mode *modes_out);

AIM_API int32_t aim_em_field_eval_point(
    const aim_em_field_spec *spec,
    int32_t n_modes,
    const aim_em_pulse_mode *modes,
    double time_au,
    const double xyz_bohr[3],
    double e_out3[3],
    double b_out3[3],
    double a_out3[3]);

AIM_API int32_t aim_wfn_freq_response_1rdm_count(const aim_wfn *wfn);
AIM_API int32_t aim_wfn_get_freq_response_1rdm(
    const aim_wfn *wfn, int32_t index, aim_freq_response_meta *meta_out,
    int32_t capacity, double *re_out, double *im_out);
AIM_API int32_t aim_wfn_freq_response_2rdm_count(const aim_wfn *wfn);
AIM_API int32_t aim_wfn_get_freq_response_2rdm(
    const aim_wfn *wfn, int32_t index, aim_freq_response_meta *meta_out,
    int32_t capacity, double *re_out, double *im_out);

AIM_API int32_t aim_wfx_4c_density_freq_response_1rdm_count(const aim_wfx_4c_density *density);
AIM_API int32_t aim_wfx_4c_density_get_freq_response_1rdm(
    const aim_wfx_4c_density *density, int32_t index, aim_freq_response_meta *meta_out,
    int32_t capacity, double *re_out, double *im_out);
AIM_API int32_t aim_wfx_4c_density_freq_response_2rdm_count(const aim_wfx_4c_density *density);
AIM_API int32_t aim_wfx_4c_density_get_freq_response_2rdm(
    const aim_wfx_4c_density *density, int32_t index, aim_freq_response_meta *meta_out,
    int32_t capacity, double *re_out, double *im_out);

AIM_API int32_t aim_wfx_frame_count(const char *wfx_path, int32_t *status_out);
AIM_API aim_wfn *aim_wfx_load_frame(
    const char *wfx_path, int32_t frame_index, aim_wfx_frame_meta *meta_out, int32_t *status_out);
AIM_API int32_t aim_wfn_get_frame_meta(
    const aim_wfn *wfn, aim_wfx_frame_meta *meta_out, double *vel_out3n);
AIM_API int32_t aim_wfn_set_nuclear_velocities(aim_wfn *wfn, const double *vel_3n);
AIM_API int32_t aim_wfx_4c_frame_count(const char *wfx_path, int32_t *status_out);
AIM_API aim_wfx_4c_density *aim_wfx_4c_load_frame(
    const char *wfx_path, int32_t frame_index, int32_t wfx_state, const char *density_kind,
    aim_wfx_frame_meta *meta_out, int32_t *status_out);
AIM_API int32_t aim_wfx_append_frame(
    const char *wfx_path, const aim_wfn *frame_wfn, const aim_wfx_frame_meta *meta);

AIM_API int32_t aim_wfn_nao(const aim_wfn *wfn);
AIM_API int32_t aim_wfn_natoms(const aim_wfn *wfn);
AIM_API double  aim_wfn_nelec(const aim_wfn *wfn);
AIM_API void    aim_wfn_destroy(aim_wfn *wfn);

#ifdef __cplusplus
}
#endif

#endif /* AIM_WFN_H */

/* ==================== END include/aim/wfn.h ==================== */

/* ==================== BEGIN include/aim/ints.h ==================== */
/*
 * aim/ints.h — Analytical McMurchie-Davidson 1e/2e/3c/DF integrals & external providers
 *
 * Part of the libaim public API (umbrella header: aim.h).
 * SPDX-License-Identifier: MIT
 */

#ifndef AIM_INTS_H
#define AIM_INTS_H


#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------
 * 4. Native Analytical McMurchie-Davidson 1e & 2e Molecular Integrals
 * ------------------------------------------------------------------------- */
AIM_API int32_t aim_md_int1e(
    const aim_wfn *wfn,
    double *S_out,     /* [nao * nao] nullable */
    double *T_out,     /* [nao * nao] nullable */
    double *Vnuc_out); /* [nao * nao] nullable */

AIM_API int32_t aim_md_int2e_full(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    double *eri_out);  /* [nao * nao * nao * nao] chemists' (mu nu | kappa lambda) */

/* Shell-based integral handle. AOs sharing a centre, an angular momentum and an exponent list form a shell; the
 * handle holds the Hermite expansion of every primitive pair (memory O(nao^2)) and is read-only after creation, so
 * one handle may serve concurrent calls. Returns NULL for l > 8 or on allocation failure. */
typedef struct aim_ints aim_ints;

/* Screening threshold tau (hartree). A shell quartet is skipped when its Cauchy-Schwarz bound Q_ab Q_cd (J/K builds:
 * times the largest density element it multiplies) is below tau, and primitive quartets are skipped whose bounds sum
 * to less than tau per integral. For the dense integrals every element is therefore within about 2 tau of the
 * unscreened one, up to rounding. tau = 0 skips nothing. */
#define AIM_INTS_TAU_DEFAULT 1e-13

typedef struct aim_ints_stats {
    int64_t n_quartets;       /* unique shell quartets (J/K: summed over batches, same count) */
    int64_t n_screened;       /* shell quartets skipped */
    int64_t n_prim_screened;  /* primitive quartets skipped inside evaluated shell quartets */
    double  screened_bound;   /* largest bound of any skipped shell quartet */
    char    provider[40];     /* who computed the integrals: "internal" or "name version" */
} aim_ints_stats;

AIM_API aim_ints *aim_ints_create(const aim_wfn *wfn);
AIM_API void        aim_ints_destroy(aim_ints *ints);
AIM_API int32_t     aim_ints_nao(const aim_ints *ints);
AIM_API int32_t     aim_ints_nshells(const aim_ints *ints);

/* ao_out: nullable [nfunc] AO indices of the shell (not necessarily contiguous) */
AIM_API int32_t aim_ints_shell(
    const aim_ints *ints,
    int32_t shell,
    int32_t *l_out,
    int32_t *nfunc_out,
    int32_t *nprim_out,
    int32_t *ao_out);

/* Q_out[nshells * nshells]: |(ab|cd)| <= Q[a,b] Q[c,d] for all functions of the shells */
AIM_API int32_t aim_ints_schwarz(const aim_ints *ints, double *Q_out);

/* All integrals, eri_out[nao^4], threaded through ctx; results are bit-identical for any thread count */
AIM_API int32_t aim_ints_eri_dense(
    aim_ctx *ctx,
    const aim_ints *ints,
    double tau,
    double *eri_out,
    aim_ints_stats *stats_out /* nullable */);

/* Direct builds without nao^4 storage: J[d][mn] = sum_kl (mn|kl) D[d][kl], K[d][mn] = sum_kl (mk|nl) D[d][kl] for
 * n_dm densities, row-major [n_dm * nao * nao], D not necessarily symmetric. Screening uses the density elements a
 * quartet multiplies; tau bounds each skipped quartet, so the error of an element of J or K is a sum of such terms.
 * Bit-identical for any thread count. Memory: threads x (2 n_dm nao^2 + one quartet) beyond the handle. */
AIM_API int32_t aim_ints_jk(
    aim_ctx *ctx,
    const aim_ints *ints,
    int32_t n_dm,
    const double *D,
    double tau,
    double *J_out,                  /* nullable */
    double *K_out,                  /* nullable */
    aim_ints_stats *stats_out);   /* nullable */

/* Two- and three-centre Coulomb integrals over an auxiliary basis supplied by the caller (any aim_wfn, turned
 * into a handle with aim_ints_create): V_out[naux * naux] = (P|Q), out[nao * nao * naux] = (mn|P). Unscreened. */
AIM_API int32_t aim_ints_2c(const aim_ints *aux, double *V_out);
AIM_API int32_t aim_ints_3c(aim_ctx *ctx, const aim_ints *orb, const aim_ints *aux, double *out);

/* Density fitting in the Coulomb metric, (mn|kl) ~ sum_Q B[mn Q] B[kl Q]. The metric, scaled to unit diagonal, is
 * factorised by pivoted Cholesky; auxiliary functions whose pivot does not exceed lindep (> 0) are dropped as
 * linearly dependent and counted. The fitting error is measured exactly: residual r_mn = (mn|mn) - sum_Q B[mn Q]^2
 * (>= 0 up to rounding) bounds every element, |(mn|kl) - fit| <= sqrt(r_mn r_kl) <= max_residual.
 * Memory: nao^2 naux doubles. */
#define AIM_DF_LINDEP_DEFAULT 1e-12

typedef struct aim_df aim_df;

typedef struct aim_df_report {
    int32_t n_aux;                  /* auxiliary functions supplied */
    int32_t n_fit;                  /* kept; n_aux - n_fit were dropped as linearly dependent */
    double  smallest_pivot;         /* smallest kept pivot of the unit-diagonal metric */
    double  largest_dropped_pivot;  /* 0 if none was dropped */
    double  max_residual;           /* hartree */
    double  min_residual;           /* negative values show the rounding level */
} aim_df_report;

AIM_API aim_df *aim_df_create(
    aim_ctx *ctx,
    const aim_ints *orb,
    const aim_ints *aux,
    double lindep,
    aim_df_report *report_out /* nullable */);
AIM_API void    aim_df_destroy(aim_df *df);
AIM_API int32_t aim_df_residual(const aim_df *df, double *residual_out /* [nao * nao] */);
/* as aim_ints_jk, with the fitted integrals */
AIM_API int32_t aim_df_jk(
    aim_ctx *ctx,
    const aim_df *df,
    int32_t n_dm,
    const double *D,
    double *J_out,   /* nullable */
    double *K_out);  /* nullable */

/* The Boys function as the engine evaluates it: F_out[m_max + 1] = F_0..F_m_max(T), T >= 0, for m_max up to four
 * times the largest l in the handle, to better than 1e-14 relative (table with a bounded Taylor remainder below
 * T = 36, erf and upward recursion above). */
AIM_API int32_t aim_ints_boys(const aim_ints *ints, int32_t m_max, double T, double *F_out);

/* S, T and V_ne (each [nao * nao], nullable) from the handle's provider */
AIM_API int32_t aim_ints_int1e(const aim_ints *ints, double *S_out, double *T_out, double *Vnuc_out);

/* Optional external providers of the shell integrals. The internal engine is the default and the reference; a
 * provider is used only by a handle created with aim_ints_create_with_provider, and never as a fallback. The
 * library links none: a provider is a table of functions, filled by the caller or by the init symbol of a shared
 * library loaded explicitly with aim_ints_provider_load. Handles with a provider serve int1e, eri_shells,
 * schwarz, eri_dense and jk (shell-level screening only); two-/three-centre integrals and density fitting are
 * internal and refuse such handles.
 *
 * Contract. Function f of a shell is sum_k sum_c weights[(k * nfunc + f) * ncart + c] x^lx y^ly z^lz
 * exp(-exponents[k] r^2), r from center, ncart = (l+1)(l+2)/2 monomials with lx descending, then ly descending; all
 * normalisation is in the weights. Integral blocks are row-major in shell function order: pair_1e writes [na * nb]
 * blocks (nullable), eri_shells writes (ab|cd) into [na * nb * nc * nd]. Both must be callable concurrently on one
 * state and deterministic, and return AIM_OK or an error code. create returns NULL and sets *status on failure;
 * the views are valid only during the call. */
#define AIM_INTS_PROVIDER_ABI 1u

typedef struct aim_ints_shell_view {
    int32_t       l, nfunc, nprim;
    double        center[3];
    const double *exponents;   /* [nprim] */
    const double *weights;     /* [nprim * nfunc * ncart] */
} aim_ints_shell_view;

typedef struct aim_ints_provider {
    uint32_t    abi_version;   /* AIM_INTS_PROVIDER_ABI */
    const char *name;
    const char *version;
    void *(*create)(int32_t n_shells, const aim_ints_shell_view *shells, int32_t n_atoms, const double *atomic_Z,
                    const double *atom_xyz, int32_t *status);
    void (*destroy)(void *state);
    int32_t (*pair_1e)(const void *state, int32_t a, int32_t b, double *S, double *T, double *Vnuc);
    int32_t (*eri_shells)(const void *state, int32_t a, int32_t b, int32_t c, int32_t d, double *out);
} aim_ints_provider;

typedef int32_t (*aim_ints_provider_init_fn)(aim_ints_provider *provider_out);
typedef struct aim_ints_provider_dso aim_ints_provider_dso;

/* init_symbol NULL: "aim_ints_provider_init". Unload only after every handle using the provider is destroyed. */
AIM_API aim_ints_provider_dso *aim_ints_provider_load(
    const char *dso_path,
    const char *init_symbol,
    aim_ints_provider *provider_out,
    int32_t *status_out);
AIM_API void aim_ints_provider_unload(aim_ints_provider_dso *dso);

AIM_API aim_ints *aim_ints_create_with_provider(
    const aim_wfn *wfn,
    const aim_ints_provider *provider,
    int32_t *status_out /* nullable */);
AIM_API const char *aim_ints_provider_name(const aim_ints *ints);

/* (ab|cd) of one shell quartet, row-major out[na * nb * nc * nd] in the AO order of aim_ints_shell */
AIM_API int32_t aim_ints_eri_shells(
    const aim_ints *ints,
    int32_t a,
    int32_t b,
    int32_t c,
    int32_t d,
    double *out);

#ifdef __cplusplus
}
#endif

#endif /* AIM_INTS_H */

/* ==================== END include/aim/ints.h ==================== */

/* ==================== BEGIN include/aim/jet.h ==================== */
/*
 * aim/jet.h — Analytical AO & density jets (up to 6th order) and batch evaluators
 *
 * Part of the libaim public API (umbrella header: aim.h).
 * SPDX-License-Identifier: MIT
 */

#ifndef AIM_JET_H
#define AIM_JET_H


#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------
 * 5. Analytic Density, Gradient, Hessian, Kinetic (G, K), & Lagrangian Jets
 * ------------------------------------------------------------------------- */
/* Every basis function and its derivatives at one point, to order deriv_order = 0 .. AIM_AO_JET_MAX_ORDER:
 * ao_out[comp * nao + mu] for comp < AIM_AO_JET_NCOMP(deriv_order), nao = aim_wfn_nao(wfn). Components are ordered
 * by total order, then by the power of d/dx descending, then of d/dy descending (value; x, y, z; xx, xy, xz, yy, yz,
 * zz; xxx, xxy, xxz, ...): component (lx, ly, lz) is AIM_AO_JET_INDEX(lx, ly, lz) (CONVENTIONS.md Section 4.5).
 * The components of orders 0 to 2 are computed as for deriv_order 2 whatever the order asked for (the same bits under
 * the floating-point model of Section 4.6). This function makes no precision
 * judgment: AIM_OK says nothing about how many digits survive where terms cancel (aim_eval_density_jet judges the
 * density's derivatives). AIM_ERR_ARG, with nothing written, for a NULL pointer or deriv_order outside the range. */
AIM_API int32_t aim_eval_ao_jet(
    const aim_wfn *wfn,
    const double *xyz,
    int32_t deriv_order,
    double *ao_out);

/* The density and its derivatives of order 0 to 2, and G and K, at many points (K - G = -lap rho / 4). It makes no
 * precision judgment and cannot see cancellation across orbital coefficients: a density from a .wfn or .wfx file can
 * lose every digit there with AIM_OK. aim_eval_density_jet judges the density's derivatives.
 * Returns AIM_OK; AIM_ERR_ARG, with nothing written, for a NULL wfn, n_pts below 0, NULL xyz_pts with points to
 * evaluate, or deriv_order outside 0 to 2; AIM_ERR_NOMEM when a worker could not allocate its scratch, or when the
 * n_pts bytes that record this could not be had: the outputs of the points of a worker that failed are then not
 * written, and the others are. */
AIM_API int32_t aim_eval_density_batch(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    aim_int n_pts,
    const double *xyz_pts,
    int32_t deriv_order,
    int32_t compute_kinetic,
    double *rho_out,
    double *grad_out,
    double *hess_out,
    double *lap_out,
    double *G_out,
    double *K_out);

/* The density rho = sum_i n_i |psi_i|^2, with <EDF> core densities, and its derivatives at one point, to order
 * deriv_order = 0 .. AIM_AO_JET_MAX_ORDER, judged by a bound of their rounding error (CONVENTIONS.md Section 4.6):
 * rho_out[comp] for comp < AIM_AO_JET_NCOMP(deriv_order), in the order of AIM_AO_JET_INDEX. Orders 0 to 2 are the
 * bits of aim_eval_density_batch; as there, orbitals of occupation exactly 0 are left out, of rho_out and of
 * bound_out alike. The identity of bits, with the batch and between the orders asked, needs floating point evaluated
 * expression by expression (CONVENTIONS.md Section 4.6): compile the library or its amalgamation with
 * -ffp-contract=off, not as gnu17 with -march=native, which contracts across statements. Under icx the sources set
 * precise floating point themselves.
 *   bound_out (nullable, same size) bounds each |computed - exact|, to first order in DBL_EPSILON / 2, from the basis
 *     functions through the orbital contraction and the product rule. The stored weights, exponents and coefficients are
 *     taken as exact; underflow is not included. Section 4.6 gives the condition under which the underflow of one
 *     basis-function term stays below the floor; the contraction and the product rule can magnify it beyond.
 *   estimate_out (nullable, same size) is the same with less charged to each term. It is NOT a bound: errors exceed it.
 *   imprecise_out (nullable) has bit n set when order n is imprecise: some derivative of order n or its bound is not
 *     finite, or some bound is above both sqrt(DBL_EPSILON) times the size of order n and AIM_DENSITY_JET_FLOOR. The
 *     size of an order is the Frobenius norm of all its derivatives at the point. An order that vanishes as a whole, its
 *     size not above the same norm of its bounds (as at a critical point, an inversion center or a node), is judged also
 *     against T_m AIM_DENSITY_JET_LENGTH^(m - n) for the higher orders m that keep their digits, T_m their sizes.
 * Returns AIM_OK, or AIM_ERR_PRECISION with every output written when some order up to deriv_order is imprecise;
 * AIM_ERR_ARG, with nothing written, for a NULL wfn, xyz or rho_out, deriv_order outside the range or a coordinate
 * that is not finite; AIM_ERR_NOMEM. */
AIM_API int32_t aim_eval_density_jet(
    const aim_wfn *wfn,
    const double *xyz,
    int32_t deriv_order,
    double *rho_out,
    double *bound_out,
    double *estimate_out,
    int32_t *imprecise_out);

#ifdef __cplusplus
}
#endif

#endif /* AIM_JET_H */

/* ==================== END include/aim/jet.h ==================== */

/* ==================== BEGIN include/aim/topology.h ==================== */
/*
 * aim/topology.h — Critical points, multipole approximate density, persistence & spacetime CPs
 *
 * Part of the libaim public API (umbrella header: aim.h).
 * SPDX-License-Identifier: MIT
 */

#ifndef AIM_TOPOLOGY_H
#define AIM_TOPOLOGY_H


#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------
 * 6. Critical Points, Bond Paths, & 4D Sylvester Inertia
 * ------------------------------------------------------------------------- */
/* Newton refinement of one critical point from seed_xyz, followed by the sampled local test (the "certify" in these
 * two names is historical). Returns AIM_OK for a Newton step below 1e-8 bohr or an exact zero gradient and Hessian
 * at positive density (rank zero, which does not pass the local test). Returns
 * AIM_ERR_CONVERGE when it did not; cp_out then holds the last iterate, with local_test_passed = 0 and
 * krawczyk_radius = -1, and its type does not describe a critical point. Other negative values leave cp_out
 * untouched. krawczyk_box_halfwidth <= 0 selects 1e-4 bohr. No threshold is absolute in the density: convergence is
 * judged on the step, rank relative to the largest Hessian eigenvalue (1e-10). */
AIM_API int32_t aim_refine_and_certify_cp(
    const aim_wfn *wfn,
    const double *seed_xyz,
    double krawczyk_box_halfwidth,
    aim_cp *cp_out);

AIM_API int32_t aim_certify_cp_flat(
    const aim_wfn *wfn,
    const double *seed_xyz,
    double krawczyk_box_halfwidth,
    double *out_buf14);

/* -------------------------------------------------------------------------
 * Critical-point search of a molecular density
 *
 * A sampled multistart Newton search (seeds from the geometry, from the points already found, and from a
 * deterministic low-discrepancy sequence in a box about the nuclei), refined in rounds. It carries no completeness
 * guarantee: points can be missed. The Poincare-Hopf sum n - b + r - c of the points found is reported as computed.
 * When the superlevel set rho >= rho_floor is compact (the density is below rho_floor outside a box), with every
 * critical point in it listed and none degenerate, the sum is the Euler characteristic of the region rho >= rho_floor,
 * which is 1 when that region is a ball, as for most molecules. A density with zero surfaces,
 * as one orbital that a diffuse basis makes change sign far out (H2+ in aug-cc-pVQZ: two maxima of 5.5e-10 beyond a
 * closed zero surface), splits the region, and the sum is then that of its parts: AIM_CPS_SEPARATE_REGIONS says that
 * no listed bond point joins all the listed maxima (each path is followed for at most 4000 steps of at most 0.3 bohr,
 * so a maximum more than about 1200 bohr along a path is not joined, and a path from a bond point that leaves the
 * search box or reaches no listed maximum joins nothing), and aim_cp_regions numbers the regions. So a sum other
 * than 1 means points are missing (or lie outside the box or are degenerate), the superlevel set is not compact, or
 * rho >= rho_floor is not a ball; a sum of 1 does not show that none are missing. The local_test_passed member of
 * aim_cp is a contraction test sampled at 27 points of a small box, not an interval proof. The result is the same
 * for every backend and thread count.
 * ------------------------------------------------------------------------- */
enum aim_cp_search_flag {
    AIM_CPS_PH_MISMATCH        = 1,  /* n - b + r - c != 1 */
    AIM_CPS_TRUNCATED          = 2,  /* more points found than max_cps */
    AIM_CPS_DEGENERATE_POINTS  = 4,  /* rank < 3 zeros of grad rho were reached; not listed or counted */
    AIM_CPS_LOCAL_TEST_FAILED  = 8,  /* some listed points fail the sampled contraction test */
    AIM_CPS_STILL_FINDING      = 16, /* the last round still added points */
    AIM_CPS_BELOW_FLOOR_ZEROS  = 32, /* zeros of grad rho below rho_floor were reached and discarded */
    AIM_CPS_DENSITY_AT_BOX     = 64, /* rho >= rho_floor on a face of the box: points may lie outside it */
    AIM_CPS_SOURCE_FAILED      = 128, /* the density callback failed: nothing else in the report is a result */
    AIM_CPS_SEPARATE_REGIONS   = 256  /* no listed bond point joins all the listed maxima into one region, as far as
                                         * the paths from them reach listed maxima inside the box */
};

typedef struct aim_cp_search_options {
    double  rho_floor;    /* points of lower density are not reported; <= 0 selects 1e-10 */
    double  box_margin;   /* search box margin beyond the nuclei in bohr; <= 0 selects 12 */
    int32_t max_rounds;   /* refinement rounds after the geometric round; <= 0 selects 6 */
    int32_t reserved;     /* set to 0 */
} aim_cp_search_options;

typedef struct aim_cp_search_report {
    int32_t status_flags;       /* OR of enum aim_cp_search_flag */
    int32_t n_found;            /* non-degenerate points found */
    int32_t n_written;          /* points stored in cps_out */
    int32_t counts_nbrc[4];     /* over all n_found points */
    int32_t euler;              /* n - b + r - c of those counts */
    int32_t n_degenerate;       /* distinct degenerate zeros reached; a continuum of them gives many */
    int32_t n_local_test_failed;
    int32_t rounds;             /* refinement rounds run */
    int32_t n_new_last_round;   /* non-degenerate points first reached in the last round */
    int32_t source_status;      /* the callback's status when AIM_CPS_SOURCE_FAILED is set, else 0 */
    int64_t n_seeds;            /* Newton iterations started (seeds at or above the floor) */
    int64_t n_unconverged;
    int64_t n_left_region;      /* left the box or fell far below the floor */
    int64_t n_below_floor;      /* converged below the floor and discarded */
    double  rho_floor;
    double  box_lo[3];
    double  box_hi[3];
    double  box_face_rho_max;   /* largest density sampled on a 41 x 41 mesh of each box face */
} aim_cp_search_report;

/* A real density seen by the search. eval writes rho at xyz, and for deriv_order 2 also grad[3] and the row-major
 * hess[9] (both NULL for deriv_order 0); it returns AIM_OK or a negative status. The values must be finite wherever
 * it is called in the box: a value that is not counts as a failure with AIM_ERR_RANGE. A failure ends the search: that
 * status is returned (AIM_ERR_ARG for a positive one) and report carries AIM_CPS_SOURCE_FAILED, which tells a
 * callback's AIM_ERR_RANGE or AIM_ERR_CONVERGE apart from the search's own. It is called concurrently, each caller with its own scratch of n_scratch doubles, and must be deterministic.
 * The centres (usually the nuclei, at least one) fix the search box and the geometric seeds. */
typedef int32_t (*aim_density_jet_fn)(void *user, const double xyz[3], int32_t deriv_order, double *scratch,
                                        double *rho, double grad[3], double hess[9]);

typedef struct aim_density_source {
    aim_density_jet_fn eval;
    void           *user;
    aim_int       n_scratch;
    int32_t         n_centers;
    int32_t         n_extra_seeds;   /* optional further seeds */
    int32_t         n_mirror_planes; /* optional symmetry planes (r - mirror_point) . n = 0 of the caller, used only for
                                      * seeding; aim_search_critical_points takes none from a wavefunction in 1.7.1 */
    int32_t         reserved;        /* set to 0 */
    const double   *center_xyz;      /* [3 * n_centers] */
    const double   *extra_seed_xyz;  /* [3 * n_extra_seeds] */
    const double   *mirror_point;    /* [3] */
    const double   *mirror_normals;  /* [3 * n_mirror_planes], unit vectors */
} aim_density_source;

/* An approximate density that guides the ray integration of the basins (aim_integrate_atom_adaptive_flat and the
 * other ray entry points that take a context). The integrator finds each interatomic surface along a ray by bisection,
 * and each step is an ascent on the exact density. With a guide the bisection is first run on the guide, down to a
 * width where the guide is trusted; the exact density then checks the two ends of that interval, and the exact
 * bisection resumes inside it. A proposal that the exact density does not confirm is dropped (the call then costs two
 * ascents more than without a guide) and the bisection runs as before, so a guide changes the cost and not the
 * surface: the crossing it ends with is the crossing between the same two exactly confirmed points. A bad guide
 * therefore costs time and cannot change a result beyond the bisection width. A guide helps when the exact density is
 * expensive (a large basis, many core functions, a heavy atom) or hard to climb.
 *
 * guide->eval is called with deriv_order 0 (rho), deriv_order 1 (rho and grad[3], hess NULL), and deriv_order 2
 * (rho, grad[3], and hess[9] when BK natural-flow pre-refines angular patches and seeds critical points for
 * aim_integrate_density_basins / _flow / _flow_source), concurrently, each caller with its own scratch of
 * guide->n_scratch doubles, and must be deterministic; rho must be positive where the exact density is. On small
 * wavefunctions (below ~250 AOs) evaluating the guide can cost more than the exact basis; the guide helps when
 * the exact density is expensive (large nao, many core primitives, heavy atoms, 4c spinors) or hard to climb.
 * The multipole approximate density (aim_multipole_approx_density_as_source) is such a source. Only eval, user and n_scratch are
 * read; the attractors and centers are those of the wavefunction. The context copies the structure, not what user
 * points to: that, and the callback, must stay valid until the guide is cleared (guide NULL) or the context is
 * destroyed. The guide is optional and off by default. AIM_ERR_ARG for a NULL eval or a negative n_scratch. */
AIM_API int32_t aim_ctx_set_basin_guide(aim_ctx *ctx, const aim_density_source *guide);

/* Evaluate the selected four-component J^0 field at one Cartesian point in bohr. rho_out is required; grad_out
 * and hess_out are optional, and are written when deriv_order is at least one or two. The density is the real-space
 * contraction of the selected full-complex spinor 1-RDM with the explicit quaternion/Kramers spinor basis. */
AIM_API int32_t aim_wfx_4c_density_eval_point(
    const aim_wfx_4c_density *density,
    const double xyz_bohr[3],
    int32_t deriv_order,
    double *rho_out,
    double grad_out[3],
    double hess_out[9]);

/* Adapt a loaded 4C J^0 handle to the general density-source interface. source_out's pointers refer into density,
 * so the handle must outlive every use of the source. Each concurrent callback requires n_scratch doubles, as set
 * by this function. This enables density-only critical-point search through aim_search_critical_points_source. */
AIM_API int32_t aim_wfx_4c_density_as_source(
    const aim_wfx_4c_density *density,
    aim_density_source *source_out);

/* As aim_search_critical_points, for any density source */
AIM_API int32_t aim_search_critical_points_source(
    aim_ctx *ctx,
    const aim_density_source *source,
    const aim_cp_search_options *options,
    int32_t max_cps,
    aim_cp *cps_out,
    aim_cp_search_report *report);

/* options may be NULL. Returns AIM_OK, AIM_ERR_RANGE if truncated, else AIM_ERR_CONVERGE if the Poincare-Hopf
 * sum is not 1; in all three cases cps_out (up to max_cps points, in order of discovery) and report are filled.
 * Past the argument checks report is always written (zeroed first); on any other failure it holds no result, and
 * cps_out is not written. */
AIM_API int32_t aim_search_critical_points(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    const aim_cp_search_options *options,
    int32_t max_cps,
    aim_cp *cps_out,
    aim_cp_search_report *report);

/* Flat form for foreign-function callers: cps_out14[14 * max_cps] as aim_certify_cp_flat; report_out20 =
 * {status_flags, n_found, n_written, n, b, r, c, euler, n_degenerate, n_local_test_failed, rounds, n_new_last_round,
 *  n_seeds, n_unconverged, n_left_region, n_below_floor, rho_floor, box_lo_x, box_hi_x, box_face_rho_max} */
AIM_API int32_t aim_search_critical_points_flat(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    double rho_floor,
    double box_margin,
    int32_t max_rounds,
    int32_t max_cps,
    double *cps_out14,
    double *report_out20);

/* The regions of rho >= rho_floor as the listed bond points show them: two maxima at or above the floor share a region
 * when both rising paths from a listed bond point at or above the floor end on them, directly or through other maxima,
 * without falling below rho_floor at the points where it is tested: the density is sampled at the start, the middle and
 * the end of each step, so a zero of the density that lies between two samples is not detected. A path follows steepest
 * ascent for at most 4000 steps of at most 0.3 bohr and, where
 * that stalls on a saddle (as along a symmetry axis into a ring point), goes on along an ascending eigenvector, at most
 * eight times along one path; a maximum more than about 1200 bohr along a path, or beyond a ninth saddle, is therefore
 * not joined (in the search AIM_CPS_SEPARATE_REGIONS is set, and aim_cp_regions returns AIM_ERR_CONVERGE). Each maximum's capture ball (at most 0.01 bohr) is shrunk on
 * 26 sample directions and checked at three interior points of the capture segment to stay at or above rho_floor; a
 * narrower below-floor feature missing those samples is a limit. Separate regions mean that no listed bond point joins
 * them: the density may fall below the floor between them, as across a zero surface, a bond point may be missing from
 * the list, or a path may not reach its maximum.
 *   cps[n_cps]: critical points of this density as the search lists them (xyz, rho and type are read; coordinates must
 *     be finite, within 1e6 bohr of the origin, and at least 1e-4 bohr apart, and rho must be finite);
 *   region_out[n_cps]: for a maximum at or above the floor its region, numbered from 0 in the order of the first maximum
 *     of each; for a bond point at or above the floor whose paths both end on such maxima, their region; else -1;
 *   n_regions_out: the number of regions.
 * rho_floor <= 0 selects 1e-10; give the floor of the search. Returns AIM_OK; AIM_ERR_CONVERGE, with every output
 * written, when a path from a bond point at or above the floor ends on no listed maximum, so that regions may be counted
 * apart; or, with nothing written, AIM_ERR_ARG (NULL pointers, n_cps < 0, non-finite rho_floor or cps xyz/rho, a
 * coordinate beyond 1e6 bohr, or two cps closer than 1e-4 bohr), AIM_ERR_NOMEM (allocation failure), or
 * AIM_ERR_RANGE (a density or derivative evaluation is not finite). */
AIM_API int32_t aim_cp_regions(
    const aim_wfn *wfn,
    double rho_floor,
    int32_t n_cps,
    const aim_cp *cps,
    int32_t *region_out,
    int32_t *n_regions_out);

/* The search above with default options. Returns the number of points stored (<= max_cps), or a negative status;
 * counts_nbrc_out and euler_out cover all points found. It does not signal a Poincare-Hopf mismatch or truncation
 * through its return value, and discards every other report flag (density at the box, failed local tests, degenerate
 * zeros, still finding, separate regions): check *euler_out, or call aim_search_critical_points. This search costs one to two orders of
 * magnitude more CPU time than that of libaim 1.6.0. */
AIM_API int32_t aim_find_critical_points(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    int32_t max_cps,
    aim_cp *cps_out,
    int32_t *counts_nbrc_out,
    int32_t *euler_out);

/* -------------------------------------------------------------------------
 * The multipole approximate density
 *
 * A sum over the centers of the density's atomic pieces (Becke's partition of unity), each expanded about its center
 * in real solid harmonics S_lm = r^l Y_lm up to degree lmax, with cubic-spline radial functions of t = r^2 (the log of
 * the l = 0 function and the ratios to it for l > 0). Beyond the last node the log of the l = 0 function goes on
 * linearly, with the slope that the spline has there, and the ratios stay at their last values: the multipole approximate density is
 * continuous at the join, but its gradient and Hessian are not in general. It is built from the density itself, from
 * values of order 0 on shells about each center (a Gauss-Legendre by equally spaced rule of 2 (lmax + 2)^2 points on
 * each shell, exact for polynomials of degree 2 lmax + 3, at radii r_min q^i, q the radial ratio; the last radius is
 * no farther than the nearest face of the box that margin bohr beyond the centers makes, and the shells end where the
 * density of the shell has fallen below a trillionth of the floor), and is evaluated with analytic first and second
 * derivatives. Its cost does not depend on the size of the density's own basis, so it is a small fraction of the cost of
 * the density for a wavefunction of ordinary size, and it need not be one for a density that is cheap itself. It is an
 * approximation, wrong by an amount that the search estimates by sampling and does not bound. The construction splines
 * the log of the l = 0 function and the ratios to it, so it needs the density to be positive at every center: a
 * density that is zero or not positive at a center, and a box that does not reach twice the innermost radius of a
 * center, are refused with AIM_ERR_RANGE. The partition and the radial nodes are chosen by the library: for a
 * aim_wfn the partition uses the nuclear charges (Bragg-Slater radii) and the innermost radius
 * r_min = 0.02 / sqrt(2 alpha) of the tightest primitive on each center; for a density source neither is known, the
 * centers are treated alike and r_min is 1e-3 bohr. The harmonics are real and orthonormal, without the Condon-Shortley
 * phase.
 * ------------------------------------------------------------------------- */

typedef struct aim_multipole_approx_density_options {
    int32_t lmax;          /* highest degree of the harmonics, 0..8; <= 0 selects 0 */
    int32_t reserved;      /* set to 0 */
    double  rho_floor;     /* the radial profile of a center is not followed below this density; <= 0 selects 1e-10 */
    double  box_margin;    /* the profile of a center reaches the nearest face of the box this far (bohr) beyond the centers; <= 0 selects 12 */
    double  radial_ratio;  /* ratio of consecutive radial nodes, in (1, 4]; <= 0 selects 1.46 for lmax 0, 1.33 for 1 and 2, 1.21 above */
} aim_multipole_approx_density_options;

/* Build the multipole approximate density source or of a wavefunction's density (NULL options select the defaults). Returns
 * NULL with *status_out (may be NULL) AIM_ERR_ARG (a source that the exact search would refuse, or options out of
 * range), AIM_ERR_NOMEM, AIM_ERR_RANGE (a value of the density that is not finite, a density that is not positive at
 * a center, a box too small for a shell, or more nodes than 4000), or the status of a failing density callback (a
 * positive status as AIM_ERR_ARG, as the search gives it). The callback is called with order 0 only, concurrently,
 * each caller with its own scratch of n_scratch doubles. The result is the same for every backend and thread count.
 * Release it with aim_multipole_approx_density_destroy. */
AIM_API aim_multipole_approx_density *aim_multipole_approx_density_build_source(
    aim_ctx *ctx,
    const aim_density_source *source,
    const aim_multipole_approx_density_options *options,
    int32_t *status_out);

AIM_API aim_multipole_approx_density *aim_multipole_approx_density_build_wfn(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    const aim_multipole_approx_density_options *options,
    int32_t *status_out);

/* The multipole approximate density and its derivatives at n_pts points (deriv_order 0, 1 or 2: rho_out[n], grad_out[3 n], hess_out[9 n]
 * row-major; the arrays of the orders not asked for may be NULL). AIM_ERR_ARG for arguments out of range and for a
 * coordinate that is not finite; AIM_ERR_RANGE when a value is not finite (a point so far out that its squared
 * distance overflows), the outputs from that point on then being undefined. */
AIM_API int32_t aim_multipole_approx_density_eval(
    const aim_multipole_approx_density *approx_density,
    aim_int n_pts,
    const double *xyz,
    int32_t deriv_order,
    double *rho_out,
    double *grad_out,
    double *hess_out);

/* The multipole approximate density as a density source (for aim_search_critical_points_source or any other user of one); the multipole approximate density
 * must outlive it. */
AIM_API int32_t aim_multipole_approx_density_as_source(const aim_multipole_approx_density *approx_density, aim_density_source *source_out);

AIM_API void aim_multipole_approx_density_destroy(aim_multipole_approx_density *approx_density);

/* -------------------------------------------------------------------------
 * Multipole-approximate-density-seeded critical-point search (opt-in)
 *
 * The search builds the multipole approximate density (density values of order 0 on atom-centered shells), estimates its error from the
 * density and its gradient at points that the build did not use, searches the multipole approximate density for critical points with the
 * exact search's own multistart Newton (cheap: no density call), and refines each point it finds by Newton's method on
 * the density itself. It then runs the search of aim_search_critical_points_source on the density over the danger
 * zone alone, with the refined points as seeds. Every point it returns was reached by Newton's method on the density
 * and went through the sampled local test of the exact search, whose result it carries in local_test_passed: a point
 * that fails the test is listed and flagged, as in the exact search. No point comes from the multipole approximate density.
 *
 * The danger zone is the set of points where the multipole approximate density cannot rule out a zero of grad rho: |grad rho~| <= L ||hess
 * rho~||_F (Frobenius norm), and the larger of rho~ and its spherical part (the terms of degree 0) is at least
 * 1e-4 rho_floor. Where rho~ itself is not positive (the harmonics of degree 1 and up can take it through zero where
 * the density is small) the gradient test is not applied. L is a length, set for each decade of rho~ at 1.5 times the
 * largest value of |grad rho - grad rho~| / ||hess rho~||_F on the validation sample and at the refined points in that
 * decade and the decades beside it (a decade without a sample takes the nearest one that has). The validation sample is
 * the density and its gradient at the geometric means of neighboring radial nodes, in the directions of the angular
 * rule shifted by half a step, along the six coordinate half-axes and towards and away from each of the six nearest
 * other centers. A seed outside the zone does not start; the nuclei and the caller's extra seeds (and with them the
 * refined points) always do. The 41 x 41 mesh of each box face is evaluated only where the same screen is passed, so
 * box_face_rho_max and AIM_CPS_DENSITY_AT_BOX rest on those points. Where the sample shows the multipole approximate density to be poor,
 * the zone grows, and the saving is then only that of the screens. Where the sample does not reach, the zone cannot
 * grow: a feature of the density that no center expands (a narrow bump away from every center) is carried only by
 * the harmonics of the centers, and the sample may not see it. List every center of the density (for a wavefunction
 * the nuclei are the centers). tests/test_multipole_approx_density.c has a density with such a bump: the seeded search finds it only
 * when the center of the bump is listed.
 *
 * Checks. If the Poincare-Hopf sum of the points found is not 1 (AIM_MULTIPOLE_APPROX_DENSITY_FALLBACK_SUM), or a guaranteed pair
 * of the multipole approximate density has no counterpart among them (_PAIR), the full exact search runs and its result is returned, bit
 * for bit that of aim_search_critical_points_source (both checks look at every point found, whether or not max_cps
 * cuts the list that is returned). The calls of the failed attempt stay in the count. The attempt stops at the end of
 * its third round when its sum is not 1, where the exact search would go on to its last; when the pair check fails
 * the attempt has run to its end, and the fallback costs the exact search plus the whole attempt, which has come to
 * as many calls as the exact search itself (in the sweep of random models, case random of tests/test_multipole_approx_density.c, the
 * worst seeded search took about twice the calls of the exact one), and has no bound. So the cost of a seeded search
 * is not at most that of the exact one; the report gives the calls of each phase.
 *
 * What the multipole approximate density guarantees, and what it does not. If |rho - rho~| <= eps over the box, the stability theorem of
 * persistence diagrams (Cohen-Steiner, Edelsbrunner and Harer, 2007) gives every persistence pair of rho~ whose
 * persistence exceeds 2 eps a pair of rho whose critical values are within eps of its own. The persistence pairs of the
 * multipole approximate density are those of dimension 0 (a maximum, the bond point at which it joins a higher one) and dimension 2 (a ring
 * point, the cage or the outside it joins), found by following gradient paths from each bond and ring point; bond points
 * and ring points that only close and fill cycles (dimension 1) are counted in n_loops and not paired. eps is taken
 * for each pair in its own window, from the lowest density up to its higher critical value plus its persistence: where
 * the density and the multipole approximate density are both above the window they are not compared, so the cores do not enter. A guaranteed
 * pair is matched when both its points have a counterpart among the points found: the same type, a density within
 * 2 eps of the multipole approximate density's value there, and a position within 0.5 bohr of the point or of the point its refinement
 * reached. The theorem controls critical values and not positions; the position is a further condition of this
 * library, which a pair whose points the refinement carried farther away fails, and the search then falls back (safe,
 * and costly). eps and L are estimates from a sample, not bounds: the stability theorem and the zone argument give a
 * guarantee only to the extent that the sample shows the true errors, and the search of the zone is a sampled
 * multistart like every other. The pairs are those of the critical points that the multipole approximate density's own sampled search
 * listed; the theorem presumes that list complete, and multipole_approx_consistent only says that it is not obviously
 * incomplete. A pair of the density below 2 eps need not be in the multipole approximate density: the zone search is what looks for it.
 * Nothing here proves completeness. The result is the same for every backend and thread count.
 * ------------------------------------------------------------------------- */
enum aim_multipole_approx_density_fallback {
    AIM_MULTIPOLE_APPROX_DENSITY_FALLBACK_NONE  = 0,
    AIM_MULTIPOLE_APPROX_DENSITY_FALLBACK_BUILD = 1, /* the multipole approximate density could not be built (centers closer than 1e-8 bohr, a density that is not positive at a center, a box too small) or its own search failed */
    AIM_MULTIPOLE_APPROX_DENSITY_FALLBACK_SUM   = 2, /* the Poincare-Hopf sum of the points found was not 1 */
    AIM_MULTIPOLE_APPROX_DENSITY_FALLBACK_PAIR  = 3  /* a guaranteed pair of the multipole approximate density had no counterpart among the points found */
};

typedef struct aim_multipole_approx_density_report {
    int32_t used;                 /* 1: the points returned come from the seeded search; 0: from the exact search alone (no
                                   * multipole approximate density asked for, the multipole approximate density could not be built, or the fallback ran, in which case
                                   * the points of the failed attempt are discarded, whether or not they equal the exact
                                   * search's: fallback_reason says which check failed) */
    int32_t lmax;                 /* degree of the multipole approximate density (0 when none was built) */
    int32_t fallback;             /* 1: the full exact search ran as the fallback, for the reason in fallback_reason */
    int32_t fallback_reason;      /* enum aim_multipole_approx_density_fallback */
    int32_t n_candidates;         /* critical points of the multipole approximate density, at or above the floor, in the box */
    int32_t n_candidates_refined; /* of them, those that Newton's method on the density took to a critical point */
    int32_t n_pairs;              /* persistence pairs of the multipole approximate density, dimensions 0 and 2 */
    int32_t n_pairs_guaranteed;   /* of them, those of persistence above twice their window error: 0 unless multipole_approx_consistent */
    int32_t n_pairs_matched;      /* of those, the pairs of which both points have a counterpart among the points found */
    int32_t n_loops;              /* bond points of the multipole approximate density that join no two components, so close a cycle (dimension 1) */
    int32_t n_zone_found;         /* points found that are not a refined candidate: the search of the zone found them */
    int32_t multipole_approx_consistent;   /* 1: the multipole approximate density's own sum n - b + r - c is 1, nothing degenerate, every path ended on a
                                   * point of its list, and as many bond points as ring points close cycles */
    int64_t n_eval_build;         /* values of the density (order 0) used to build the multipole approximate density */
    int64_t n_eval_validation;    /* values, gradients and Hessians (order 2) used to estimate its error */
    int64_t n_eval_refine;        /* density calls of the Newton refinement of the candidates */
    int64_t n_eval_zone;          /* density calls of the search of the danger zone, with the local tests */
    int64_t n_eval_fallback;      /* density calls of the full exact search, when it ran (alone or as the fallback) */
    int64_t n_eval_total;         /* the sum of the five: every call of the density callback that was made, one that failed
                                   * included (the near-nuclear seeds of a wavefunction's exact search, at most 121 calls
                                   * per atom, are not in it) */
    int64_t n_seeds_refused;      /* seeds that the zone kept from starting */
    int64_t n_face_points_refused;/* box-face mesh points at which the density was not evaluated */
    double  error_rho;            /* sampled sup |rho - rho~| where either is >= 1e-4 rho_floor */
    double  error_grad;           /* sampled sup |grad rho - grad rho~| in the same region */
    double  error_length;         /* sampled sup |grad rho - grad rho~| / ||hess rho~||_F there, in bohr */
    double  zone_length;          /* 1.5 times the larger of error_length and the same at the refined points: the largest
                                   * L of the zone */
    double  max_point_gradient;   /* the largest |grad rho~| at a refined point (the multipole approximate density's own gradient error there) */
    double  min_pair_persistence; /* the least persistence among the guaranteed pairs (0 if none) */
} aim_multipole_approx_density_report;

/* As aim_search_critical_points_source and aim_search_critical_points, with the multipole approximate density of approx_options (NULL:
 * no multipole approximate density, the exact search alone, and approx_report, if given, says so and counts its density calls). The
 * floor and the box margin of options are those of the multipole approximate density too (those of approx_options are for
 * aim_multipole_approx_density_build_source and _wfn alone). report and the return value are those of the search that produced the
 * points: AIM_OK, AIM_ERR_RANGE for a list cut off at max_cps, AIM_ERR_CONVERGE for a Poincare-Hopf sum other
 * than 1 (which first sends the search to the fallback), or the status of a failing callback with the report of a
 * failed source. The points are in the order that search found them, which is not the order of the exact search. The
 * density callback is called with order 0 (the build) and 2, concurrently, each caller with its own scratch. */
AIM_API int32_t aim_search_critical_points_multipole_approx_density_source(
    aim_ctx *ctx,
    const aim_density_source *source,
    const aim_cp_search_options *options,
    const aim_multipole_approx_density_options *approx_options,
    int32_t max_cps,
    aim_cp *cps_out,
    aim_cp_search_report *report,
    aim_multipole_approx_density_report *approx_report);

AIM_API int32_t aim_search_critical_points_multipole_approx_density(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    const aim_cp_search_options *options,
    const aim_multipole_approx_density_options *approx_options,
    int32_t max_cps,
    aim_cp *cps_out,
    aim_cp_search_report *report,
    aim_multipole_approx_density_report *approx_report);

/* Evaluate one center's Becke-partitioned solid-harmonic piece of a multipole approximate density. */
AIM_API int32_t aim_multipole_approx_density_eval_center(
    const aim_multipole_approx_density *approx_density,
    int32_t center_idx,
    aim_int n_pts,
    const double *xyz,
    int32_t deriv_order,
    double *rho_out,
    double *grad_out,
    double *hess_out);

/* Superlevel persistence merge tree mapping shallow field-induced ripples back to surviving
 * superbasin maximum attractors along bond paths (and recording loop bond/ring cycles). */
typedef struct aim_persistence_peak {
    int32_t cp_index;
    int32_t parent_peak;
    int32_t saddle_cp_index;
    int32_t superbasin_maximum_peak;
    int32_t nearest_atom;
    int32_t is_superbasin_maximum;
    double  xyz[3];
    double  rho;
    double  persistence;
} aim_persistence_peak;

typedef struct aim_persistence_report {
    int32_t n_peaks;
    int32_t n_superbasin_maxima;
    int32_t n_folded_ripples;
    int32_t n_loop_bonds;
    int32_t n_loop_rings;
    int32_t graph_consistent;
    double  persistence_tol;
    double  atom_capture_bohr;
} aim_persistence_report;

AIM_API int32_t aim_persistence_superbasins(
    aim_ctx *ctx,
    const aim_density_source *source,
    const aim_multipole_approx_density *approx_density,
    const aim_multipole_approx_density_options *approx_options,
    const aim_cp_search_options *cp_options,
    int32_t n_cps,
    const aim_cp *cps,
    double persistence_tol,
    double atom_capture_bohr,
    int32_t max_peaks,
    aim_persistence_peak *peaks_out,
    aim_persistence_report *report_out);

AIM_API int32_t aim_persistence_superbasins_wfn(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    const aim_multipole_approx_density_options *approx_options,
    const aim_cp_search_options *cp_options,
    double persistence_tol,
    double atom_capture_bohr,
    int32_t max_peaks,
    aim_persistence_peak *peaks_out,
    aim_persistence_report *report_out);

AIM_API int32_t aim_trace_bond_path(
    const aim_wfn *wfn,
    const double *bcp_xyz,
    int32_t direction_sign,
    double step_bohr,
    int32_t max_steps,
    double *path_xyz_out,
    int32_t *termi_atom_out);

/* Inertia of a symmetric n x n matrix (n <= 4) after a diagonal congruence that equilibrates it, which preserves
 * the inertia; with error bounds the decision follows a change of the units of any coordinate, without them it can
 * still depend on those units. inertia_out4 = {n_pos, n_neg, n_zero, n_undetermined}; n_zero counts rows that are exactly zero. Returns AIM_OK when n_undetermined is 0, else
 * AIM_ERR_CONVERGE with the output filled.
 * err_rowmajor (n x n, >= 0) bounds the error of each entry: a sign is decided only where the equilibrated
 * eigenvalue exceeds the norm of the equilibrated error (tol is not used). With err_rowmajor NULL there is no such
 * bound: eigenvalues within tol (<= 0 selects 1e-10) of zero, relative to the largest equilibrated one, are
 * undetermined, as are rows no larger than 64 machine epsilons of the largest entry. That is a heuristic: noise above
 * that level in an otherwise null direction is taken for curvature. */
AIM_API int32_t aim_symmetric_inertia(
    int32_t n,
    const double *a_rowmajor,
    const double *err_rowmajor,
    double tol,
    int32_t *inertia_out4);

/* aim_symmetric_inertia of a 4 x 4 matrix without error bounds: rank_sig_out = {n_pos + n_neg, n_pos - n_neg}.
 * Returns AIM_ERR_CONVERGE, with rank_sig_out filled from the decided eigenvalues, when any is undetermined. */
AIM_API int32_t aim_spacetime_sylvester_4d(
    const double *hess4x4_rowmajor,
    double eig_tol,
    int32_t *rank_sig_out);

/* 4D Spacetime Critical Points (grad4 rho = (d_t rho, grad rho) = 0, 4x4 Hessian H_(4),
 * and continuity residual d_t rho + div j = 0) over a multi-frame trajectory. */
enum aim_spacetime_cp_type {
    AIM_STCP_DEGENERATE = 0,
    AIM_STCP_MAXIMUM    = 1, /* rank=4, sig=-4 (4 negative eigenvalues) */
    AIM_STCP_SADDLE_1   = 2, /* rank=4, sig=-2 (3 neg, 1 pos) */
    AIM_STCP_SADDLE_2   = 3, /* rank=4, sig= 0 (2 neg, 2 pos) */
    AIM_STCP_SADDLE_3   = 4, /* rank=4, sig=+2 (1 neg, 3 pos) */
    AIM_STCP_MINIMUM    = 5  /* rank=4, sig=+4 (4 positive eigenvalues) */
};

typedef struct aim_spacetime_cp {
    double  tx[4];               /* {t_au, x_bohr, y_bohr, z_bohr} */
    double  rho;
    double  grad4[4];            /* {d_rho_dt, gx, gy, gz} */
    double  hess4[16];           /* row-major 4x4 Hessian H_(4) */
    double  eig4[4];             /* ascending eigenvalues of H_(4) */
    double  current3[3];         /* probability current j at (t, x) */
    double  div_current;         /* nabla . j at (t, x) */
    double  continuity_residual; /* grad4[0] + div_current */
    int32_t rank;
    int32_t signature;
    int32_t type;                /* enum aim_spacetime_cp_type */
} aim_spacetime_cp;

typedef struct aim_spacetime_options {
    double  rho_floor;
    double  grad4_tol;
    double  step_tol;
    double  eig_tol;
    double  dup_tol;
    double  box_margin;
    int32_t max_newton;
    int32_t n_time_substeps;
} aim_spacetime_options;

AIM_API int32_t aim_spacetime_eval_frames(
    aim_ctx *ctx,
    int32_t n_frames,
    const aim_wfn * const *frames,
    const double *times_au,
    const double tx[4],
    double eig_tol,
    aim_spacetime_cp *out);

AIM_API int32_t aim_search_spacetime_critical_points(
    aim_ctx *ctx,
    int32_t n_frames,
    const aim_wfn * const *frames,
    const double *times_au,
    const aim_spacetime_options *options,
    int32_t max_cps,
    aim_spacetime_cp *cps_out,
    int32_t *n_found_out);

AIM_API int32_t aim_spacetime_eval_4c_frames(
    aim_ctx *ctx,
    int32_t n_frames,
    const aim_wfx_4c_density * const *frames,
    const double *times_au,
    const double tx[4],
    double eig_tol,
    aim_spacetime_cp *out);

AIM_API int32_t aim_search_spacetime_4c_critical_points(
    aim_ctx *ctx,
    int32_t n_frames,
    const aim_wfx_4c_density * const *frames,
    const double *times_au,
    const aim_spacetime_options *options,
    int32_t max_cps,
    aim_spacetime_cp *cps_out,
    int32_t *n_found_out);

#ifdef __cplusplus
}
#endif

#endif /* AIM_TOPOLOGY_H */

/* ==================== END include/aim/topology.h ==================== */

/* ==================== BEGIN include/aim/basin.h ==================== */
/*
 * aim/basin.h — Adaptive ray/BK-flow basin integrators, Zero-ODE IAS & 3D/4c IQA
 *
 * Part of the libaim public API (umbrella header: aim.h).
 * SPDX-License-Identifier: MIT
 */

#ifndef AIM_BASIN_H
#define AIM_BASIN_H


#ifdef __cplusplus
extern "C" {
#endif

/* One ray of the basin of a listed attractor of a density source (for the four-component J^0 field, the source of
 * aim_wfx_4c_density_as_source), integrated per steradian from the attractor target: out11 = {N, dx, dy, dz, volume,
 * NaN, NaN, NaN, radial error of N, NaN, NaN}. The source gives the density only, so G, K and V_IQA, which need a
 * wavefunction, are NaN. The attractors are the points that the caller lists (usually the nuclei or the maxima of
 * aim_search_critical_points_source), n_attractors of them, xyz in bohr; each is given a capture radius of 0.12 of the
 * distance to the nearest other one, between 0.008 and 0.04 bohr. A context with a guide
 * (aim_ctx_set_basin_guide) uses it for this call; ctx may be NULL. AIM_ERR_ARG for invalid arguments and a source
 * that fails. The ray is one of the rays of aim_integrate_atom_adaptive_flat's cubature, with the same ascents and
 * tolerances. */
AIM_API int32_t aim_ray_basin_source(
    aim_ctx *ctx,
    const aim_density_source *source,
    int32_t n_attractors,
    const double *attractor_xyz,
    int32_t target,
    const double *dir3,
    double tol_N,
    double *out11);

/* -------------------------------------------------------------------------
 * 7. Analytical Boys-Hermite / McMurchie-Davidson 3D Punctured-Maxwell Fields
 * ------------------------------------------------------------------------- */
/* Returns AIM_OK; AIM_ERR_ARG, with nothing written, for a NULL wfn, n_pts below 0 or NULL xyz_pts with points to
 * evaluate; AIM_ERR_UNSUPPORTED when u_iqa_A_out is asked of a handle whose pair density is unavailable;
 * AIM_ERR_NOMEM when a worker could not allocate its scratch, or when the n_pts bytes that record this could not be
 * had: the outputs of the points of a worker that failed are then not written, and the others are. */
AIM_API int32_t aim_eval_maxwell_fields_batch(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    aim_int n_pts,
    const double *xyz_pts,
    int32_t punctured_atom_A,
    double *phi_tot_out,
    double *E_tot_out,
    double *phi_e_out,
    double *E_e_out,
    double *u_iqa_A_out);

/* -------------------------------------------------------------------------
 * 8. Symmetry-Projected & C1 Zero-Flux Basin + 3D Punctured-Maxwell IQA
 * ------------------------------------------------------------------------- */
/* The whole-molecule entry points of this section (aim_integrate_basins, _sym, _flat, _tol, _zero_ode and
 * _zero_ode_flat) partition space among one attractor per nucleus. They return AIM_ERR_CONVERGE, with every output
 * written as for AIM_OK, when some basin is not converged (aim_basin_report.converged = 0): its angular tolerance
 * was not met, or some ascent ended on a density maximum of 1e-8 or more that belongs to no nucleus (a non-nuclear
 * attractor, or a maximum in the tail of a Gaussian basis; the electrons of its basin are then shared among the nuclei
 * on no topological ground: a point whose ascent ends there goes to the atom whose attractor (its density
 * maximum, which for hydrogen lies off the nucleus) is nearest to that point, on every call path), or the capture
 * ball of some nucleus or ghost centre cannot be verified (as at a
 * counterpoise ghost atom without a density maximum; aim_integrate_atom_adaptive then reports converged = 0 on every
 * atom, also where its population is not affected). aim_integrate_density_basins gives each such non-nuclear maximum that the critical-point search lists
 * its own basin.
 *
 * The legacy atom-grid path remains C1. AIM_SYM_MAXIMAL integrates every atom there, as AIM_SYM_C1 does, with the
 * same numbers; n_unique_computed_out is the number of atoms, and unfold_full_orbit has no effect because nothing is
 * copied. The BK `_flow_sym` entry point has its own strict exact coefficient-level certificate. */
AIM_API int32_t aim_integrate_basins_sym(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    int32_t n_theta,
    int32_t n_phi,
    int32_t n_rad,
    int32_t compute_iqa,
    int32_t sym_mode,          /* AIM_SYM_MAXIMAL or AIM_SYM_C1; the same in 1.7.1 */
    int32_t unfold_full_orbit, /* no effect in 1.7.1: every atom is integrated and written */
    aim_atom_result *atoms_out,
    int32_t *n_unique_computed_out,
    double *delta_pair_out,
    double *summary_out);

AIM_API int32_t aim_integrate_basins(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    int32_t n_theta,
    int32_t n_phi,
    int32_t n_rad,
    int32_t compute_iqa,
    aim_atom_result *atoms_out,
    double *delta_pair_out,
    double *summary_out);

AIM_API int32_t aim_integrate_basins_flat(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    int32_t n_theta,
    int32_t n_phi,
    int32_t n_rad,
    int32_t compute_iqa,
    double *atoms_flat_out,
    double *summary_out4);

/* Radial quadrature report of one basin. The estimates cover the radial rule only; the angular estimate is in
 * aim_basin_report. There is no converged member: aim_integrate_basins_tol says it by AIM_ERR_CONVERGE. */
typedef struct aim_basin_error {
    double  radial_error_N;       /* electrons: sum of |Kronrod - Gauss| over accepted panels */
    double  radial_error_L;       /* hartree, for int (K - G) */
    int64_t n_points;
    int32_t n_unconverged_panels; /* panels accepted at the bisection limit */
} aim_basin_error;

/* Achieved errors of one basin integrated adaptively in angle and radius. The estimates are differences between
 * successive rules and exclude surface-position uncertainty. The ray is sampled every 0.3 bohr to 8 bohr, then
 * every 30 percent of r (finer near atoms more than 6 bohr from the origin). Additional ascents probe changes
 * between foreign owners, dips in the smallest |grad ln rho| on an ascent, and transverse gradient reversals.
 * The reversal test also uses the projection toward the nearest competing attractor off the ray. Points on either
 * side of every change of owner are confirmed by ascent with a lateral tolerance of 3e-9 bohr per step. If the
 * list of 2048 probes fills, some crossings can retain coarser owners and the ray is counted in
 * n_unconverged_panels with converged 0. A segment or gap between probes can still be missed, and so can a
 * change of surfaces narrower than the meridian scan and the quadrature nodes. Further limits:
 *  - Radial panels accepted at the bisection limit are counted in n_unconverged_panels; converged = 1 then still says
 *    that the summed radial estimates meet tol_N (with compute_iqa tol_E) and, for int (K - G), 20 times
 *    min(tol_N, 1e-5) hartree (20 tol_L in aim_integrate_basins_tol). The angular rule holds its own estimate for
 *    L = K - G to the same bound. The volume has no error control and converges more slowly than the population.
 *  - A single ray near tangency to an interatomic surface has been seen wrong by up to 4e-4 electron per steradian.
 *  - A missing attractor is detected only where a sampled ascent ends on it, on a maximum of density 1e-8 or more
 *    that is no listed attractor. A listed point is checked to be a maximum (below).
 *  - An incomplete attractor list can cost about ten times the complete one before it reports converged = 0, and a
 *    very extended system (a chain of 290 bohr) can run out of ray probes and report converged = 0. */
typedef struct aim_basin_report {
    double  radial_error_N;
    double  radial_error_L;
    double  radial_error_E;       /* hartree, for G + V_IQA; 0 without compute_iqa */
    double  angular_error_N;      /* electrons */
    double  angular_error_E;      /* hartree */
    int64_t n_rays;
    int64_t n_points;
    int32_t n_unconverged_panels; /* includes rays with more than 16 segments and rays left unresolved */
    int32_t converged;            /* 1: the angular and radial estimates met tol_N, the bound on int (K - G) above (and
                                   * tol_E) within max_rays, no ray was left unresolved (an ascent that could not be
                                   * followed to a listed attractor or that ended on a maximum of density 1e-8 or more
                                   * that is not listed, more than 16 segments, more than 24 changes of surfaces on a
                                   * meridian, or probes exhausted), and every listed attractor and capture ball was
                                   * verified (below) */
} aim_basin_report;

/* An ascent that comes within a capture radius of a maximum, 0.12 of the distance to the nearest other one within
 * 0.008 to 0.04 bohr, is taken to be in its basin. Each listed attractor must be a maximum: Newton iteration from it
 * has to reach a point of negative definite Hessian of ln rho within half the radius, and two entries must not reach
 * the same one. Each ball is checked by ascents from sample points on its sphere (among them along the principal axes
 * of the maximum, where critical points born from it lie) and reduced where one of them belongs elsewhere (a saddle
 * inside the ball, as just after a pitchfork). report.converged is 0 for every basin of the call when any entry or
 * ball cannot be verified, as happens at a counterpoise ghost atom or a proton inside the density of a heavy
 * neighbor. aim_integrate_density_basins_ray also keeps each radius below a tenth of the distance to the nearest
 * listed saddle or minimum. The checks are sampled, not a proof.
 *
 * An ascent that the unit-speed rule cannot finish (beside a nearly degenerate pair of critical points, where the
 * density is almost flat along one axis) is carried on by exponential steps of the linearized gradient field, whose
 * lateral tolerance is 3e-7 bohr at the finest.
 *
 * Where two nuclei of positive charge, or two listed attractors, are closer than 1 bohr, the lengths built into the
 * integrator (capture radii, probe steps, ascent steps) are taken in units of that distance.
 *
 * Legacy ray cubature: every segment of every ray from the nucleus that ascends to it. With compute_iqa ownership is followed
 * to 1e4 bohr and a ray still inside there runs to infinity; without it a ray still inside ends once it has left
 * every nucleus by 4 bohr and the density is negligible. The directions are
 * (theta, phi) about a pole towards a neighbouring atom. Each meridian is split at the polar angles where the set of
 * interatomic surfaces met by the ray changes (the ray integral has a square-root onset there) and integrated with
 * adaptive Gauss-Kronrod 7/15 panels; the meridians are integrated over phi with the same rule, adaptively, until
 * the angular estimates meet tol_N electrons and, with compute_iqa, tol_E hartree, or max_rays is reached (0: first
 * mesh only). The angular estimate is the difference |Kronrod - Gauss| in phi plus that of the meridians. n_theta
 * sizes the meridian scan (one interval per 4 points, 8 to 64) and n_phi the first mesh in phi (one sector per 32
 * points, at least 2). Atomic IQA energies cover all of space exactly once: the ascent follows grad ln(rho), which
 * remains defined where rho underflows. aim_integrate_basins and the explicit *_ray entries use the same rule with tol_N = 5e-5, tol_E = 3e-3
 * and max_rays = 400000 per atom.
 *
 * max_rays limits refinement only: the first mesh is always evaluated in full, and it grows as tol_N falls (a call
 * with max_rays = 1 can take thousands of rays). n_theta and n_phi must be moderate; values near INT32_MAX overflow.
 * AIM_OK does not mean converged: this call and aim_integrate_attractor_basin_ray return AIM_OK with
 * report_out->converged = 0, and say nothing when report_out is NULL. */
AIM_API int32_t aim_integrate_atom_adaptive(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    int32_t atom,
    int32_t n_theta,
    int32_t n_phi,
    double tol_N,
    double tol_E,
    int64_t max_rays,
    int32_t compute_iqa,
    aim_atom_result *atom_out,
    aim_basin_report *report_out /* may be NULL */);

/* BK single-basin convenience call. attractor_xyz must list every density maximum and target selects one by its
 * coordinate, including non-nuclear maxima. The implementation searches the complete critical-point list and
 * integrates all listed basins before returning the requested result. Legacy angular-grid arguments remain for source
 * compatibility; see aim_integrate_density_basins. Unavailable fields in atom_out and report_out are NaN. */
AIM_API int32_t aim_integrate_attractor_basin(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    int32_t n_attractors,
    const double *attractor_xyz,
    int32_t target,
    int32_t n_theta,
    int32_t n_phi,
    double tol_N,
    int64_t max_rays,
    aim_atom_result *atom_out,
    aim_basin_report *report_out /* may be NULL */);

/* The previous steepest-ascent ray cubature on one listed maximum, as aim_integrate_atom_adaptive without IQA, for
 * the basin of attractor target in a list of the maxima of the density given by the caller (from a critical-point
 * search): attractor_xyz[3 n_attractors]. The maxima need not belong to nuclei. The list must hold them all: an
 * ascent that reaches none is assigned to the nearest one; when it ends on a maximum of density 1e-8 or more that is
 * not listed, the report has converged = 0. This includes maxima in the tail of a Gaussian basis, which the
 * one-attractor-per-nucleus entry points give to the nearest atom. Maxima of lower density are not reported. A listed
 * point that is no maximum gives converged = 0 for every basin. The attractors must be finite, within 1e6 bohr of the
 * origin and 1e-4 bohr apart. An attractor within 0.3 bohr of a nucleus whose basin holds that nucleus counts as that
 * atom's (its rays start on the nucleus and atom_out carries its charge); otherwise atom_out->nuclear_charge is 0 and
 * the rays start on the attractor. atom_out->atom_index is target. */
AIM_API int32_t aim_integrate_attractor_basin_ray(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    int32_t n_attractors,
    const double *attractor_xyz,
    int32_t target,
    int32_t n_theta,
    int32_t n_phi,
    double tol_N,
    int64_t max_rays,
    aim_atom_result *atom_out,
    aim_basin_report *report_out /* may be NULL */);

/* Flat form of aim_integrate_attractor_basin; atom_out14 and report_out9 as aim_integrate_atom_adaptive_flat */
AIM_API int32_t aim_integrate_attractor_basin_flat(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    int32_t n_attractors,
    const double *attractor_xyz,
    int32_t target,
    int32_t n_theta,
    int32_t n_phi,
    double tol_N,
    int64_t max_rays,
    double *atom_out14,
    double *report_out9);

/* Flat form of the explicit legacy ray entry point. The default
 * aim_integrate_attractor_basin_flat uses Biegler–König natural flow. */
AIM_API int32_t aim_integrate_attractor_basin_ray_flat(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    int32_t n_attractors,
    const double *attractor_xyz,
    int32_t target,
    int32_t n_theta,
    int32_t n_phi,
    double tol_N,
    int64_t max_rays,
    double *atom_out14,
    double *report_out9);

/* -------------------------------------------------------------------------
 * Default whole-molecule integration of all listed density basins
 *
 * aim_integrate_density_basins now uses the Biegler–König natural-flow
 * coordinates: each listed (3,-3) maximum has an inner beta sphere, a radial
 * core integral, and outward reverse-gradient trajectories with an evolved
 * flow Jacobian. It returns one result per listed maximum, including
 * non-nuclear attractors. The critical-point search and launch-sphere checks
 * remain sampled diagnostics, and the embedded angular errors are estimates,
 * not certificates of coverage or basin ownership. No closure correction is
 * applied. If a basin flow fails while the critical-point search has a valid
 * Euler count, the default wrapper retries the molecule with the compatibility
 * ray cubature and sets AIM_DBAS_FLOW_FALLBACK; the explicit _flow API never
 * falls back. After a fallback, each basin the flow integrated to convergence is compared with
 * its ray result: populations more than 2 tol_N apart cannot both be right, so that basin is reported unconverged and
 * the call returns AIM_ERR_CONVERGE, with the results written. Near saddles very close to a maximum, as just after
 * a bifurcation, both methods have been seen to report converged populations wrong by more than 10%; the explicit
 * _ray and _flow entry points and aim_integrate_atom_adaptive have no such cross-check. Fields not computed by the selected path in aim_atom_result
 * and aim_basin_report are NaN.
 *
 * The previous steepest-ascent ray cubature remains available explicitly as
 * aim_integrate_density_basins_ray. n_theta and n_phi are retained in the
 * default function signature for source compatibility. tol_N is the absolute
 * population tolerance and also controls the scaled errors of the other five
 * integrals. max_rays sets an approximate flow-ray refinement budget; zero
 * selects the initial angular mesh only. Use the _flow entry point below for
 * direct control of the cutoff, trajectory tolerance, radial/angular error
 * budget, and patch count.
 * ------------------------------------------------------------------------- */
enum aim_density_basins_flag {
    AIM_DBAS_PH_MISMATCH               = 1,  /* the search's n - b + r - c != 1: points are missing */
    AIM_DBAS_NUCLEUS_WITHOUT_ATTRACTOR = 2,  /* a nucleus of positive charge has no listed maximum within 0.3 bohr */
    AIM_DBAS_NUCLEUS_WITH_SEVERAL      = 4,  /* a nucleus has more than one listed maximum within 0.3 bohr */
    AIM_DBAS_NO_ROOM                   = 8,  /* more maxima than max_basins */
    AIM_DBAS_UNCONVERGED_BASIN         = 16, /* some basin misses its requested numerical tolerance */
    AIM_DBAS_FLOW_FALLBACK              = 32  /* BK did not converge; ray fallback supplied output; informational on success */
};

typedef struct aim_density_basins_report {
    int32_t status_flags;               /* OR of enum aim_density_basins_flag */
    int32_t n_attractors;               /* maxima listed by the search */
    int32_t n_nuclear;                  /* of those, within 0.3 bohr of a nucleus */
    int32_t n_non_nuclear;
    int32_t n_basins;                   /* results written to basins_out: n_attractors, or 0 on refusal */
    int32_t n_nuclei_without_attractor;
    int32_t n_nuclei_with_several;
    int32_t n_unconverged_basins;
    double  sum_N;                      /* over the basins written */
    double  n_electrons;                /* aim_wfn_nelec */
    double  closure_residual;           /* sum_N - n_electrons, as computed (0 when n_basins is 0) */
    double  sum_L;
    double  max_abs_L;
    aim_cp_search_report search;      /* of the critical-point search */
} aim_density_basins_report;

/* Per-basin Biegler–König natural-flow result. The natural atom is the same
 * density-gradient basin used by the other AIM integrators; beta_radius is
 * the inner sphere from which the flow coordinates cover its exterior. Radial
 * beta-core quadrature and angular patches adapt independently; non-nuclear
 * basins start with a finer polar partition. The reported error components
 * are embedded estimates over completed streams, not certified bounds on
 * missed launch regions, angular destination changes, trajectory error, or
 * density-cutoff tails. A one-centre s-only density may use its exact spherical
 * symmetry to evaluate one streamline; its angular estimate is then zero by
 * symmetry, and its dipole about the nuclear centre is zero. When streams fail,
 * estimates omit those streams and `n_failed_streams` must be checked. */
typedef struct aim_basin_flow_result {
    int32_t attractor_index;
    int32_t atom_index;                  /* -1 for a non-nuclear attractor */
    int32_t status;                      /* AIM_OK or a basin integration status */
    int32_t converged;                   /* all streams complete and combined scaled radial/angular estimates <= tolerance */
    int32_t launch_samples_passed;       /* sampled outward-gradient and density checks on the beta sphere */
    int32_t n_failed_streams;
    double  nuclear_charge;              /* 0 for a non-nuclear basin */
    double  attractor_xyz[3];
    double  moment_origin_xyz[3];
    double  beta_radius;
    double  N;
    double  q;                            /* nuclear_charge - N */
    double  dipole[3];                    /* -int (r - moment_origin) rho dV */
    double  G;
    double  K;
    double  L;                            /* raw K - G */
    double  estimated_error[6];          /* combined absolute radial-plus-angular estimates: N, dipole x/y/z, G, K */
    double  estimated_angular_error[6];  /* sum of absolute embedded angular-rule differences */
    double  estimated_radial_error[6];   /* angularly integrated absolute GK15/G7 radial differences */
    double  minimum_launch_outward;       /* minimum sampled v.n at the launch sphere */
    double  maximum_flow_parameter;
    int64_t n_streams;
    int64_t n_flow_steps;
    int32_t n_angular_patches;         /* one reduced patch for an exact spherical-density calculation */
} aim_basin_flow_result;

typedef struct aim_basin_flow_options {
    double  density_cutoff;               /* <= 0 selects 1e-12 a.u. */
    double  flow_step_tolerance;           /* <= 0 selects 2e-8 */
    double  population_tolerance;          /* <= 0 selects 5e-5; combined radial/angular target, absolute for N and scaled otherwise */
    int32_t max_angular_patches;           /* <= 0 selects 1024; range 32..4096; a non-nuclear basin needs at least 256 */
    int32_t max_radial_panels;             /* <= 0 selects 1024; range 7..8192; exhausting this budget reports unconverged */
} aim_basin_flow_options;

/* Results are ordered nuclear basins first in atom order, followed by non-nuclear maxima in search order. The legacy
 * angular-grid arguments are ignored by the BK path; the remaining budget and tolerance semantics are documented
 * above. The flow calculation writes raw results even on AIM_ERR_CONVERGE. */
AIM_API int32_t aim_integrate_density_basins(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    const aim_cp_search_options *options,
    int32_t n_theta,
    int32_t n_phi,
    double tol_N,
    int64_t max_rays,
    int32_t max_basins,
    aim_atom_result *basins_out,       /* [max_basins] */
    aim_basin_report *reports_out,     /* [max_basins], may be NULL */
    aim_density_basins_report *report);

/* Compatibility entry point for the previous steepest-ascent ray cubature. New whole-molecule calculations should
 * use aim_integrate_density_basins or aim_integrate_density_basins_flow. Its angular-grid and ray-budget controls
 * retain their historical meanings. */
AIM_API int32_t aim_integrate_density_basins_ray(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    const aim_cp_search_options *options,
    int32_t n_theta,
    int32_t n_phi,
    double tol_N,
    int64_t max_rays,
    int32_t max_basins,
    aim_atom_result *basins_out,
    aim_basin_report *reports_out,
    aim_density_basins_report *report);

/* Integrate every listed (3,-3) maximum with Biegler–König natural-flow
 * coordinates. Critical points are searched internally, ordered nuclear
 * basins first and non-nuclear basins second, and beta launch spheres are
 * chosen from the nearest listed stationary points and other attractors.
 * Output arrays contain raw, unforced values even when the function returns
 * AIM_ERR_CONVERGE. The launch check and angular error estimate are sampled
 * numerical diagnostics; neither certifies topology completeness or absence
 * of unresolved angular destination changes. No population closure correction
 * is applied. */
AIM_API int32_t aim_integrate_density_basins_flow(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    const aim_cp_search_options *cp_options,
    const aim_basin_flow_options *flow_options,
    int32_t max_basins,
    aim_basin_flow_result *basins_out,   /* [max_basins] */
    aim_density_basins_report *report);

/* Biegler-Koenig natural-flow integration on an arbitrary aim_density_source
 * (e.g. four-component J^0 or two-component spinor densities). Density,
 * dipole, and volume are integrated; kinetic/energy fields (G, K) are NaN
 * unless a kinetic callback is supplied. */
AIM_API int32_t aim_integrate_density_basins_flow_source(
    aim_ctx *ctx,
    const aim_density_source *source,
    const aim_cp_search_options *cp_options,
    const aim_basin_flow_options *flow_options,
    int32_t max_basins,
    aim_basin_flow_result *basins_out,   /* [max_basins] */
    aim_density_basins_report *report);

/* Optional kinetic energy density callback (G, K) for aim_integrate_density_basins_flow_source.
 * Pass eval = NULL to clear. */
typedef int32_t (*aim_kinetic_eval_fn)(void *user, const double xyz[3], double *scratch, double *G, double *K);

AIM_API int32_t aim_ctx_set_basin_kinetic(
    aim_ctx *ctx,
    aim_kinetic_eval_fn eval,
    void *user,
    aim_int n_scratch);

AIM_API int32_t aim_wfx_4c_density_as_kinetic_source(
    const aim_wfx_4c_density *density,
    aim_kinetic_eval_fn *eval_out,
    aim_int *n_scratch_out);

AIM_API int32_t aim_wfx_4c_density_eval_current(
    const aim_wfx_4c_density *density,
    const double xyz_bohr[3],
    double j_out[3]);

AIM_API int32_t aim_wfx_4c_density_eval_current_batch(
    aim_ctx *ctx,
    const aim_wfx_4c_density *density,
    aim_int n_pts,
    const double *xyz_bohr,
    double *j_out3);

/* Explicit symmetry control for the BK path. C1 integrates every searched attractor with mirror sectors disabled.
 * MAXIMAL projects only when exact signed-coordinate operations are certified from the represented primitive basis,
 * occupied scalar/spinor channels, and EDF terms, and the complete attractor list forms matching orbits. Otherwise it
 * falls back to the C1 calculation. A representative fixed by one or two certified coordinate mirrors uses a
 * hemisphere or quarter-sphere sector. Scalar outputs, including the dipole vector, are unfolded to the full basin
 * list; current and tensor fields are outside this certificate. The source basis and wavefunction are not modified.
 * On projected partner rows, launch status, beta radius, maximum flow parameter, minimum launch value, and error
 * estimates are inherited from the representative; stream, step, patch, and failure counts are zero. These partner
 * diagnostics are not independent launch checks or integration estimates.
 * `n_unique_computed_out` reports representative basin-flow integrations started; in C1 or symmetry fallback, each
 * basin is its own representative. A representative that fails its sampled launch check is not counted. */
AIM_API int32_t aim_integrate_density_basins_flow_sym(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    const aim_cp_search_options *cp_options,
    const aim_basin_flow_options *flow_options,
    int32_t sym_mode,
    int32_t max_basins,
    aim_basin_flow_result *basins_out,   /* [max_basins] */
    aim_density_basins_report *report,
    int32_t *n_unique_computed_out);

enum aim_pair_op_kind {
    AIM_PAIR_OP_COULOMB     = 0,
    AIM_PAIR_OP_ERF_COULOMB = 1,
    AIM_PAIR_OP_YUKAWA      = 2
};

typedef struct aim_superbasin_op_options {
    int32_t op_kind;
    double  op_param;
    double  persistence_tol;
    double  atom_capture_bohr;
    int32_t compute_exact;
    const aim_multipole_approx_density_options *approx_options;
    const aim_cp_search_options *cp_options;
    const aim_basin_flow_options *flow_options;
} aim_superbasin_op_options;

typedef struct aim_superbasin_op_pair {
    int32_t superbasin_maximum_a;
    int32_t superbasin_maximum_b;
    double  n_elec_a;
    double  n_elec_b;
    double  approx_approx_val;
    double  approx_poisson_val;
    double  exact_val;
    int64_t n_pts_a;
    int64_t n_pts_b;
} aim_superbasin_op_pair;

AIM_API int32_t aim_superbasin_pair_operator(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    const aim_multipole_approx_density *approx_density,
    const aim_superbasin_op_options *options,
    int32_t max_pairs,
    aim_superbasin_op_pair *pairs_out,
    int32_t *n_superbasin_maxima_out,
    int32_t *n_pairs_out);

/* Flat form with default search options: basins_out14[14 * max_basins] as rows of aim_integrate_basins_flat,
 * centers_out3[3 * max_basins], reports_out9[9 * max_basins]; summary_out14 = {status_flags, n_attractors, n_nuclear,
 * n_non_nuclear, n_basins, n_nuclei_without_attractor, n_nuclei_with_several, n_unconverged_basins, sum_N,
 * n_electrons, closure_residual, sum_L, max_abs_L, search.status_flags} */
AIM_API int32_t aim_integrate_density_basins_flat(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    int32_t n_theta,
    int32_t n_phi,
    double tol_N,
    int64_t max_rays,
    int32_t max_basins,
    double *basins_out14,
    double *centers_out3,
    double *reports_out9,
    double *summary_out14);

/* One direction (unit vector dir3) from the nucleus of an atom, integrated over all of its in-basin segments, per
 * steradian: out11 = {N, dx, dy, dz, volume, G, K, V_IQA, radial error of N, of K - G, of G + V_IQA}. No flag says
 * that the segments of the ray were left unresolved. */
AIM_API int32_t aim_ray_basin_integrals(
    const aim_wfn *wfn,
    int32_t atom,
    const double *dir3,
    double tol_N,
    double tol_E,
    int32_t compute_iqa,
    double *out11);

/* atom_out14 as one row of aim_integrate_basins_flat; report_out9: the members of aim_basin_report in order */
AIM_API int32_t aim_integrate_atom_adaptive_flat(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    int32_t atom,
    int32_t n_theta,
    int32_t n_phi,
    double tol_N,
    double tol_E,
    int64_t max_rays,
    int32_t compute_iqa,
    double *atom_out14,
    double *report_out9);

/* All atoms without symmetry reuse, adaptive in angle and radius to tol_N electrons and tol_L hartree per atom
 * (the angular rule of aim_integrate_atom_adaptive, with tol_N and tol_E = 3e-3; n_rad of the other entry
 * points is validated but unused). */
AIM_API int32_t aim_integrate_basins_tol(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    int32_t n_theta,
    int32_t n_phi,
    double tol_N,
    double tol_L,
    int32_t compute_iqa,
    aim_atom_result *atoms_out,
    aim_basin_error *errors_out);

/* Result of Bounded-Ball 2D Chebyshev-Fourier Zero-ODE IAS + Gauss-Maxwell Flux Solver */
typedef struct aim_zero_ode_ias_result {
    double  bcp_xyz[3];        /* refined (3,-1) bond critical point */
    double  bcp_rho;           /* electron density rho(r_bcp) */
    double  r0_bcp;            /* |r_bcp - R_cup| in bohr */
    double  r_ball;            /* bounding sphere radius R_ball in bohr */
    double  rms_zero_flux_cos; /* RMS |grad(rho) . n| / (|grad(rho)| |n|) on 2D IAS patch */
    double  flux_ias;          /* (1 / 4*pi) int_{IAS cap B_R} E_tot . n_out dS */
    double  flux_cap;          /* (1 / 4*pi) int_{S_R cap Omega_cup} E_tot . n_out dS */
    double  Q_net;             /* net basin charge flux_ias + flux_cap (0 ODEs, 0 3D grid pts) */
    double  N_elec;            /* basin electron population Z_cup - Q_net */
    double  L_defect_2d;       /* -(1/4) oint_{partial(Omega_cup cap B_R)} grad(rho) . n_out dS */
    double  ias_area;          /* 2D area of IAS patch inside B_R (bohr^2) */
    int32_t n_iters;           /* Gauss-Newton / LM collocation iterations (0 if mirror_exact) */
    int32_t mirror_exact;      /* 1 if closed-form mirror disk used, 0 otherwise; always 0 in 1.7.1 */
} aim_zero_ode_ias_result;

/* Zero-ODE 2D Chebyshev-Fourier IAS Collocation + Bounded-Ball Gauss-Maxwell Surface Flux:
 * Solves nabla(rho) . n_out == 0 algebraically on S_{cup|other} cap B_{R_ball}(R_cup) via
 * analytical-Hessian Gauss-Newton collocation, closes partial(Omega_cup cap B_{R_ball}) with the analytical
 * spherical cap on S_{R_ball}, and computes Q(Omega_cup) & N(Omega_cup) from 2D Boys-Hermite electric flux
 * (0 ODEs, 0 3D pts). Up to 1.7.0 a symmetric diatomic took the exact mirror disk in 0 iterations once the density
 * agreed at two points; in 1.7.1 the disk is never taken, because that symmetry is not proven.
 * A pair whose bond path does not join its two atoms (a density maximum between the nuclei, as the non-nuclear one
 * midway in Li2, or a third atom on the segment) has no single surface between them. Since 1.7.1 it is refused with
 * AIM_ERR_UNSUPPORTED and res_out zeroed: the bond path of the saddle found must end at both atoms; and when the
 * density at the 25 points of the segment that the bond point is sought on has two minima or more, the pair is
 * refused before any saddle is chosen (25 points can miss a narrow maximum; the bond path then decides). Where the
 * search for a bond saddle runs and finds none, as for the para carbons of benzene, the status is AIM_ERR_CONVERGE
 * (-6) instead (1.7.0 answered those from the ring point). A density or field evaluation that cannot allocate its
 * scratch gives AIM_ERR_NOMEM. 1.7.0 gave Li2 the mirror disk with AIM_OK. */
AIM_API int32_t aim_ias_gauss_maxwell_zero_ode(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    int32_t atom_cup,
    int32_t atom_other,
    double r_ball_bohr,
    int32_t n_cheb,
    int32_t m_fourier,
    aim_zero_ode_ias_result *res_out);

AIM_API int32_t aim_ias_gauss_maxwell_zero_ode_flat(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    int32_t atom_cup,
    int32_t atom_other,
    double r_ball_bohr,
    int32_t n_cheb,
    int32_t m_fourier,
    double *out_flat15);

/* Zero-ODE 2D Chebyshev-Fourier IAS + 4c Relativistic Current Flux (j = c psi^dagger alpha psi).
 * Fills geom.{bcp_xyz, bcp_rho, r0_bcp, r_ball, rms_zero_flux_cos, L_defect_2d, ias_area, n_iters, mirror_exact}
 * and leaves electric-flux fields geom.{flux_ias, flux_cap, Q_net, N_elec} as NaN. */
typedef struct aim_4c_ias_flux_result {
    aim_zero_ode_ias_result geom;
    double j_flux_ias;      /* int_{IAS cap B_R} j . n_out dS (cup -> other, a.u.) */
    double j_flux_cap;      /* int_{S_R cap Omega_cup} j . n_out dS */
    double j_flux_total;    /* j_flux_ias + j_flux_cap (closed-surface stationary conservation check) */
    double j_abs_flux_ias;  /* int_{IAS cap B_R} |j . n_out| dS (a.u.) */
} aim_4c_ias_flux_result;

AIM_API int32_t aim_wfx_4c_ias_current_flux(
    aim_ctx *ctx,
    const aim_wfx_4c_density *density,
    int32_t center_cup,
    int32_t center_other,
    double r_ball_bohr,
    int32_t n_cheb,
    int32_t m_fourier,
    aim_4c_ias_flux_result *res_out);

enum aim_4c_iqa_flags {
    AIM_4C_IQA_COULOMB = 1u << 0,
    AIM_4C_IQA_GAUNT   = 1u << 1,
    AIM_4C_IQA_BREIT   = 1u << 2,
    AIM_4C_IQA_AOM     = 1u << 3
};

typedef struct aim_4c_iqa_options {
    uint32_t flags;
    int32_t  horizon_mode;
    int32_t  sym_mode;
    const aim_wfx_4c_density *guide;
    const aim_cp_search_options *cp_options;
    const aim_basin_flow_options *flow_options;
} aim_4c_iqa_options;

typedef struct aim_4c_atom_iqa {
    int32_t atom_index;
    int32_t converged;
    double  nuclear_charge;
    double  center[3];
    double  N;
    double  q;
    double  dipole[3];
    double  volume;
    double  T_dirac;
    double  V_ne_self;
    double  V_ne_other;
    double  V_ne_total;
    double  V_nn_half;
    double  V_ee_coulomb_hartree;
    double  V_ee_coulomb_xc;
    double  V_ee_coulomb_total;
    double  V_ee_gaunt_hartree;
    double  V_ee_gaunt_xc;
    double  V_ee_gaunt_total;
    double  V_ee_breit_retard_hartree;
    double  V_ee_breit_retard_xc;
    double  V_ee_breit_retard_total;
    double  V_ee_breit_total;
    double  E_coulomb;
    double  E_dcg;
    double  E_dcb;
    double  lambda_loc;
} aim_4c_atom_iqa;

typedef struct aim_4c_iqa_report {
    int32_t xc_tier;
    int32_t n_atoms;
    int32_t n_basins;
    int32_t n_unconverged_basins;
    int32_t n_sample_points;
    int32_t finite_nucleus;            /* 1 when any nucleus has Gaussian exponent zeta > 0, else 0 */
    int32_t closure_verified;          /* 1 when all automatic whole-molecule closure tolerances pass, else 0 */
    double  sum_N;
    double  sum_T_dirac;
    double  sum_V_ne;
    double  sum_V_nn;
    double  sum_V_ee_coulomb;
    double  sum_V_ee_gaunt;
    double  sum_V_ee_breit_retard;
    double  sum_V_ee_breit_total;
    double  sum_E_coulomb;
    double  sum_E_dcg;
    double  sum_E_dcb;
    double  sum_lambda_plus_half_delta;
    double  sum_dipole[3];             /* sum_b (d_b - N_b R_b): basin sum of electronic dipole -int r rho dV */
    double  ref_N;                     /* analytical molecular primitive trace Tr(D S) */
    double  ref_T_dirac;               /* analytical molecular primitive trace Tr(D T_Dirac) */
    double  ref_V_ne;                  /* analytical molecular primitive trace Tr(D V_ne) under active nuclear model */
    double  ref_dipole[3];             /* analytical molecular electronic dipole -int r rho dV */
    double  ref_energy_total;          /* WFX state energy (<State Ensemble Metadata>) or <Energy = ...>, NAN if absent */
    double  closure_residual_N;        /* sum_N - ref_N */
    double  closure_residual_T_dirac;  /* sum_T_dirac - ref_T_dirac */
    double  closure_residual_V_ne;     /* sum_V_ne - ref_V_ne */
    int32_t ref_V_ee_exact_analytical; /* 1 when whole-molecule V_ee reference is exact analytical ERI, 0 when independent adaptive fuzzy Becke reference */
    double  ref_V_ee_coulomb;          /* whole-molecule 2e Coulomb energy reference (Hartree + XC/cumulant) */
    double  ref_V_ee_gaunt;            /* whole-molecule 2e Gaunt energy reference */
    double  ref_V_ee_breit_retard;     /* whole-molecule 2e Breit retardation energy reference */
    double  ref_V_ee_breit_total;      /* whole-molecule 2e total Breit (Gaunt + retardation) reference */
    double  closure_residual_V_ee_coulomb;       /* sum_V_ee_coulomb - ref_V_ee_coulomb */
    double  closure_residual_V_ee_gaunt;         /* sum_V_ee_gaunt - ref_V_ee_gaunt */
    double  closure_residual_V_ee_breit_retard;  /* sum_V_ee_breit_retard - ref_V_ee_breit_retard */
} aim_4c_iqa_report;

AIM_API int32_t aim_wfx_4c_iqa(
    aim_ctx *ctx,
    const aim_wfx_4c_density *density,
    const aim_4c_iqa_options *options,
    int32_t max_atoms,
    aim_4c_atom_iqa *atoms_out,
    double *delta_ab_out,
    aim_4c_iqa_report *report_out);

/* Compatibility basin entry point. Despite its historical name it is NOT trajectory-free: it returns the results
 * of aim_integrate_basins. (Its earlier Becke-grid V_IQA is gone: the ray integrator now covers all of space.) */
AIM_API int32_t aim_integrate_basins_zero_ode(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    int32_t n_theta,
    int32_t n_phi,
    int32_t n_rad,
    int32_t compute_iqa,
    aim_atom_result *atoms_out,
    double *summary_out4);

AIM_API int32_t aim_integrate_basins_zero_ode_flat(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    int32_t n_theta,
    int32_t n_phi,
    int32_t n_rad,
    int32_t compute_iqa,
    double *atoms_flat_out,
    double *summary_out4);

#ifdef __cplusplus
}
#endif

#endif /* AIM_BASIN_H */

/* ==================== END include/aim/basin.h ==================== */

/* ==================== BEGIN include/aim/h5.h ==================== */
/*
 * aim/h5.h — AIM HDF5 Format (aimh5 v1.0, default .h5 / .aimh5) HDF5 container, libver, locking,
 * multi-molecule, /integrals, /approx_density, /aim & /aim/debug traced paths
 *
 * Part of the libaim public API (umbrella header: aim.h).
 * SPDX-License-Identifier: MIT
 */

#ifndef AIM_H5_H
#define AIM_H5_H


#ifdef __cplusplus
extern "C" {
#endif

/* aimh5 v1.0 HDF5 binary storage standard (CONVENTIONS.md Section 4.8).
 * aim_has_hdf5() returns 1 if libaim was compiled with HDF5 support, 0 otherwise.
 * aim_is_h5_file() checks HDF5 magic bytes and, when HDF5 is available, root attribute format="aimh5".
 * When HDF5 is disabled, aim_wfx_to_h5 / aim_h5_to_wfx return AIM_ERR_UNSUPPORTED. */
AIM_API int32_t aim_has_hdf5(void);
AIM_API int32_t aim_is_h5_file(const char *path);
AIM_API int32_t aim_wfx_to_h5(const char *wfx_path, const char *h5_path);
AIM_API int32_t aim_h5_to_wfx(const char *h5_path, const char *wfx_path);

/* HDF5 file-format compatibility bounds (H5Pset_libver_bounds). Default is (V110, V110) so files written on
 * HDF5 2.x remain readable by HDF5 >= 1.10 readers. */
typedef enum aim_h5_libver {
    AIM_H5_LIBVER_V18    = 1,
    AIM_H5_LIBVER_V110   = 2,
    AIM_H5_LIBVER_V112   = 3,
    AIM_H5_LIBVER_V114   = 4,
    AIM_H5_LIBVER_LATEST = 5
} aim_h5_libver;

AIM_API int32_t aim_h5_set_libver(int32_t low_bound, int32_t high_bound);
AIM_API int32_t aim_h5_get_libver(int32_t *low_bound_out, int32_t *high_bound_out);
AIM_API int32_t aim_h5_get_file_libver(
    const char *h5_path, int32_t *low_bound_out, int32_t *high_bound_out);

/* Process-wide recursive mutex serializing all libhdf5 access ("one thread access at a time"). */
AIM_API void aim_h5_io_lock(void);
AIM_API void aim_h5_io_unlock(void);

/* Multi-molecule calculation project containers (/project + /molecules/<mol_id>/...) alongside
 * "path/to/project.aimh5#mol_id" addressing accepted by aim_wfn_load_file, aim_wfx_4c_density_load_state,
 * and all aim_h5_* functions. */
AIM_API int32_t aim_h5_project_create(const char *h5_path, const char *project_title);
AIM_API int32_t aim_h5_molecule_count(const char *h5_path, int32_t *count_out);
AIM_API int32_t aim_h5_molecule_id(
    const char *h5_path, int32_t mol_index, int32_t id_capacity, char *mol_id_out);
AIM_API int32_t aim_h5_set_active_molecule(const char *h5_path, const char *mol_id);
AIM_API int32_t aim_h5_get_active_molecule(
    const char *h5_path, int32_t id_capacity, char *mol_id_out);
AIM_API int32_t aim_h5_add_wfx_molecule(
    const char *h5_path, const char *mol_id, const char *wfx_path);
AIM_API int32_t aim_h5_add_wfn_molecule(
    const char *h5_path, const char *mol_id, const aim_wfn *wfn, const char *title);
AIM_API int32_t aim_h5_extract_molecule_wfx(
    const char *h5_path, const char *mol_id, const char *wfx_out_path);
AIM_API aim_wfn *aim_h5_load_molecule(
    const char *h5_path, const char *mol_id, double *ortho_err_out, int32_t *status_out);
AIM_API int32_t aim_h5_run_all_molecules(
    aim_ctx *ctx, const char *h5_path, int32_t compute_iqa, int32_t populate_integrals,
    int32_t *n_done_out);

typedef struct aim_h5_int1e {
    const char   *basis_space;        /* "unrolled_primitives", "contracted_ao", "mo", "spinor" */
    const char   *provider;           /* nullable */
    int32_t       n_basis;
    double        core_energy_hartree; /* NAN if unset */
    const double *overlap;            /* nullable [n_basis * n_basis] */
    const double *kinetic;            /* nullable [n_basis * n_basis] */
    const double *nuclear_attraction; /* nullable [n_basis * n_basis] */
    const double *ecp;                /* nullable [n_basis * n_basis] */
    const double *core_hamiltonian;   /* nullable [n_basis * n_basis] */
    const double *fock;               /* nullable [n_basis * n_basis] */
    const double *multipole_origin;   /* nullable [3] bohr */
    const double *dipole;             /* nullable [3 * n_basis * n_basis] */
    const double *quadrupole;         /* nullable [6 * n_basis * n_basis] */
} aim_h5_int1e;

AIM_API int32_t aim_h5_write_int1e(const char *h5_path, const aim_h5_int1e *ints1e);
AIM_API int32_t aim_h5_read_core_energy(const char *h5_path, double *core_energy_out);
/* Query (out == NULL) or read a 1e integral tensor from /integrals/one_electron (or /integrals/relativistic
 * when matrix_name is "overlap_large", "overlap_small", or "linear_momentum_ls").
 * For 2D [N, N] matrices, *n_comp_out = 1, *n_row_out = N, *n_col_out = N; for 3D [C, R, K], *n_comp_out = C. */
AIM_API int32_t aim_h5_read_int1e_matrix(
    const char *h5_path,
    const char *matrix_name,
    int32_t *n_comp_out,
    int32_t *n_row_out,
    int32_t *n_col_out,
    size_t capacity,
    double *out);

AIM_API int32_t aim_h5_write_eri(
    const char *h5_path,
    const char *basis_space,
    int32_t n_basis,
    double tau,
    int32_t as_sparse_coo,
    const double *eri_dense_chemist);
AIM_API int32_t aim_h5_write_eri_coo(
    const char *h5_path,
    const char *basis_space,
    int32_t n_basis,
    int32_t symmetry_fold,
    double tau,
    aim_int n_nonzero,
    const int32_t *indices_pqrs_0based,
    const double *values_re,
    const double *values_im);
AIM_API int32_t aim_h5_write_cholesky_df(
    const char *h5_path,
    const char *basis_space,
    int32_t n_basis,
    int32_t n_fit,
    double max_residual,
    const double *factors_re);
/* Reconstruct dense chemist [n_basis^4] ERI from "dense", "sparse_coo" (fold 1 or 8), or "cholesky_df".
 * Pass eri_out == NULL to query *n_basis_out. */
AIM_API int32_t aim_h5_read_eri_dense(
    const char *h5_path,
    int32_t *n_basis_out,
    size_t capacity,
    double *eri_out);

AIM_API int32_t aim_h5_write_aom(
    const char *h5_path,
    const char *basis_space,
    int32_t n_basins,
    int32_t n_orb,
    const double *aom_re,
    const double *aom_im);
AIM_API int32_t aim_h5_read_aom(
    const char *h5_path,
    int32_t *n_basins_out,
    int32_t *n_orb_out,
    int32_t *has_im_out,
    size_t capacity,
    double *aom_re_out,
    double *aom_im_out);

/* Compute exact analytical McMurchie-Davidson 1e (S, T, V_ne, H_core = T + V_ne, V_nn) and optional 2e
 * integrals (screened at tau, stored as dense or 8-fold sparse_coo) from wfn into /integrals of h5_path. */
AIM_API int32_t aim_h5_populate_md_integrals(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    const char *h5_path,
    int32_t include_2e,
    int32_t as_sparse_coo,
    double tau);

/* -------------------------------------------------------------------------
 * 8b. aimh5 v1.0 /aim Calculation Project Persistence & End-to-End Driver
 * ------------------------------------------------------------------------- */
typedef struct aim_h5_iqa_data {
    int32_t n_atoms;
    int32_t is_four_component;             /* 0 = NR/scalar IQA, 1 = 4c Dirac-Coulomb-(Gaunt/Breit) */
    const double *e_intra;                 /* [n_atoms], may be NULL */
    const double *e_inter_matrix;          /* [n_atoms * n_atoms], may be NULL */
    const double *v_coul_matrix;           /* [n_atoms * n_atoms], may be NULL */
    const double *v_xc_matrix;             /* [n_atoms * n_atoms], may be NULL */
    const double *v_gaunt_matrix;          /* [n_atoms * n_atoms], may be NULL */
    const double *v_breit_retard_matrix;   /* [n_atoms * n_atoms], may be NULL */
    const double *v_nuc_rep_matrix;        /* [n_atoms * n_atoms], may be NULL */
    const aim_4c_atom_iqa *atoms_4c;     /* [n_atoms], may be NULL */
    const aim_4c_iqa_report *report_4c;  /* may be NULL */
} aim_h5_iqa_data;

AIM_API int32_t aim_h5_write_topology(
    const char *h5_path,
    int32_t n_cps,
    const aim_cp *cps,
    const aim_cp_search_report *report_opt);

/* Pass cps_out == NULL to query *n_cps_out (and optionally *report_out). */
AIM_API int32_t aim_h5_read_topology(
    const char *h5_path,
    int32_t *n_cps_out,
    int32_t max_cps,
    aim_cp *cps_out,
    aim_cp_search_report *report_out);

AIM_API int32_t aim_h5_write_basins(
    const char *h5_path,
    int32_t n_atoms,
    const aim_atom_result *atoms,
    const aim_basin_error *errors_opt,
    int32_t has_iqa);

/* Pass atoms_out == NULL to query *n_atoms_out (and optionally *has_iqa_out). */
AIM_API int32_t aim_h5_read_basins(
    const char *h5_path,
    int32_t *n_atoms_out,
    int32_t *has_iqa_out,
    int32_t max_atoms,
    aim_atom_result *atoms_out,
    aim_basin_error *errors_out);

AIM_API int32_t aim_h5_write_iqa(
    const char *h5_path,
    const aim_h5_iqa_data *iqa);

/* Read "e_intra" ([n_atoms, 1]) or any [n_atoms, n_atoms] IQA dataset from /aim/iqa.
 * Pass out == NULL to query *n_row_out and *n_col_out. */
AIM_API int32_t aim_h5_read_iqa_matrix(
    const char *h5_path,
    const char *name,
    int32_t *n_row_out,
    int32_t *n_col_out,
    size_t capacity,
    double *out);

/* IQA mode for aim_h5_run_project / aim_h5_run_all_molecules:
 *   AIM_H5_IQA_OFF  (0): skip IQA; compute topology, basins, approx_density & traced paths
 *   AIM_H5_IQA_ON   (1): require IQA; return AIM_ERR_UNSUPPORTED if pair density is unavailable
 *   AIM_H5_IQA_AUTO (2): compute 3D/4c IQA whenever supported; fall back to has_iqa=0 on AIM_ERR_UNSUPPORTED */
enum aim_h5_iqa_mode {
    AIM_H5_IQA_OFF  = 0,
    AIM_H5_IQA_ON   = 1,
    AIM_H5_IQA_AUTO = 2
};

/* Copy raw input WFX `in_wfx_path` (stripping any prior `<AIM ...>` result blocks and `<End of WFX File>`),
 * append `<AIM ...>` output blocks mirroring `/aim` and `/approx_density` from `h5_path` (supports `#mol_id`),
 * and terminate with `<End of WFX File>` into `out_wfx_path` (`in_wfx_path` and `out_wfx_path` may alias). */
AIM_API int32_t aim_wfx_augment_from_h5(
    const char *in_wfx_path, const char *h5_path, const char *out_wfx_path);

/* Load h5_path, run critical-point search + adaptive basin integration (with optional IQA) + optional
 * McMurchie-Davidson integral population (populate_integrals: 0=none, 1=1e, 2=1e+2e), and store results
 * in /aim and /integrals of h5_path. */
AIM_API int32_t aim_h5_run_project(
    aim_ctx *ctx,
    const char *h5_path,
    int32_t compute_iqa,
    int32_t populate_integrals,
    int32_t *n_cps_out,
    int32_t *n_atoms_out);

/* /approx_density ("cartoon") Becke multipole cubic-spline model & superlevel persistence merge tree */
AIM_API int32_t aim_h5_write_approx_density(
    const char *h5_path,
    const aim_multipole_approx_density *approx,
    const aim_multipole_approx_density_report *report_opt,
    int32_t n_cartoon_cps,
    const aim_cp *cartoon_cps_opt);

AIM_API aim_multipole_approx_density *aim_h5_load_approx_density(
    const char *h5_path,
    aim_multipole_approx_density_report *report_out_opt,
    int32_t *status_out);

AIM_API int32_t aim_h5_build_and_store_approx_density(
    aim_ctx *ctx,
    const char *h5_path,
    const aim_multipole_approx_density_options *options_opt);

AIM_API int32_t aim_h5_write_persistence_tree(
    const char *h5_path,
    int32_t n_peaks,
    const aim_persistence_peak *peaks,
    const aim_persistence_report *report_opt);

AIM_API int32_t aim_h5_read_persistence_tree(
    const char *h5_path,
    int32_t *n_peaks_out,
    int32_t capacity,
    aim_persistence_peak *peaks_out,
    aim_persistence_report *report_out_opt);

/* /aim/debug traced gradient paths (BCP bond-path branches, RCP branches, & basin-flow debug rays) */
enum aim_h5_path_kind {
    AIM_H5_PATH_BOND_BRANCH    = 1, /* ascending grad(rho) branch from a (3,-1) BCP to a (3,-3) attractor */
    AIM_H5_PATH_RING_BRANCH    = 2, /* branch from a (3,+1) RCP */
    AIM_H5_PATH_BASIN_FLOW_RAY = 3, /* sampled basin-integration / steepest-ascent diagnostic ray */
    AIM_H5_PATH_CUSTOM_DEBUG   = 4  /* general solver/user diagnostic trajectory */
};

typedef struct aim_h5_traced_path_meta {
    int32_t path_kind;           /* enum aim_h5_path_kind */
    int32_t source_cp_index;     /* 0-based CP index (e.g. BCP index), or -1 */
    int32_t branch_sign;         /* -1 or +1 along principal eigenvector, or 0 */
    int32_t terminus_atom_index; /* 0-based nucleus/atom index reached, or -1 */
    int32_t terminus_cp_index;   /* 0-based attractor CP index reached, or -1 */
    int32_t n_points;            /* number of 3D vertices in this path */
    int32_t point_offset;        /* 0-based start offset into points_xyz[total_points * 3] */
    int32_t converged;           /* 1 if reached a listed attractor/terminus, else 0 */
    double  arc_length_bohr;     /* cumulative Euclidean polyline arc length in bohr */
    double  min_rho;             /* minimum density sampled along path */
    double  max_rho;             /* maximum density sampled along path */
} aim_h5_traced_path_meta;

AIM_API int32_t aim_h5_write_traced_paths(
    const char *h5_path,
    int32_t n_paths,
    const aim_h5_traced_path_meta *paths,
    int32_t total_points,
    const double *points_xyz,
    const double *points_rho_opt,
    const double *points_grad_norm_opt);

/* Pass paths_out == NULL to query *n_paths_out and *total_points_out. */
AIM_API int32_t aim_h5_read_traced_paths(
    const char *h5_path,
    int32_t *n_paths_out,
    int32_t *total_points_out,
    int32_t max_paths,
    aim_h5_traced_path_meta *paths_out,
    size_t max_points,
    double *points_xyz_out,
    double *points_rho_out_opt,
    double *points_grad_norm_out_opt);

#ifdef __cplusplus
}
#endif

#endif /* AIM_H5_H */

/* ==================== END include/aim/h5.h ==================== */

/* ==================== BEGIN include/aim/crystal.h ==================== */
/*
 * aim/crystal.h — Periodic Bloch crystals, automatic k-mesh selector & torus topology
 *
 * Part of the libaim public API (umbrella header: aim.h).
 * SPDX-License-Identifier: MIT
 */

#ifndef AIM_CRYSTAL_H
#define AIM_CRYSTAL_H


#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------
 * 9. Periodic Solids (Automatic k-Point Selection, Built-In Models, & Crystal Zero-Flux)
 * ------------------------------------------------------------------------- */
/* Automatic symmetry-preserving Gamma-centered k-grid selector (CONVENTIONS.md Section 5.3):
 * Given primitive lattice vectors lattice_vectors[9] (row-major [a1; a2; a3] in bohr; zero row = non-periodic)
 * and atomic coordinates atom_xyz[3 * n_atoms], infers periodicity d in {0,1,2,3} (detecting vacuum
 * slab/wire gaps > 12 bohr) and chooses point-group-preserving Gamma-centered counts nk_out3[3]
 * for cutoff length R_k (30 bohr when is_metallic == 0; 50 bohr when is_metallic != 0). */
AIM_API int32_t aim_select_kgrid_auto(
    int32_t n_atoms,
    const double *atom_xyz,
    const double *lattice_vectors,
    int32_t is_metallic,
    int32_t *dim_periodic_out,
    int32_t *nk_out3);

/* Self-consistent Monkhorst-Pack Bloch crystal constructors (pass nk_mp = AIM_KGRID_AUTO = 0
 * for automatic symmetry-preserving Gamma-centered R_k + gap-adaptive metallic refinement!):
 *   - BCC Li (Im-3m, space group 229, a_bohr ~ 6.597): 14-face Wigner-Seitz cell with <EDF> 1s^2 core;
 *   - Rock-Salt LiH (Fm-3m, space group 225, a_bohr ~ 7.716): Li(4a) + H(4b) ionic crystal.
 * a_bohr is used as given. Returns NULL for an a_bohr that is not a positive finite number, or when the lattice
 * sums of the model would be truncated: when a lattice vector within 22 bohr lies outside |i|, |j|, |k| <= 5 of the
 * primitive vectors, or when more than 512 images lie within 22 bohr (a_bohr <= 5.728312 for BCC Li,
 * a_bohr <= 7.137742 for rock-salt LiH). */
AIM_API aim_crystal *aim_crystal_create_bcc_li(double a_bohr, int32_t nk_mp);
AIM_API aim_crystal *aim_crystal_create_rocksalt_lih(double a_bohr, int32_t nk_mp);

/* Built-in crystal model from geometry: given n_atoms, nuclear_charges, atom_xyz and primitive lattice vectors
 * lattice_vectors[9], returns BCC Li for one atom and rock-salt LiH otherwise on the automatic k grid, with
 * a_bohr = cbrt(2 V) or cbrt(4 V) from the cell volume V, and NULL for zero volume or unsupported cell sizes. */
AIM_API aim_crystal *aim_crystal_model_from_geometry(
    int32_t n_atoms,
    const double *nuclear_charges,
    const double *atom_xyz,
    const double *lattice_vectors);

AIM_API int32_t aim_crystal_kgrid_info(
    const aim_crystal *crystalystal,
    int32_t *dim_periodic_out,
    int32_t *nk_xyz_out3,
    int32_t *n_kpts_total_out,
    double *band_gap_ha_out,
    int32_t *is_metallic_out);

AIM_API void           aim_crystal_destroy(aim_crystal *crystal);

AIM_API int32_t aim_crystal_eval_density_batch(
    aim_ctx *ctx,
    const aim_crystal *crystalystal,
    aim_int n_pts,
    const double *xyz_pts,
    int32_t deriv_order,
    double *rho_out,
    double *grad_out,
    double *hess_out,
    double *lap_out);

/* Verify zero-flux nabla(rho) . n == 0 across crystallographic Wigner-Seitz / mirror faces:
 * writes max |nabla(rho) . n| on {111} and {100} faces into face_flux_out[2]. */
AIM_API int32_t aim_crystal_verify_ws_zero_flux(
    const aim_crystal *crystalystal,
    int32_t n_grid_per_face,
    double *face_flux_out2);

/* Classify torus critical points per primitive cell and verify chi(T^3) = n - b + r - c == 0:
 * writes counts_nbrc_out[4] = {n, b, r, c} and *euler_torus_out = n - b + r - c. The sites and multiplicities are
 * those of a cubic density. They are used only where the cubic group maps the lattice, every atom (modulo the lattice)
 * and the set of k points with its weights and band occupations onto themselves, in a cell whose lattice sums are
 * not cut short (the constructors refuse those); otherwise AIM_ERR_UNSUPPORTED, with nothing written, as for a
 * rock-salt cell with an even number of grid points per axis, or a metal whose band occupations at a k point and at
 * its images differ by more than 1e-9 (an odd automatic grid does not rule that out). */
AIM_API int32_t aim_crystal_torus_topology(
    const aim_crystal *crystalystal,
    int32_t *counts_nbrc_out4,
    int32_t *euler_torus_out);

/* Integrate primitive-cell atomic basins in either AIM_SYM_MAXIMAL (one octant times eight)
 * or explicit AIM_SYM_C1 ("dumb way" full 4*pi rays), reporting honest N(Omega), q, G, K, L:
 * out_atoms_flat[n_basis_atoms * 8] = {Z, N, q, volume, G, K, L, r_bcp_along_bond}
 * summary_out[3] = {N_sum - N_cell_exact, sum_L, max_abs_L}. AIM_SYM_MAXIMAL uses the octants only where the
 * cubic group passes the tests of aim_crystal_torus_topology; otherwise it integrates as AIM_SYM_C1, and
 * r_bcp_along_bond, which rests on that group, is NaN in both modes. */
AIM_API int32_t aim_crystal_integrate_cell_flat(
    aim_ctx *ctx,
    const aim_crystal *crystalystal,
    int32_t n_theta,
    int32_t n_phi,
    int32_t n_rad,
    int32_t sym_mode,
    double *out_atoms_flat,
    double *summary_out3);

#ifdef __cplusplus
}
#endif

#endif /* AIM_CRYSTAL_H */

/* ==================== END include/aim/crystal.h ==================== */

/* ==================== BEGIN include/aim/ga_lchem.h ==================== */
/*
 * aim/ga_lchem.h — G_{4,4,0} Schwinger-Bader algebra, sector plugins, 15-rung L_chem & MC-AIM
 *
 * Part of the libaim public API (umbrella header: aim.h).
 * SPDX-License-Identifier: MIT
 */

#ifndef AIM_GA_LCHEM_H
#define AIM_GA_LCHEM_H


#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------
 * 10. G_{4+M_F,4+M_F,0|M_B,M_B} Schwinger-Bader Core, Dyadic <-> Witt
 *     Isomorphism, Auto-Telescoping Compton Horizon, & Sector Plugins
 * ------------------------------------------------------------------------- */
#define AIM_GA44_DIM       256
#define AIM_PLUGIN_ABI_V1  1u

/* Explicitly tagged 2-body XC / cumulant tiers (CONVENTIONS.md Section 6, Principle 5) */
enum aim_xc_tier {
    AIM_XC_NONE          = 0, /* Hartree only / 1e exact */
    AIM_XC_EXACT_2RDM    = 1, /* Exact inactive + active 2-RDM cumulant (KS/KR-SA-GASSCF, FCI) */
    AIM_XC_LOWRANK_MODES = 2, /* Low-rank Cholesky / DF / natural-geminal modes + honest residual */
    AIM_XC_KS_DFT        = 3, /* Semilocal/hybrid Kohn-Sham DFT adapter (never conflated with 2-RDM) */
    AIM_XC_HF_EXCHANGE   = 4, /* Single-determinant RHF/ROHF/UHF Fock exchange cumulant */
    AIM_XC_UNAVAILABLE   = 5  /* The data do not determine the pair density: IQA requests return AIM_ERR_UNSUPPORTED */
};

/* Auto-telescoping Schwinger-Bader horizon selector (lambda_C = 0 on L_BO; 1/c on L_chem) */
enum aim_horizon_mode {
    AIM_HORIZON_AUTO    = 0,
    AIM_HORIZON_SHARP   = 1, /* Heaviside zero-flux basin (lambda_C = 0) */
    AIM_HORIZON_COMPTON = 2  /* Furry Compton POVM + Erf-Maxwell (lambda_C = 1/c) */
};

/* Sector plugin capability flags */
enum aim_plugin_caps {
    AIM_PCAP_WITT_1RDM      = (1u << 0),
    AIM_PCAP_EXACT_2RDM     = (1u << 1),
    AIM_PCAP_LOWRANK_MODES  = (1u << 2),
    AIM_PCAP_KS_DFT         = (1u << 3),
    AIM_PCAP_RELATIVISTIC   = (1u << 4),
    AIM_PCAP_NONBO_WEYL     = (1u << 5),
    AIM_PCAP_PERIODIC_BLOCH = (1u << 6)
};

/* Fixed 256-blade West-Coast G_{4,4,0} multivector (+1,-1,-1,-1, +1,-1, +1,+1):
 * bitmask b in 0..255 represents canonical ordered wedge product of g_0 .. g_7. */
typedef struct aim_mv44 {
    double c[AIM_GA44_DIM];
} aim_mv44;

typedef struct aim_plugin_dso aim_plugin_dso;

/* Polynomial-scaling osp(2 M_F | 2 M_B) -> G_{4,4,0} sector plugin vtable */
typedef struct aim_sector_plugin {
    uint32_t    abi_version;        /* AIM_PLUGIN_ABI_V1 */
    const char *name;               /* e.g. "dirac_4c_krgas", "pyscf_manybody", "cp2k_quickstep" */
    int32_t     m_fermi;            /* M_F fermionic Witt pairs in G_{M_F, M_F, 0} */
    int32_t     m_bose;             /* M_B bosonic Weyl pairs in W_{M_B, M_B} */
    int32_t     xc_tier;            /* enum aim_xc_tier */
    int32_t     horizon_mode;       /* enum aim_horizon_mode */
    uint32_t    capabilities;       /* bitwise OR of enum aim_plugin_caps */
    double      xc_trunc_residual;  /* raw unforced cumulant trace residual for LOWRANK_MODES */
    void       *provider_ctx;

    /* Project osp(2 M_F | 2 M_B) state into a aim_wfn* handle (1-RDM + tagged cumulant + <EDF>) */
    int32_t   (*build_wfn)(void *pctx, aim_ctx *ctx, aim_wfn **wfn_out);

    /* Optional provider-supplied body-frame scalar/current jet. Its field definition and status
     * belong to the provider; this callback alone does not define an all-particle MC-AIM Gamma
     * or connect the field to AIM critical-point/basin analysis. */
    int32_t   (*eval_osmotic_ga44)(
        void *pctx,
        aim_int n_pts,
        const double *xyz_pts,
        double *gamma_osm_out,
        double *grad_gamma_out,
        aim_mv44 *mv_current_out);

    /* Optional symplectic Weyl W_{M_B, M_B} bosonic nuclear/phonon/cavity moments {occ, <q>, <p>} */
    int32_t   (*fetch_weyl_moments)(void *pctx, int32_t *n_modes_out, double *moments_out3);

    void      (*destroy)(void *pctx);
} aim_sector_plugin;

typedef int32_t (*aim_plugin_init_fn)(aim_sector_plugin *out_plugin);

/* West-Coast G_{4,4,0} multivector algebra (+1,-1,-1,-1, +1,-1, +1,+1) */
AIM_API int32_t aim_ga44_metric_sig(int32_t *sig_out8);
AIM_API void    aim_mv44_zero(aim_mv44 *out);
AIM_API void    aim_mv44_scalar(double s, aim_mv44 *out);
AIM_API int32_t aim_mv44_blade(uint32_t mask, double coeff, aim_mv44 *out);
AIM_API int32_t aim_mv44_gp(const aim_mv44 *A, const aim_mv44 *B, aim_mv44 *out);
AIM_API int32_t aim_mv44_wedge(const aim_mv44 *A, const aim_mv44 *B, aim_mv44 *out);
AIM_API int32_t aim_mv44_lcontract(const aim_mv44 *A, const aim_mv44 *B, aim_mv44 *out);
AIM_API int32_t aim_mv44_reverse(const aim_mv44 *A, aim_mv44 *out);
AIM_API int32_t aim_mv44_commutator(const aim_mv44 *A, const aim_mv44 *B, aim_mv44 *out);

/* Conformal G_{1,1,0} null Witt pair (e_o, e_inf) & Bader virial bivector D_vir = e_o ^ e_inf */
AIM_API int32_t aim_mv44_null_conformal(
    aim_mv44 *eo_out,
    aim_mv44 *einf_out,
    aim_mv44 *dvir_out);

/* Bijective Isomorphism: 3x3 Gibbs Dyadic M[9] <-> G_{3,3,0}^+ Grade-2 Witt Bivector B_M in G_{4,4,0}
 *   B_M = 0.5 * sum_{i,j=1}^3 M_{ij} (w_i ^ w^j),  [B_A, B_B] == B_{[A, B]},  Tr(M) recovered exactly. */
AIM_API int32_t aim_dyadic3x3_to_witt44(const double *M9, aim_mv44 *B_out);
AIM_API int32_t aim_witt44_to_dyadic3x3(const aim_mv44 *B_in, double *M9_out, double *trace_out);

/* Faraday bivector F = E + c I_4 B and Maxwell observables from -F v F/(8 pi).
 * T_dyadic9_out is the row-major traction stress sigma_ij. With metric (+---)
 * and x^0 = c t, the outward field momentum flux is T_EM^ij = -sigma_ij. */
AIM_API int32_t aim_maxwell_faraday_stress44(
    const double *E3,
    const double *B3,
    double c_au,
    aim_mv44 *F_out,
    double *lagrangian_em_out,
    double *energy_dens_out,
    double *poynting3_out,
    double *T_dyadic9_out);

/* Origin-covariant charged-basin dipole D_A = d_raw + Q_A e_o under rotor T_{-Y0} = 1 + 0.5 Y0 ^ e_inf */
AIM_API int32_t aim_covariant_dipole44(
    const double *d_raw3,
    double Q_net,
    const double *shift_Y3,
    aim_mv44 *D_orig_out,
    aim_mv44 *D_shifted_out,
    double *d_shifted3_out);

/* Madelung-Takabayasi-Hestenes 4c polar spinor decomposition in G_{1,3,0}^+ (zero _Complex):
 * returns the electron-sector density Gamma_e = J^0 = |psi_L|^2 + |psi_S|^2 >= 0. It may vanish
 * at nodes and is not the mass-weighted all-particle MC-AIM field. */
AIM_API int32_t aim_dirac_polar_mth(
    const double *spinor_even8,
    double *gamma_osm_out,
    double *sigma_bar_out,
    double *omega_ps_out,
    double *rho0_out,
    double *beta_yt_out,
    double *current4_out,
    double *rotor_even8_out);

/* Auto-telescoping Compton Erf-Maxwell kernel & Furry POVM skin (lambda_C = 0 -> sharp L_BO Bader) */
AIM_API double  aim_resolve_horizon_lambda_c(int32_t horizon_mode, uint32_t plugin_caps, double c_au);
AIM_API int32_t aim_compton_erf_coulomb(double r, double lambda_c, double *phi_out, double *e_rad_out);
AIM_API double  aim_compton_povm_weight(double s_signed, double mean_curv_H, double lambda_c);

/* Tagged XC metadata & dual static/DSO sector-plugin loaders (dlopen / LoadLibraryA) */
AIM_API int32_t aim_wfn_set_xc_metadata(aim_wfn *wfn, int32_t xc_tier, double trunc_residual, double lambda_c);
AIM_API int32_t aim_wfn_xc_info(const aim_wfn *wfn, int32_t *xc_tier_out, double *trunc_residual_out, double *lambda_c_out);
AIM_API aim_wfn *aim_wfn_from_sector_plugin(aim_ctx *ctx, const aim_sector_plugin *plugin, int32_t *status_out);
AIM_API aim_plugin_dso *aim_plugin_load_dso(const char *dso_path, const char *init_symbol, aim_sector_plugin *plugin_out, int32_t *status_out);
AIM_API void    aim_plugin_unload_dso(aim_plugin_dso *dso, aim_sector_plugin *plugin_inout);

/* -------------------------------------------------------------------------
 * 10. 15-Rung L_chem Model for H2+ & HD+
 * ------------------------------------------------------------------------- */
enum aim_lchem_rung_flags {
    AIM_LCHEM_BO_ONLY     = 0u,
    AIM_LCHEM_E_PAR       = (1u << 0),
    AIM_LCHEM_E_PERP      = (1u << 1),
    AIM_LCHEM_B_STATIC    = (1u << 2),
    AIM_LCHEM_E_OMEGA     = (1u << 3),
    AIM_LCHEM_MASS_DBOC   = (1u << 4),
    AIM_LCHEM_NUCLEI_3B   = (1u << 5),
    AIM_LCHEM_FINITE_SIZE = (1u << 6),
    AIM_LCHEM_DIRAC       = (1u << 7),
    AIM_LCHEM_DIRAC_B     = (1u << 8),
    AIM_LCHEM_MOMENTS     = (1u << 9),
    AIM_LCHEM_ROT_MAG     = (1u << 10),
    AIM_LCHEM_DIRAC_NUC   = (1u << 11),
    AIM_LCHEM_MIXED_OPT   = (1u << 12),
    AIM_LCHEM_CAVITY      = (1u << 13),
    AIM_LCHEM_QED_LAMB    = (1u << 14),
    AIM_LCHEM_ALL_MAX     = 0x7FFFu
};

typedef struct aim_h2p_lchem_params {
    int32_t  is_hd_plus;     /* 0 = H2+, 1 = HD+ */
    uint32_t rung_flags;     /* bitmask of enum aim_lchem_rung_flags */
    int32_t  J_rot;          /* rotational angular momentum J >= 0 */
    double   R_bohr;         /* internuclear distance R > 0.15; QED flag requires R <= 7 bohr */
    double   F_z_au;         /* static axial electric field */
    double   F_x_au;         /* static transverse electric field */
    double   B_z_au;         /* static axial magnetic induction */
    double   omega_au;       /* optical driving frequency */
    double   gamma_damp_au;  /* resonant Lorentzian damping */
    double   lambda_cav_au;  /* Pauli-Fierz cavity coupling strength */
    double   omega_cav_au;   /* quantized cavity mode frequency */
    double   c_au;           /* speed of light (<= 0 uses AIM_C_AU) */
} aim_h2p_lchem_params;

typedef struct aim_h2p_lchem_result {
    double E_BO;
    double alpha_par;
    double alpha_perp;
    double E_DBOC;
    double E_nonBO_shift;
    double N_atom1;
    double N_atom2;
    double z_bcp;
    double rho_bcp;
    double lap_bcp;
    double E_fns;
    double E_Dirac_shift;
    double E_recoil_rel;
    double E_QED_tot; /* fixed-nucleus electronic O(alpha^3) Bethe-log radiative contact term only */
    double E_cavity_PF;
    double E_total_max;
    double E_IQA_atom1;
    double E_IQA_atom2;
    double re_alpha_w;
    double im_alpha_w;
    double beta_zzz;
    double alpha_prime_xy;
    double delta_g_par_ppm;
    double delta_g_perp_ppm;
    double bF_1_MHz;
    double bF_2_MHz;
    double NQCC_D_kHz;
    double g_rot;
    double n_photon;
    double g_super_norm;
} aim_h2p_lchem_result;

/* Sign convention of this model: a positive F_z (F_x) draws the electron toward +z (+x), toward atom 2.
 * Populations: the zero-flux surface of the first-order density is followed from the bond critical point and
 * both atoms are integrated independently; N_atom1 + N_atom2 - 1 is not forced.
 * NaN marks what the model cannot supply:
 *  - E_DBOC (MASS_DBOC or NUCLEI_3B): not computed; hence E_total_max;
 *  - HD+ with NUCLEI_3B: the finite-mass g/u asymmetry, hence every quantity that depends on the density;
 *  - F_x and F_z both nonzero: the surface is not one of revolution, so no populations;
 *  - F_x nonzero: no bond-critical-point values;
 *  - an F_z so strong (or R so large) that the first-order density has no bond critical point or no surface
 *    reaching the density tail: no BCP, populations or atomic energies;
 *  - E_IQA_atom1/2: whenever a requested term has no basin partition (transverse field, B^2 diamagnetic,
 *    DBOC, mass-velocity, recoil, rotation, cavity). Otherwise they are the one-electron IQA energies plus
 *    each nucleus' contact terms, and their sum is not forced onto E_total_max.
 * The B-field g-shift anisotropy (DIRAC_B), the rotational g factor (ROT_MAG) and the recoil expression
 * (DIRAC_NUC) contain coefficients with no cited derivation; aim_h2p_lchem_diag.empirical_flags marks them. */
typedef struct aim_h2p_lchem_diag {
    double   N_residual;        /* N_atom1 + N_atom2 - 1, as computed */
    double   N_error_estimate;  /* embedded error estimate of the surface-direction quadrature */
    double   E_el_atom1;        /* one-electron IQA energy of the density (NaN if F_x != 0) */
    double   E_el_atom2;
    double   E_el_residual;     /* E_el_atom1 + E_el_atom2 - (E_BO - alpha_par F_z^2 / 2); O(F_z^4) */
    double   E_IQA_residual;    /* E_IQA_atom1 + E_IQA_atom2 - E_total_max */
    double   surface_eta_end;   /* eta of the surface at large xi */
    double   surface_xi_frozen; /* beyond this xi (negligible density) eta is held constant */
    uint32_t unsupported_flags; /* requested rungs with outputs returned as NaN */
    uint32_t empirical_flags;   /* requested rungs whose values contain uncited coefficients */
} aim_h2p_lchem_diag;

AIM_API int32_t aim_h2p_lchem_max_diag(
    const aim_h2p_lchem_params *params,
    aim_h2p_lchem_result *out_res,
    aim_h2p_lchem_diag *diag_out /* may be NULL */);

/* diag_flat10: the members of aim_h2p_lchem_diag in order */
AIM_API int32_t aim_h2p_lchem_max_diag_flat(
    int32_t is_hd_plus,
    uint32_t rung_flags,
    int32_t J_rot,
    const double *model_params9,
    double *diag_flat10);

AIM_API int32_t aim_h2p_lchem_max(
    const aim_h2p_lchem_params *params,
    aim_h2p_lchem_result *out_res);

AIM_API int32_t aim_h2p_lchem_max_flat(
    int32_t is_hd_plus,
    uint32_t rung_flags,
    int32_t J_rot,
    const double *model_params9,
    double *result_flat30);

/* =========================================================================
 * Multicomponent Non-Born-Oppenheimer (MC-AIM) Prototype (<Non-BO Quantum Species>)
 * =========================================================================
 * Implements Gamma_MC(r) = sum_s (m_e / m_s) rho_s^(1)(r) >= 0 with explicit species
 * metadata, exchange statistics, mass factors, RDM normalization, and per-species
 * kinetic/basin results kept strictly distinct from aim_atom_result.
 * Note: "gamma_MC" carries AIM_TIER_RED (best-case GREEN) in the First Principles
 * selector registry (aim_selector_find("gamma_MC")), reported on every result.
 */
#define AIM_MC_MAX_SPECIES 16

enum aim_mc_stats {
    AIM_MC_FERMION         = 1,
    AIM_MC_BOSON           = 2,
    AIM_MC_DISTINGUISHABLE = 3
};

enum aim_mc_rdm_norm {
    AIM_MC_NORM_PARTICLE_COUNTING = 1,
    AIM_MC_NORM_UNIT              = 2
};

typedef struct aim_mc_state aim_mc_state;

typedef struct aim_mc_state_info {
    char    coordinate_frame[64];
    int32_t rdm_norm;             /* enum aim_mc_rdm_norm */
    int32_t selector_tier;        /* AIM_TIER_RED from aim_selector_find("gamma_MC") */
    int32_t has_electrons;
    int32_t n_quantum_species;    /* non-electronic quantum species count */
    int32_t total_species;        /* (has_electrons ? 1 : 0) + n_quantum_species */
    double  n_electrons;
    double  tr_gamma_mc;          /* analytic sum_s (m_e / m_s) tr_s */
} aim_mc_state_info;

typedef struct aim_mc_species_info {
    char    symbol[32];
    double  mass_me;              /* M_s / m_e > 0 */
    double  charge;               /* Z_s */
    double  spin;                 /* I_s >= 0 */
    int32_t statistics;           /* enum aim_mc_stats */
    int32_t is_callback;          /* 1 when supplied via aim_density_source callback, 0 for GTO */
    int32_t n_prims;
    int32_t n_orb;
    double  n_particles;
    double  tr_rdm1;              /* analytic Tr(Gamma_s^(1) S_s) for GTO, else n_particles */
    int32_t has_ea_2rdm;
    int32_t ea_n_e_orb;
    int32_t ea_n_sp_orb;
    double  tr_ea_2rdm;           /* analytic trace when electron-species pair 2-RDM is attached */
} aim_mc_species_info;

typedef struct aim_mc_species_basin {
    char    symbol[32];
    double  mass_weight;          /* m_e / m_s */
    double  N_s;                  /* raw int_{Omega} rho_s^(1)(r) d^3r (never rescaled) */
    double  Gamma_N_s;            /* (m_e / m_s) * N_s contribution to Gamma_N */
    double  G_s;                  /* int_{Omega} G_s(r) d^3r (NAN if no kinetic callback) */
    double  K_s;                  /* int_{Omega} K_s(r) d^3r (NAN if no kinetic callback) */
    double  L_s;                  /* K_s - G_s = -(1/(4 m_s)) int_{Omega} Delta rho_s^(1) d^3r */
} aim_mc_species_basin;

typedef struct aim_mc_basin_result {
    int32_t attractor_index;
    int32_t atom_index;
    int32_t converged;
    int32_t selector_tier;        /* AIM_TIER_RED */
    double  attractor_xyz[3];
    double  Gamma_N;              /* raw int_{Omega} Gamma_MC(r) d^3r */
    double  volume;               /* int_{Omega, rho>=cutoff} d^3r */
    double  G_mc;                 /* sum_s G_s */
    double  K_mc;                 /* sum_s K_s */
    double  L_mc;                 /* K_mc - G_mc */
    double  component_sum_N_diff; /* (sum_s Gamma_N_s) - Gamma_N */
    int32_t n_species;
    aim_mc_species_basin species[AIM_MC_MAX_SPECIES];
} aim_mc_basin_result;

typedef struct aim_mc_report {
    int32_t selector_tier;        /* AIM_TIER_RED */
    int32_t n_basins;
    int32_t n_unconverged_basins;
    int32_t n_species;
    int32_t n_sample_points;
    double  sum_Gamma_N;
    double  ref_Gamma_N;
    double  closure_residual_Gamma_N;
    double  sum_N_species[AIM_MC_MAX_SPECIES];
    double  ref_N_species[AIM_MC_MAX_SPECIES];
    double  sum_L_species[AIM_MC_MAX_SPECIES];
    double  sum_L_mc;
    aim_density_basins_report bk_report;
} aim_mc_report;

AIM_API aim_mc_state *aim_mc_state_create(
    const char *coordinate_frame,
    int32_t rdm_norm,
    int32_t *status_out);

/* Parse a .wfx file / memory buffer containing optional electronic orbitals and
 * <Non-BO Quantum Species> ... </Non-BO Quantum Species>. */
AIM_API aim_mc_state *aim_mc_state_load_file(
    const char *wfx_path,
    int32_t *status_out);

AIM_API aim_mc_state *aim_mc_state_load_buffer(
    const char *buf,
    size_t len,
    int32_t *status_out);

AIM_API void aim_mc_state_destroy(aim_mc_state *mc);

/* Attach an external borrowed electronic aim_wfn* (caller keeps ownership and must outlive mc),
 * or an arbitrary density/kinetic callback source (including 4-component aim_wfx_4c_density). */
AIM_API int32_t aim_mc_state_attach_electrons_wfn(
    aim_mc_state *mc,
    const aim_wfn *wfn_borrowed);

AIM_API int32_t aim_mc_state_attach_electrons_source(
    aim_mc_state *mc,
    const aim_density_source *source,
    aim_kinetic_eval_fn kinetic_eval,
    void *kinetic_user,
    aim_int kinetic_n_scratch,
    double n_electrons);

/* Add a quantum nuclear / exotic species in Cartesian GTO basis with natural-orbital (occ, mo_C)
 * OR full primitive-basis symmetric 1-RDM (gamma_prim [n_prims * n_prims]). One of {mo_occ/mo_C, gamma_prim}
 * must be non-NULL; both are NOT supplied simultaneously. */
AIM_API int32_t aim_mc_state_add_species_gto(
    aim_mc_state *mc,
    const char *symbol,
    double mass_me,
    double charge,
    double spin,
    int32_t statistics,
    double n_particles,
    int32_t n_prims,
    const double *center_xyz,     /* [3 * n_prims] */
    const int32_t *prim_type,     /* [n_prims], Keith 1..84 */
    const double *prim_exp,       /* [n_prims], > 0 */
    int32_t n_orb,                /* 0 when using gamma_prim directly */
    const double *mo_occ,         /* [n_orb], nullable */
    const double *mo_C,           /* [n_orb * n_prims], nullable */
    const double *gamma_prim);    /* [n_prims * n_prims], nullable */

/* Add an arbitrary quantum species backed by a user aim_density_source + optional kinetic callback. */
AIM_API int32_t aim_mc_state_add_species_source(
    aim_mc_state *mc,
    const char *symbol,
    double mass_me,
    double charge,
    double spin,
    int32_t statistics,
    double n_particles,
    const aim_density_source *source,
    aim_kinetic_eval_fn kinetic_eval,
    void *kinetic_user,
    aim_int kinetic_n_scratch);

/* Attach an electron-species pair 2-RDM tensor [n_e_orb^2 * n_sp_orb^2] (chemist notation) to species idx. */
AIM_API int32_t aim_mc_state_set_species_ea_2rdm(
    aim_mc_state *mc,
    int32_t quantum_species_idx,
    int32_t n_e_orb,
    int32_t n_sp_orb,
    const double *gamma_ea);

AIM_API int32_t aim_mc_state_get_info(
    const aim_mc_state *mc,
    aim_mc_state_info *info_out);

AIM_API int32_t aim_mc_state_get_species_info(
    const aim_mc_state *mc,
    int32_t total_species_idx,
    aim_mc_species_info *info_out);

/* Expose Gamma_MC = sum_s (m_e/m_s) rho_s^(1) and total mass-weighted kinetic (G_mc, K_mc)
 * as standard thread-safe AIM callbacks for CP search, BK flow, and multipole approx density. */
AIM_API int32_t aim_mc_state_as_density_source(
    const aim_mc_state *mc,
    aim_density_source *source_out);

AIM_API int32_t aim_mc_state_as_kinetic_source(
    const aim_mc_state *mc,
    aim_kinetic_eval_fn *eval_out,
    aim_int *n_scratch_out);

/* Evaluate total Gamma_MC jet and per-species breakdown at xyz. Out buffers are nullable;
 * when non-NULL, rho_species_out/G_species_out/K_species_out hold info.total_species doubles. */
AIM_API int32_t aim_mc_state_eval_point(
    const aim_mc_state *mc,
    const double xyz[3],
    double *gamma_mc_out,
    double grad_out[3],
    double hess_out[9],
    double *rho_species_out,
    double *G_species_out,
    double *K_species_out);

/* Integrate zero-flux basins defined by grad Gamma_MC . n = 0 using Biegler-Koenig flow
 * and accumulate every species' raw N_s, G_s, K_s, L_s over the shared Gamma_MC partition. */
AIM_API int32_t aim_mc_integrate_basins(
    aim_ctx *ctx,
    const aim_mc_state *mc,
    const aim_cp_search_options *cp_options,
    const aim_basin_flow_options *flow_options,
    int32_t max_basins,
    aim_mc_basin_result *basins_out,
    aim_mc_report *report_out);

#ifdef __cplusplus
}
#endif

#endif /* AIM_GA_LCHEM_H */

/* ==================== END include/aim/ga_lchem.h ==================== */

#endif /* AIM_H */
