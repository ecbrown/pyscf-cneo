# QTAIM handoff for CNEO

This note defines a proposed handoff for PySCF's CNEO components. It does not claim that QTAIM currently builds multicomponent basins: its topology API accepts an electron `qtaim_wfn`; the all-particle nonrelativistic field is `Gamma_MC(r) = sum_s (m_e/m_s) rho_s^(1)(r)` and remains a separate calculation. See the [QTAIM-WFX-3.0 reader and writer contract](https://ericcbrown.com/QTAIM/wfx-standard/) and the existing [PySCF QTAIM host branch](https://github.com/ecbrown/pyscf/tree/ecbrown) for the accepted electronic host integration.

## Component data

For CNEO SCF, `neo.Mole.components` names the electronic component `e` and each quantum nucleus `n{i}`. `mf.make_rdm1()` returns a separate AO-basis 1-RDM for each component. Keep each component's basis, overlap, particle label, count, and geometry association with its matrix. For a correlated solver, `QC_FCI_NEO.make_rdm1_e(state_vec)` returns the electronic orbital-space 1-RDM and `make_rdm1_n(state_vec)` returns one nuclear orbital-space 1-RDM per quantum nucleus; retain `solver.nuc_coeff` (and the electronic spin-orbital mapping) to evaluate those matrices in real space. These matrices use particle-counting normalization: check `Tr(D_s S_s) = N_s` for each species. The default `state_vec` selects the lowest root, so adapters must select a root explicitly and record the solver class, root index, energy, and state/ensemble weights.

For each `n{i}`, preserve the isotope/particle symbol, atom index, reference coordinate, `mol.mass[i]` with its original units, its conversion to electron masses, nuclear basis definition, component count/occupation, overlap and coefficient matrices, and the 1-RDM. PySCF's `neo.Mole._init_masses` distinguishes isotopes and subtracts electron mass for quantum nuclei; do not replace that mass with the element-average mass. A fractional `q_nuc_occ` must remain explicit in the stored count and ensemble description.

## Electronic WFX and separate proton fields

Write the selected state's electronic marginal only to the ordinary QTAIM WFX handle, using the `e` component basis and its selected-state 1-RDM. The CNEO quantum-nuclear centers have zero charge in that electronic component; preserve those effective center charges and the reference coordinates used for basis centers. The WFX electron count and net charge then describe this electronic component, not the total neutral CNEO molecule. The WFX title is generic and its format has no CNEO component table, solver identity, or nuclear marginal. Bind it to a small sidecar manifest by WFX SHA-256; do not describe the electron WFX as a complete CNEO density or infer proton positions from its center coordinates. If the electron 2-RDM is not supplied, do not claim correlated IQA pair-energy results.

Keep every nuclear 1-RDM and basis separately, evaluate each number-density marginal `rho_n^(1)(r)` from its own component, then form `Gamma_MC(r) = rho_e^(1)(r) + sum_n (m_e/m_n) rho_n^(1)(r)` in the common molecular frame. Report the electron field and each proton marginal alongside `Gamma_MC`; these are not interchangeable. The current QTAIM WFX reader does not load proton RDMs or compute `Gamma_MC` basins.

## Minimum handoff fixture

Use the [common integration roadmap](https://github.com/ecbrown/QTAIM/blob/qtaim/QC_INTEGRATION_ROADMAP.md)
for the WFX and direct C17 routes. Each route must reproduce the same selected electronic density and preserve its
association with the separate nuclear data for that state.

Use the documented H2 model at 0.74 bohr, `basis='STO-3G'`, `quantum_nuc=[1]`, and `nuc_basis='2s1p'` (the one-quantum-proton setup shown in `pyscf/neo/qc/qnuc.py`). Export the electronic WFX for an explicitly selected `QC_FCI_NEO` root and keep its `n1` proton marginal separately. Record solver/root/energy, electron and proton traces, mass and basis provenance, and the WFX hash. Check the proton marginal's grid probes against direct contraction of the native nuclear 1-RDM with its basis; check its integrated count and first moment against overlap and nuclear position-operator contractions. Check the integrated `Gamma_MC` against `N_e + sum_n (m_e/m_n) N_n`. A later isotope fixture should use an explicit isotope label such as `H+` and verify its distinct mass and basis metadata.
