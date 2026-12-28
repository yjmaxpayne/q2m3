# Changelog

## v0.6.2 (2026-12-28)

### Fix

- **sqd**: pin the dependency versions of the sqd extra

## v0.6.1 (2026-12-28)

### Fix

- **sqd**: end forked workers when their parent ends

## v0.6.0 (2026-12-27)

### Feat

- **sqd**: write and read versioned embedded result documents
- **sqd**: record inputs, domain, errors and versions in embedded results
- **sqd**: open the fitted 438 AO domain behind a memory guard
- **sqd**: add optional density fitting to embedded runs
- **sqd**: report a two-level stage clock for embedded runs

### Fix

- **sqd**: preserve the v0.5.0 EmbeddedProblem constructor
- **sqd**: raise an error when a started ffsim pool would block the worker
- **sqd**: close review findings in embedded density fitting
- **docs**: show the release version on GitHub Pages before tagging

### Perf

- **sqd**: build the vacuum integrals once per embedded frame

## v0.5.0 (2026-12-17)

### Feat

- report embedded runs and enforce resource limits
- **solvation**: use polarizable embedding in SQD Monte Carlo
- **solvation**: add multi-seed ensemble statistics
- **examples**: add the polarizable water calibration
- **sqd**: support multi-molecule QM regions
- **sqd**: add the self-consistent embedded workflow
- **sqd**: add the embedded single-step solver
- **interfaces**: build vacuum and relaxed embedding frames
- **interfaces**: add the cppe embedding adapter
- **solvation**: add C and N Lennard-Jones parameters
- add the neutral solvent environment model
- **sqd**: return the sampled 1-RDM and determinant set
- **interfaces**: add the optional pe extra and environment check

### Fix

- **interfaces**: handle a NaN residual in cppe induced dipoles
- **solvation**: downsample nested SQD curves kept per Monte Carlo step
- **sqd**: match single-shot report label to its sign and cover report rows
- **sqd**: cover the partition guard grid
- **sqd**: address the embedded workflow review
- **sqd**: address the embedded workflow review
- **sqd**: address the embedded workflow review
- **sqd**: cover the frozen subspace and rerun errors
- **sqd**: address the embedded workflow review

### Refactor

- define the TIP3P constants in one place

### Build

- declare the LGPL-3.0 package data in the license metadata

### Docs

- document the embedded active space and its errors
- align citation metadata with the v0.5.0 release
- add v0.5.0 highlights and sync the README files
- align documentation with polarizable embedding
- describe 1-RDM feedback under polarizable embedding
- document polarizable embedding and ensembles
- record the v0.4.1 Zenodo DOI

### CI

- remove the BLAS kernel matrix job
- allow 75 minutes for the quality profiles
- allow 75 minutes for the BLAS kernel matrix

### Test

- **interfaces**: check the anisotropic tensor in decoupled dipoles
- declare optional extras for embedded tests
- **sqd**: reject mixed-case and every banned report term
- **solvation**: reject non-finite embedded step energies
- **solvation**: cover the SQD Monte Carlo review grid
- **solvation**: archive the TIP3P SQD-MC baseline

## v0.4.1 (2026-11-25)

### Fix

- **profiling**: tolerate ESRCH from procfs while scanning process trees

### Docs

- align citation metadata with the v0.4.1 release

## v0.4.0 (2026-11-25)

### Feat

- **solvation**: add H3O+ SQD-MC example and 500-step test
- **solvation**: add SQD-driven MC solvation loop
- **sqd**: add MM-embedding static benchmark on TIP3P fixtures
- **solvation**: decouple MC loop from QPE energy engine
- **solvation**: add MM geometry gate and QM-MM LJ repulsion

### Fix

- **tests**: convert numpy values in user_properties before xdist ships reports
- **tests**: pin BLAS threads to one by default for bitwise checks
- **tests**: record plain floats so xdist can ship integral test reports
- **core**: use TIP3P geometry for QMMMSystem placeholder waters
- **interfaces**: stop solving the MM-embedded RHF in the fixed-MO helper
- **docs**: prefer the release tag version for published docs

### Refactor

- **constants**: move BANNED_TERMS to q2m3.constants

### Build

- **deps**: refresh dev tooling for security advisories

### Docs

- align citation metadata with the v0.4.0 release
- **sqd**: document explicit TIP3P benchmark and SQD Monte Carlo
- record the v0.3.0 Zenodo DOI

### CI

- run the sqd-catalyst profile under two BLAS kernels

### Test

- **solvation**: make MM energy bitwise check independent of BLAS kernel

## v0.3.0 (2026-10-26)

### Feat

- **fragments**: add runnable dimer examples and accuracy checks
- **fragments**: add DFT-D3(BJ) geometry optimization
- **fragments**: add CIF dimer input and X-H bond normalization
- **fragments**: add DMRG orbital-entropy diagnostics behind the dmrg extra
- **fragments**: add the Psi4 adapter with an HF counterpoise dual-track check
- **fragments**: add the fragment tutorial, recompute check and API pages
- **fragments**: render the Markdown report of fragment results
- **fragments**: import references and recompute the error decomposition
- **fragments**: gate the CCSD(T) reference on its predicted cost
- **fragments**: assemble the full mode and check the SQD layer of results
- **fragments**: clean up SQD stage processes on every exit path
- **fragments**: run the SQD stage in a single-thread child interpreter
- **sqd**: add public transport module for SQD records
- **sqd**: add build_ccsd_seed_from_integrals for integral-level seeds
- **fragments**: estimate QPE and SQD resources from active-space integrals
- **fragments**: build active-space integrals and integral contexts
- **fragments**: check active-space correspondence in the workflow
- **fragments**: add AVAS label resolution, ghost guard and preflight
- **fragments**: add classical-only run and top-level exports
- **fragments**: add result records for fragment interaction energies
- **fragments**: add Molecule input and counterpoise subsystems
- **fragments**: add fragment package skeleton and import gates
- **docs**: add bilingual documentation and translation checks

### Fix

- **tests**: assert intended resource rejection in core profile
- **tests**: decouple resource profile bounds from installed extras
- **fragments**: defer optional SQD solver imports
- **interfaces**: implement extract_molecular_orbitals for RHF results

### Build

- **deps**: refresh pillow, certifi, and setuptools for security advisories

### Docs

- align citation metadata with the v0.3.0 release
- migrate guides to rst and update fragment architecture
- **tutorials**: explain the fragment workflow in learning order
- **fragments**: add the fragment workflow to the README and architecture pages
- **fragments**: add the report-reading tutorial for experimental partners

### CI

- prefer online self-hosted runners with hosted fallback

### Test

- **fragments**: add the external marker for Psi4 environment tests
- **sqd**: pin receiver call, cycle bound and export of integral seeds

### Chore

- **dev**: pin local uv Python to 3.12
- **codegraph**: ignore local index artifacts and share project config

## v0.2.1 (2026-10-19)

### docs

- rewrite user docs in simplified technical english

### ci

- run dependency profiles through native pytest hooks

### chore

- keep research tools local and preserve shared validation

### build

- **deps**: update locked dependencies to resolve security advisories

## v0.2.0 (2026-09-19)

### BREAKING CHANGE

- estimate_eftqc_runtime(qpe_iterations, toffoli_gates,
toffoli_cycle_microseconds) is replaced by estimate_eftqc_runtime(toffoli_gates,
logical_qubits, p_phys, t_cycle_microseconds, t_react_microseconds, n_factories,
failure_budget); the returned dict no longer has toffoli_cycle_microseconds.

### Feat

- **sqd**: add end-to-end sampled diagonalization workflows
- **api**: add lazy solvation exports and label HF references
- **sqd**: add immutable configuration and result contracts

### Fix

- **sqd**: tolerate exited processes during RSS scans
- **qre**: stop double-counting lambda/eps in EFTQC runtime and use a physical tick model

## v0.1.3 (2026-05-26)

Documentation and tooling patch. No source-code changes; upgrade is drop-in.

### Docs

- README: revise to reflect the hybrid quantum-classical QM/MM framework
- README: update project title

### Chore

- Add CodeGraph support for semantic code-graph exploration

## v0.1.2 (2026-05-11)

Documentation and release-infrastructure patch. No source-code changes; upgrade is drop-in.

### Docs

- README: add CI/docs/PyPI/DOI badges and refresh prose
- Citation: point DOI badge and CITATION.cff to the resolved Zenodo concept DOI
- Examples: refresh README and chapter ordering
- Sphinx: publish HTML docs to GitHub Pages via `doc/source/index.rst` + `.nojekyll`

### CI

- Add `publish.yml` PyPI Trusted Publisher workflow (OIDC, attestations) triggered on Release
- Attach wheel and sdist as Release assets after PyPI publish succeeds
- Add `docs.yml` to build and deploy Sphinx documentation to GitHub Pages
- Simplify `ci.yml` after extracting docs/publish jobs

## v0.1.1 (2026-05-11)

### Feat

- expose full one-electron embedding API
- add fixed-MO embedding and fast parallel tests

## v0.1.0 (2026-05-08)

### Feat

- **solvation**: add trajectory replay and structure analysis workflows
- **examples**: add standardized IR-QRE trotter-5 analysis
- **examples**: add H3O+ 4-bit/6-bit/8-bit QPE benchmark
- **core**: support active space in QPE resource estimation
- **examples**: add 4-bit vs 8-bit QPE resolution benchmark
- **profiling**: add general-purpose timing utilities module
- **core**: add EFTQC resource estimation module
- **solvation**: add pure-NumPy analysis module for δ_corr-pol
- **utils**: add energy comparison plotting utility
- **solvation**: add Catalyst LLVM IR cache for QPE compilation
- **solvation**: add integration tests and migrate examples to production API
- **solvation**: add orchestrator with end-to-end three-mode MC workflow
- **solvation**: add MC loop with Metropolis acceptance and three-mode energy branching
- **solvation**: add energy computation module with three-mode callback factories
- **solvation**: add QPE circuit builder with parameterized @qjit compilation
- **solvation**: add phase extraction module for QPE energy decoding
- **solvation**: add data layer — config dataclasses and solvent models
- **solvation**: add package skeleton and test infrastructure
- **profiling**: expose public API in profiling/__init__.py
- **profiling**: add orchestrator with subprocess isolation and callback-based progress
- **profiling**: add qpe_profiler with three-phase QPE compilation profiling
- **profiling**: add catalyst_ir module with ir_output_dir and analyze_ir_stages
- **profiling**: add memory measurement module with MemorySnapshot, MemoryTimeline, ParentSideMonitor
- **core**: promote hamiltonian_utils from examples to src/q2m3/core/
- **core**: promote MoleculeConfig from examples to src/q2m3/molecule.py
- **examples**: add H2 cached QPE-driven MC solvation script
- **examples**: add QPE compile cache verification script
- **examples**: add parent-side monitoring and compiler subprocess RSS tracking
- **examples**: add H_fixed mode and IR lifecycle management to QPE profiler
- **examples**: add QPE compilation memory profiler for Catalyst IR analysis
- **orchestrator**: connect qpe_driven mode with statistics label adaptation
- **mc_loop**: add QPE-driven MC loop factory with every-step quantum evaluation
- **energy**: add vacuum cache and fused QPE callback for qpe_driven mode
- **config**: add qpe_driven mode to SolvationConfig
- **examples**: add mm_embedded QPE mode with runtime coefficient architecture
- **examples**: add solvation stabilization and Mulliken charge output to MC workflow
- **analysis**: add Catalyst timing aggregation for Dual-Circuit precompilation
- **examples**: add time statistics breakdown to h2_mc_solvation_qjit
- **examples**: add QJIT pre-compilation example and Catalyst performance guidelines
- **sampling**: add Monte Carlo solvation optimization module
- **profiling**: add fine-grained timing breakdown for QPE bottleneck analysis
- **examples**: integrate profiling to diagnose jit+lightning.gpu bottlenecks
- **examples**: add Catalyst benchmark to H2 QPE minimal example
- added badages to the landing github page of the repo
- added CI/CD workflow for the repo
- add EFTQC resource estimation using PennyLane DoubleFactorization API
- implement MM point charge embedding in QPE Hamiltonian
- add circuit visualization for QPE and RDM using qml.draw
- add RDM GPU acceleration and batched measurement optimization
- add quantum 1-RDM measurement for Mulliken charge analysis
- added lightning.gpu and lightning.qubit support for fast simulation with/without catalyst
- **qpe**: add Catalyst @qjit JIT compilation support
- **interfaces**: implement pyscf_to_pennylane_hamiltonian for molecular Hamiltonian generation

### Fix

- revised release-drafter workflow to avoid draft release on PR
- **solvation**: resolved warnings due to problematic solvent placement
- **solvation**: propagate hf_corrected deferred circuit metadata and IR cache status
- **solvation**: replace deprecated device shots with qml.set_shots transform
- **solvation**: use compile-time constant circuits for fixed mode QPE
- **examples**: restore hamiltonian_utils re-export removed by ruff autofix
- **examples**: fix catastrophic MM energy for large n_waters in cached QPE-MC
- resolve ruff lint errors and consolidate pre-commit hooks
- **examples**: improve scientific accuracy of three-mode QPE output
- **tests**: removed debug only test
- migrate DoubleFactorization API and enhance Catalyst GPU detection
- resolved CI/CD lint errors
- resolved all lint errors
- migrate to qml.set_shots() API for PennyLane v0.43+ compatibility
- resolve Catalyst @qjit BasisState incompatibility in QPE
- resolve Catalyst @qjit BasisState incompatibility in QPE
- correct QPE phase extraction with MSB-first bit ordering
- Catalyst results now correctly report lightning.qubit device
- correct Mulliken charge calculation and improve QPE demo output
- add active space MO-to-AO RDM transformation for Mulliken analysis

### Refactor

- **examples**: archive superseded scripts and restructure README
- **examples**: split h2_qpe_validation into three focused scripts
- **examples**: replace re-export imports with direct q2m3.profiling imports
- **examples**: slim qpe_memory_profile.py from 1555 to 579 lines
- **examples**: updated h2_three_mode_qpe_mc.py example and corresponding module files to enhance description accuracy in output file
- **examples**: fair three-mode comparison with rigorous analysis
- consolidate shared infrastructure into core library
- **examples**: updated naming for all existing examples and revised detail contents for all key readme files
- **example**: modularized mc_solvation and refactored all e2e examples
- **output**: add Catalyst Performance Summary to profiling report
- **examples**: address code review feedback
- **examples**: modularize h3op_qpe demo into package structure
