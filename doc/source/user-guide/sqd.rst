Sample-based quantum diagonalization (SQD)
==========================================

SQD samples a CCSD-seeded LUCJ state with ffsim.
It solves the recovered subspace with qiskit-addon-sqd.
Both public entry points return an ``SQDResult`` with comparisons for the same Hamiltonian.
This classical simulation does not demonstrate quantum advantage or hardware execution.

Installation and platform
-------------------------

Use this source checkout on Linux x86_64 for the SQD implementation and examples:

.. code-block:: bash

   uv sync --frozen --extra sqd
   export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
   export NUMEXPR_NUM_THREADS=1 JAX_PLATFORMS=cpu

The public supervisor requires Linux x86_64 because it uses ``/proc`` and
``multiprocessing`` with ``fork``. The supervisor rejects other platforms before
execution.

A direct ffsim simulation can start a thread pool in your process. A forked SQD
worker cannot use that pool. A full SQD run then raises ``RuntimeError`` after about
10 seconds. Run SQD in a new process, or before the first direct ffsim simulation.
Reference-only runs do not use ffsim, so this limit does not apply to them.

The ``sqd`` extra installs ffsim and qiskit-addon-sqd. It pins the versions that the resource model accepts.
Catalyst is optional. Use ``uv.lock`` to reproduce all other dependency versions.

``src/q2m3/sqd/resource_calibration.json`` defines the measured resource model and dependency versions.
The model does not cover other platforms or arbitrary dependency versions.
Installed Catalyst must match the calibration version. Catalyst may be absent.

Use :doc:`/tutorials/sqd-showcase` for a sequence of example runs.
See :doc:`/api-reference/sqd` for signatures and configuration types.

Ordinary ``import q2m3`` still imports PennyLane. The SQD algorithm does not
call PennyLane or Catalyst. SQD workflow exports load on access.
Without the extra, they raise ``ImportError`` with the installation command. To
check availability, test ``"run_sqd" in q2m3.__all__``. Do not use ``hasattr``,
because it can trigger that error. Configuration/result types do not import
ffsim or Qiskit.

Two runnable public entry points
--------------------------------

Save either Python block as a file. After the installation above, run
``uv run --no-sync python FILE.py``. Both use H₂ at 0.74 Å/STO-3G, explicitly
``(2 electrons, 2 spatial orbitals)``, or four system qubits. The small
128-shot smoke case uses seed 31 and two LUCJ repetitions. It reaches the
full four-determinant space. Agreement with CASCI is a regression check,
not evidence that sampling outperforms classical solvers.

The geometry entry point builds integrals and a same-frame CCSD seed:

.. code-block:: python

   import numpy as np
   from q2m3 import run_sqd
   from q2m3.sqd import LUCJConfig

   result = run_sqd(
       ["H", "H"],
       np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]),
       active_electrons=2,
       active_orbitals=2,
       basis="sto-3g",
       lucj=LUCJConfig(n_reps=2, shots=128),
       seed=31,
       verbose=False,
   )
   result.validate()
   assert result.baseline_tier == "T0"
   assert abs(result.sqd_energy - result.baseline_energy) < 1e-10
   print(result.sqd_energy, result.baseline_method, result.delta_mHa)

The integral entry point accepts already assembled chemist-order tensors.
This example uses the guarded producers to supply authenticated frame and
CCSD data. ``host_available_mb`` is a conservative memory cap, not a request
to allocate that much memory. Here, currently available Linux memory bounds
it.

.. code-block:: python

   from pathlib import Path

   from q2m3.molecule import MoleculeConfig
   from q2m3.sqd import LUCJConfig, run_sqd_from_integrals
   from q2m3.sqd.ansatz import build_ccsd_seed
   from q2m3.sqd.integrals import build_integrals

   available_kib = next(
       int(line.split()[1])
       for line in Path("/proc/meminfo").read_text().splitlines()
       if line.startswith("MemAvailable:")
   )
   cap_mb = min(4096.0, available_kib * 1024 / 1e6)
   molecule = MoleculeConfig(
       name="H2", symbols=["H", "H"],
       coords=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
       charge=0, active_electrons=2, active_orbitals=2,
   )
   data = build_integrals(molecule, host_available_mb=cap_mb)
   seed_data = build_ccsd_seed(data, host_available_mb=cap_mb)
   result = run_sqd_from_integrals(
       data.h1, data.h2, data.e_core,
       norb=data.norb, nelec=data.nelec,
       context=data.context, seed_data=seed_data,
       lucj=LUCJConfig(n_reps=2, shots=128), seed=31,
   )
   result.validate()
   assert result.baseline_tier == "T0"
   assert abs(result.sqd_energy - result.baseline_energy) < 1e-10
   print(result.sqd_energy, result.baseline_method, result.delta_mHa)

Both examples yield approximately −1.13728383449 Ha in the measured profile.
``run_sqd_from_integrals`` requires ``context``. Bare ``t1``/``t2`` arrays are not an
accepted substitute for ``CCSDSeed``. The solver checks these inputs:

- shape
- finite values
- balanced electron counts
- Hamiltonian/frame identity
- HF/CCSD energy
- CCSD residuals

Failed or unconverged seeds raise an error. For a deliberate
baseline-only run, set ``mode="reference_only"`` (and ``seed_data=None`` at the
integral entry). The workflow never silently substitutes HF for a failed SQD run.

Fixed orbital frame and MM embedding
------------------------------------

Coordinates, including ``mm_coords``, are in Å. ``mm_charges`` are in elementary
charges. Energies and integral constants are Hartree. The high-level entry
accepts both MM arrays and ``embedding_mode="diagonal"`` (default) or
``"full_oneelectron"``. The latter requires MM charges. The vacuum MO frame
and two-electron tensor stay fixed. Diagonal mode adds only diagonal active
one-electron terms. Full mode also retains off-diagonal terms.

All solver arms share the same active span, Hamiltonian, frame and core
constant. ``e_core`` already includes the MM nuclear contribution: do not add
it again at the low-level entry. The low-level ``h2`` is chemist ordered and
is not transposed again. In an embedded fixed frame, ``hf_energy`` is the
reference determinant expectation, not a relaxed embedded SCF minimum.
Tests cover static MM and the H₂O adapter. These fixed-frame modes include no
correlated RDM feedback and no polarizable MM. For polarizable embedding, see
"Polarizable embedding and Monte Carlo ensembles" below.

Reference ladder and result consumers
-------------------------------------

``ReferenceConfig`` defaults to 900 seconds and 8192 decimal MB. The reference
ladder shares the remaining budget across attempts:

.. list-table::
   :header-rows: 1

   * - Tier
     - Method
     - Meaning
   * - T0
     - ``exact_casci``
     - Exact within this finite active Hamiltonian
   * - T1
     - Selected CI
     - Tight-cutoff result. Cutoff differences do not bound its error
   * - T1+
     - Explicitly enabled plugin
     - Solver-specific approximation and uncertainty
   * - T2
     - CCSD(T)
     - Approximate fallback with diagnostics and trust flags

T0 cannot be disabled to force a downgrade. Only explicit unavailability,
budget exhaustion or controlled timeout permits trying a lower tier.
The workflow must report numerical failures. Every non-T0 result carries
``baseline_downgrade_reason`` and a warning.

If uncertainty is unknown, the result records ``None`` and a reason. It must
not record zero. T2 reports the T1 diagnostic, convergence,
triples correction and triples/correlation ratio. Flags can mark it
untrustworthy. Zero T0 uncertainty excludes basis/model/experimental errors.

Use ``baseline_energy``, ``baseline_method``, ``baseline_tier``,
``baseline_uncertainty_mHa``, ``baseline_downgrade_reason``, ``warnings`` and
``null_reasons``. Output schema ``sqd.result.v1`` has 40 fields and writes only
canonical ``baseline_*`` keys. An old ``shci_energy`` number alone cannot tell
whether it came from CASCI or SHCI. Readers must require explicit method,
tier, units and uncertainty semantics. They must reject conflicting aliases.

``delta_mHa = 1000 * (sqd_energy - baseline_energy)`` and
``delta_vs_sci_mHa = 1000 * (sqd_energy - iso_ndet_sci_energy)``:
positive means SQD is worse. ``ratio_sqd_over_sci`` is defined only against
T0 with a valid nonzero SCI error. SCI and random arms match each spin's
subspace dimension. ``subspace_dim`` is their Cartesian product.
``unique_dets_vs_shots`` counts sampled pairs and is a different quantity.

Reference-only outputs have ``None`` and explicit reasons for unexecuted
sampling/comparison fields. ``save_json_results`` from ``q2m3.utils.io`` accepts
the complete dataclass and preserves these fields. It rejects nonfinite JSON
values.

Resource limits
----------------

The calibrated Linux model requires serial execution and balanced closed shells.
Its domain permits:

- 2–10 active orbitals.
- At most 252 determinants per spin and 63504 determinant pairs.
- At most 36 UCJ factors, two batches, two iterations, and 100000 shots.

Other stage-specific input/domain checks still apply. Public diagonalization
uses two batches, two iterations and ``min(300, shots)`` samples per batch.
Unknown/out-of-domain bounds raise ``ResourceModelDomainError`` before the
allocation. ``allow_large`` cannot bypass the domain, host or hard cap.

The allocation policy warns at 2048 MB and normally rejects at 8192 MB.
Its absolute ceiling is 12288 MB.
The public executor applies a separate 8192 MB component cap.
The effective limit is the smallest component, host, or user cap.
A prediction equal to the effective limit rejects before allocation.
``allow_large`` cannot bypass that limit.

All limits use decimal MB.
The historical benchmark criterion is ``peak_bytes < 2_000_000_000``.

See :doc:`sqd-validation` for measured results and research status.
See :doc:`/api-reference/sqd-results` for all result fields.

Explicit TIP3P water: static benchmark and Monte Carlo
------------------------------------------------------

This section uses SQD with explicit TIP3P water point charges. A static
benchmark compares the two embedding modes on fixed water configurations.
A Monte Carlo driver moves the waters and calls SQD at every step.

Static embedding benchmark
~~~~~~~~~~~~~~~~~~~~~~~~~~

``examples/sqd/mm_tip3p_fixtures.json`` holds six registered TIP3P water fixtures.
Before each fixture runs, a geometry gate checks the TIP3P water model:

- Each O–H bond length is within 0.01 Å of the TIP3P value.
- Each H–O–H angle is within 0.5° of the TIP3P value.
- The minimum QM–MM distance is greater than 1.5 Å.

A fixture that fails the gate stops the run with ``ValueError``.
Each fixture runs in the ``"diagonal"`` and ``"full_oneelectron"`` embedding modes.
Run the benchmark from the checkout root:

.. code-block:: bash

   export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
   uv run --no-sync python -m examples.sqd.mm_tip3p_benchmark --output <new-dir>

The run writes ``report.json`` and ``summary.md`` to the new directory.

The full-vs-diagonal energy shift reaches 1 mHa or more only for near-contact
configurations. A separate set of typical solvation-shell configurations gave
median shifts of 0.31–0.37 mHa.

SQD Monte Carlo solvation
~~~~~~~~~~~~~~~~~~~~~~~~~

``q2m3.solvation.run_sqd_solvation`` runs Metropolis Monte Carlo with TIP3P waters.
Every step calls SQD for the QM region with the current MM point charges.
``SQDSolvationConfig`` holds the settings. The defaults are 8 waters, 500 steps,
300 K and ``embedding_mode="full_oneelectron"``. The ``sqd`` extra provides the
solver. See :doc:`/api-reference/solvation` for signatures.

The acceptance energy is ``E_sqd + E_mm(sol-sol) + E_LJ(QM-MM)``:

- ``E_sqd`` is the SQD energy of the QM region in the MM point-charge field.
- ``E_mm(sol-sol)`` is the MM energy between the waters.
- ``E_LJ(QM-MM)`` is a QM–MM Lennard-Jones term with Lorentz–Berthelot rules.

The QM–MM Lennard-Jones term reuses the TIP3P water parameters. A QM oxygen
atom gets the TIP3P oxygen parameters. QM hydrogen atoms have no
Lennard-Jones site. These parameters are not fitted to the solute. Structural
results therefore describe this model only. A solute without a Lennard-Jones
site, such as H₂, fails ``SQDSolvationConfig.validate()``.

By default, every step must sample the full CI space of the active space.
In this domain SQD is equivalent to exact diagonalization. A step with a
smaller subspace raises ``SubspaceDomainError``. Set
``allow_partial_subspace=True`` to accept such steps. The result field
``provenance["domain"]`` records ``full_subspace_exact_diagonalization`` or
``partial_subspace``.

SQD Monte Carlo runs only on Linux x86_64. ``SQDSolvationConfig.validate()``
rejects the run unless ``OMP_NUM_THREADS``, ``MKL_NUM_THREADS`` and
``OPENBLAS_NUM_THREADS`` are all 1. Set them before Python starts. The H₃O⁺
example uses a (4e, 4o) STO-3G active space with 8 waters at 300 K:

.. code-block:: bash

   export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
   uv run --no-sync python -m examples.sqd.h3o_sqd_mc --output <new-dir>

The default 500 steps take about 20 minutes on a single core. The peak memory
of the process tree was about 1.2 GB. Use ``--steps`` and ``--seed`` to change
the run. The run writes ``summary.md`` and ``result.json``.

Polarizable embedding and Monte Carlo ensembles
-----------------------------------------------

``q2m3.sqd.run_sqd_embedded`` solves the QM active space in an MM environment.
It iterates until the density and the environment response are
self-consistent. ``model="point_charge"`` uses fixed MM charges.
``model="pe"`` uses polarizable embedding through cppe. The induced dipoles of
the environment then respond to the QM density. ``SQDSolvationConfig`` accepts
the same ``model``, ``frame`` and ``solvent`` choices for Monte Carlo runs.
See :doc:`/api-reference/sqd`, :doc:`/api-reference/environment` and
:doc:`/api-reference/solvation` for signatures.

Install the ``pe`` extra together with the ``sqd`` extra:

.. code-block:: bash

   uv sync --frozen --extra sqd --extra pe

The ``pe`` extra installs ``cppe>=0.3.4`` and ``packaging``. ``import q2m3``
and ``q2m3.environment`` work without it. Only ``model="pe"`` needs cppe.

Scope:

- The packaged PE water is ``PE_WATER_PNA6W1`` in ``q2m3.environment``. Its
  parameters come from a third-party file under LGPL-3.0. The package data
  directory holds the source note and the license text.
- The solvent–solvent term always uses the classical site charges. The PE
  quantum term subtracts only the environment-only polarization.
- In ``run_sqd_embedded``, a QM–MM distance below 1.2 times the sum of the
  covalent radii raises ``ValueError``. Monte Carlo runs check this only when
  the configuration selects the embedded route. There, such a trial move counts
  as a rejected move, and an initial configuration that fails the check raises
  ``ValueError``.
- On the embedded route, Monte Carlo raises ``ActiveSpaceSwitchError`` after
  the loop when the active-space overlap of a step with the last accepted state
  is below 0.9. An overlap from 0.9 to below 0.999 emits a ``RuntimeWarning``.

Full subspace status and baselines:

- ``EmbeddedSQDResult.full_subspace`` records whether the final determinant
  set spans the full CI space of the active space. Only in that case is the
  SQD energy equal to the exact CASCI energy.
- A smaller set raises ``SubspaceDomainError`` unless
  ``allow_partial_subspace=True``. The SQD energy is then a variational
  estimate, not an exact CASCI energy.
- For SQD, ``e_t0`` is the exact CASCI energy at the last-step integrals. The
  field ``residual`` is ``e_solver - e_t0``. Neither term contains the PE
  correction. ``total_energy`` contains it. Compare ``e_solver`` with
  ``e_t0``, not ``total_energy`` with ``e_t0``.
- For a partial subspace, ``baseline_energy``, ``baseline_tier`` and
  ``baseline_method`` give the reference-ladder baseline, for example the
  selected-CI tier ``T1``. Report it with ``e_t0``, the residual and the seed.

Reference ensemble result. The project ran a preregistered study with pyridine
(6-31G*, (6e, 6o) active space, neutral) and 8 ``PE_WATER_PNA6W1`` waters,
``frame="relaxed"``. Each model ran 500 Monte Carlo steps for each of the MC
seeds 42–46 with SQD seed 0, and ``ensemble_summary`` used ``n_equil=100``:

- The PE mean minus the point-charge mean was −7.780 mHa. Two combined
  between-seed standard errors were 8.720 mHa. The difference is therefore
  not significant for this ensemble.
- 4 of the 10 trajectories drifted monotonically. The 100-step equilibration
  segment may be too short. Every per-seed block standard error returned
  ``series_too_short``.
- Every run used a partial subspace for pyridine.

The result applies only to this system, these seeds and this run length. The
study scripts and trajectories are not published. The study makes no claim of
quantum advantage.

Known limits:

- One PE Monte Carlo trajectory of 500 steps took about 10 000–11 000 s. The
  peak memory of the process tree was about 4.4 GB. The same point-charge run
  took about 4 400 s and about 1.5 GB. Ten runs shared one machine, so these
  times include contention.
- The parent process RSS of a long PE trajectory grows by about 2.8 MB per
  step.
- The memory guard for the reference comparison counts the parent process
  memory about three times. It can therefore reject a run that would fit.
- ``SQDMCResult.sqd_results`` and ``StepResult.sqd_result`` keep at most 256
  points of each ``unique_dets_vs_shots`` curve.

Density fitting for embedded runs
---------------------------------

``run_sqd_embedded`` uses exact two-electron integrals by default. Pass
``integrals=IntegralSpec.density_fitting()`` to fit the reference SCF, the core
field and the active-space integrals. Density fitting shortens the calculation of
large systems, but it uses more memory. Use exact integrals when memory is the
limit. SQD Monte Carlo has no option for density fitting.

This example runs in vacuum:

.. code-block:: python

   from q2m3.interfaces.embedded_frame import ActiveSpaceSpec, IntegralSpec
   from q2m3.molecule import MoleculeConfig
   from q2m3.sqd import run_sqd_embedded

   water = MoleculeConfig(
       name="H2O", symbols=["O", "H", "H"],
       coords=[[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]],
       charge=0, active_electrons=4, active_orbitals=4, basis="6-31g*",
   )
   options = dict(
       active=ActiveSpaceSpec.contiguous(4, 4),
       environment=None, model=None, frame="vacuum", solver="casci",
   )
   exact = run_sqd_embedded(water, **options)
   fitted = run_sqd_embedded(
       water, integrals=IntegralSpec.density_fitting(), **options
   )
   assert exact.input.integrals == IntegralSpec.exact()
   assert fitted.input.integrals.auxbasis == "def2-universal-jkfit"
   assert fitted.resource_domain == (96, 24)
   assert fitted.errors["integral_approximation"] is None
   print(fitted.timings_s["reference_scf"], fitted.wall_s)

The default auxiliary basis is ``def2-universal-jkfit``. q2m3 checks that the
basis is known and covers every element. It does not check the purpose of the
basis. Use a set for Coulomb and exchange fitting (JK-fit).

.. warning::

   Do not subtract the total energy of a fitted run from the total energy of an
   exact run. The two energies contain different integral errors. For the dimer
   below, the total SCF energies differ by 0.99 mHa. Use one integral method and
   one auxiliary basis for all terms of an energy difference.

Measured example. The system is one modeled dimer with 438 AO in 6-31G*. The
geometry is not a crystal structure, so do not use its energies for scientific
conclusions. Each run used one thread and ran once:

.. list-table::
   :header-rows: 1

   * - Quantity
     - Exact
     - Density fitting
   * - SCF time
     - 513.7 s
     - 127.0 s
   * - Peak memory
     - 174 MB
     - 2917 MB

- The ratio of the SCF times was 4.04. Three other runs of the study ran at the
  same time as the fitted run. The exact run was the only run of the study at its
  time.
- The peak memory of the exact run covers the SCF only. The value of the fitted
  run covers the process tree of the complete call.
- With the default auxiliary basis, the counterpoise-corrected HF interaction
  energy differed from the exact value by 0.027 kcal/mol. With the
  Coulomb-fitting set ``weigend``, the difference was 0.076 kcal/mol.

These values describe this dimer only. They do not give an error bound or a speed
for other systems.

A run must fit in one of these measured boxes. Only polarizable (PE) sites count
as sites. Point charges do not count:

.. list-table::
   :header-rows: 1

   * - Integrals
     - Maximum AO
     - Maximum PE sites
   * - Exact or fitted
     - 96
     - 24
   * - Exact or fitted
     - 112
     - 3
   * - Fitted only
     - 438
     - 0

A run outside every box raises ``ResourceModelDomainError`` before the SCF. The
438 AO box does not permit PE sites. An exact run also raises this error when the
memory of the process tree reaches 12288 MB. A fitted run also raises
``ResourceModelDomainError`` in these cases:

- The estimated size of the three-center tensor is above 2960 MB.
- The memory of the process tree plus the estimated increment reaches the cap. The
  cap is 12288 MB for ``"hf"`` and ``"casci"``. For ``"sqd"``, it is the smallest
  of ``ReferenceConfig.rss_budget_mb``, the available memory and 8192 MB.
- PySCF stored the tensor on disk. q2m3 can detect this only after the SCF.

An auxiliary basis that is unknown, or that does not cover every element, raises
``ValueError``.

The memory estimate covers only the construction of the reference frame. It does
not include the SQD worker process. The complete call can therefore use more memory
than the estimate. The SQD supervisor applies its own limit.

Embedded result documents
-------------------------

``EmbeddedSQDResult`` records the inputs that took effect, the stage times, the
package versions and the error terms. ``write_embedded_result`` writes this record
as JSON. This code continues the previous example:

.. code-block:: python

   from q2m3.sqd.embedded_contract import read_embedded_result, write_embedded_result

   write_embedded_result(fitted, "water-embedded.json")
   document = read_embedded_result("water-embedded.json")
   assert document["schema_version"] == "embedded.result.v1"
   assert document["total_energy"] == fitted.total_energy
   assert document["input"]["integrals"]["method"] == "density_fitting"
   print(document["null_reasons"]["errors.integral_approximation"])

Read the fields as follows:

- ``resource_domain`` is the measured box that holds the run, as (maximum AO,
  maximum PE sites). It describes resources only. It does not mean that the error
  of the energy was validated.
- ``errors`` has six terms. Only ``solver`` can have a value, and only for
  ``solver="sqd"``. The other terms are ``None`` because the run does not estimate
  them. ``None`` does not mean that the error is zero.
- ``null_reasons`` gives the reason of each null value by path, for example
  ``errors.basis``.
- ``timings_s`` gives the wall time of each stage. For SQD,
  ``sqd_result.timings_s`` divides the step that sampled the final determinant set.
- ``input.cell`` is always ``None``. Periodic systems are not supported, and any
  other ``cell`` value raises ``NotImplementedError``.

``read_embedded_result`` returns the checked document as a dictionary. It does not
rebuild an ``EmbeddedSQDResult``. Arrays are nested lists. The reader raises
``ValueError`` for these files:

- The text is not UTF-8, is not strict JSON or is nested too deeply.
- An object has a duplicate key.
- A number is not finite or is outside the float range.
- A required field is missing, or a schema version is unknown.
- The integral choice is invalid, or an SQD input is null for an SQD run.
- A null value has no reason, or a reason belongs to a value that is not null.

The check accepts additional fields. It does not check the types of all values, and
it does not compare fields that occur twice, such as ``solver`` and
``input.solver``.

``write_embedded_result`` applies the same check before it writes. If the function
raises an exception, an existing file at the path keeps its content.

Checkpoints and resumed runs
----------------------------

.. versionadded:: 0.7.0

``run_sqd_embedded_checkpointed`` runs ``run_sqd_embedded`` and saves each completed
step in a directory. A later process can continue the run. The function takes the
directory first. The other arguments and the result are those of
``run_sqd_embedded``.

This example starts a run, resumes it and reads its record. It needs the ``sqd`` and
``pe`` extras:

.. code-block:: python

   import numpy as np

   from q2m3.environment import PE_WATER_PNA6W1, MMEnvironment, PlacedMolecule
   from q2m3.interfaces.embedded_frame import ActiveSpaceSpec
   from q2m3.molecule import MoleculeConfig
   from q2m3.sqd import read_embedded_checkpoint, run_sqd_embedded_checkpointed

   hydrogen = MoleculeConfig(
       name="H2", symbols=["H", "H"],
       coords=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
       charge=0, active_electrons=2, active_orbitals=2, basis="6-31g",
   )
   water = PlacedMolecule(PE_WATER_PNA6W1, np.eye(3), np.array([0.0, 3.0, 0.4]))
   options = dict(
       active=ActiveSpaceSpec.contiguous(2, 2),
       environment=MMEnvironment((water,)),
       model="pe", frame="relaxed", solver="casci",
   )
   directory = "h2-water.checkpoint"

   # Start the run. The same call resumes it when the directory holds a part of it.
   first = run_sqd_embedded_checkpointed(directory, hydrogen, **options)
   again = run_sqd_embedded_checkpointed(directory, hydrogen, **options)
   assert again.total_energy == first.total_energy
   assert again.timings_s["solver"] is None  # the second call calculated no step

   record = read_embedded_checkpoint(directory)["relaxed"]
   print(record.status, record.head["detail"])
   for stage in record.stages:
       for step in stage.steps:
           print(stage.label, step.output.e_total, step.wall_s, step.session)

To resume a run after an interrupt, start the same program again. The function
reads the reference frames and the saved steps. It calculates only the missing steps.
Only ``model="pe"`` iterates. With another model, each reference frame has one step.

``read_embedded_checkpoint`` returns one record for each reference frame. It takes no
lock, writes no file and calculates nothing. Read both fields of the end of a run:

- ``record.status`` is ``converged``, ``max_steps`` or ``failed``. It is ``None`` when
  the program did not end.
- ``record.head["detail"]`` is not ``None`` when the run gave no valid result. This is
  possible also with the status ``converged``.

``read_v1_result`` reads a file of ``write_embedded_result`` as a
:class:`~q2m3.tcsir.Result`. Such a file does not hold the steps, so it cannot resume
a run.

Times of a resumed run
~~~~~~~~~~~~~~~~~~~~~~

After a resume, ``timings_s`` and ``wall_s`` of the result cover only the current call.
They do not include the steps that earlier calls calculated. When the current call
calculated no step, ``timings_s["solver"]`` is ``None``. The times in
``result.sqd_result`` are different. They belong to the call that calculated the step.

Only the execution record shows which call calculated each step. ``step.session`` is
the number of that call, from 0. Two calls in one process have different numbers. A
call that writes no file has no number. ``step.wall_s`` is the time of that step.

Rejected runs
~~~~~~~~~~~~~

A rejection raises :class:`~q2m3.tcsir.TcsirError`. Its ``reason`` is a stable code. The
text of the message can change between releases. This code continues the previous
example:

.. code-block:: python

   from q2m3.tcsir import TcsirError

   try:
       run_sqd_embedded_checkpointed(directory, hydrogen, **{**options, "solver": "hf"})
   except TcsirError as error:
       assert error.reason == "request_mismatch"
       print(error)

.. list-table::
   :header-rows: 1

   * - Reason code
     - Meaning for a checkpointed run
   * - ``request_mismatch``
     - The directory holds a run with other arguments or another reference frame.
   * - ``software_mismatch``
     - The version of a compared package or a source file of ``q2m3`` changed. The limits
       below list the compared packages.
   * - ``locked``
     - Another run has the directory open, or its lock file was removed.
   * - ``state_mismatch``
     - The program did not repeat a saved step bit for bit, or a file belongs to another
       run or place.
   * - ``missing_step``
     - A step file is missing.
   * - ``missing_field``
     - A file or an entry of a file is missing.
   * - ``unknown_version``
     - This version of q2m3 cannot read the format of a file.
   * - ``corrupt``
     - A file is damaged or cannot be decoded.
   * - ``non_finite``
     - An argument contains NaN or an infinite number.

:doc:`/api-reference/tcsir` lists all reason codes. Errors of ``run_sqd_embedded``, for
example ``PELoopConvergenceError``, do not change.

Limits of checkpoints
~~~~~~~~~~~~~~~~~~~~~

- One directory holds one run. When the directory holds a reference frame that the call
  does not use, the call is rejected with ``request_mismatch``. Use a new directory for
  each run.
- A call that fails before its first step can already occupy its directory. An unknown
  basis name is an example. The call with the corrected arguments is then rejected with
  ``request_mismatch``. Use a new directory for it.
- The program compares the versions of ``q2m3``, ``numpy``, ``scipy`` and ``pyscf``. It
  also compares ``cppe`` for ``model="pe"``. It also compares ``ffsim`` and
  ``qiskit-addon-sqd`` for ``solver="sqd"``. It does not compare other packages, for
  example ``jax``, ``jaxlib`` and ``qiskit``. Keep the environment until the run ends.
- An old checkpoint cannot resume after a source file of ``q2m3`` changed. This is
  also true for a change of a comment. Keep the source until the run ends.
- The program calculates the source digest when it imports
  ``q2m3.sqd.embedded_checkpoint``. It does not find an edit between the import of
  another ``q2m3`` module and this import. Start a new process after each edit.
- Do not copy a checkpoint directory during a run. A copy tool in the same process
  releases the lock until the next write. Another run can then open the directory.
- The file system of a checkpoint must support hard links. Network file systems were
  not tested.
- An SQD run needs one BLAS thread. This is also true for a resume. Another number of
  threads raises ``ValueError``. HF and CASCI runs can continue with another number of
  threads. If a saved step does not repeat bit for bit, the run stops with
  ``state_mismatch``.
- Simultaneous calls of ``run_sqd_embedded`` and ``run_sqd_embedded_checkpointed`` in
  different threads were tested only for ``model="pe"`` with ``solver="hf"`` or
  ``solver="casci"``. Each checkpointed call had a different directory. Simultaneous SQD
  calls and simultaneous calls with the same directory were not tested.
- The basis and the auxiliary basis must be names that PySCF supplies. A basis file
  raises ``ValueError``, because the record cannot show the content of the file. A name
  that PySCF finds in ``USER_BASIS_ALIAS`` or ``USER_GTH_ALIAS`` of its configuration
  also raises ``ValueError``, because it names a file.
- PySCF can read a basis that it does not have from the package ``basis_set_exchange``.
  The program does not compare the version of this package. Do not change the package
  before the run ends.
- The record does not hold the settings of PySCF. The program cannot find a change of
  the PySCF configuration file, or of a PySCF value that your program sets. A resume can
  then return an old result. Do not change these settings before the run ends.
- A process that is killed during a write can leave a temporary file. The file is in the
  directory of the file that the process wrote. Its name is ``.<file>.<32 digits>.tmp``,
  for example ``.000000.step.<32 digits>.tmp``. The digits are hexadecimal. The program
  ignores these files and does not remove them. You can remove them when no process uses
  the checkpoint directory. This is also true for the directory of a ``TaskStore``.

Reusable tasks
--------------

.. versionadded:: 0.7.0

``q2m3.tcsir`` supplies the records and the executor of these checkpoints. You can use
it for your own calculations. A ``Task`` declares one calculation: its kind, method,
version, input and function. ``TaskStore`` calculates only the tasks that have no
usable result.

This example has two tasks. The first one iterates and can resume. It needs no extra:

.. code-block:: python

   import numpy as np

   from q2m3.tcsir import Execution, Result, Task, TaskStore, checkpoint_directory


   class NumberCodec:
       """File form of a step output that is one number."""

       version = "example.number.v1"

       @staticmethod
       def encode(output):
           return output, {}

       @staticmethod
       def decode(meta, arrays):
           return meta


   def square_root(config, needs):
       directory = checkpoint_directory()
       if directory is None:
           execution = Execution()  # stays in memory
       else:
           execution = Execution.open(
               directory, problem=config, request={"method": "newton"},
               codec=NumberCodec, software={"example": "1"},
           )
       try:
           steps, status = execution.iterate(
               "newton",
               {"x": np.array(config["start"])},
               step=lambda state: float((state["x"] + config["square"] / state["x"]) / 2),
               advance=lambda state, output: {"x": np.array(output)},
               stop=lambda steps: abs(steps[-1].output ** 2 - config["square"]) < 1e-12,
               max_steps=50,
           )
           execution.finish(status)
       finally:
           execution.close()
       return Result(execution.id, status, {"root": steps[-1].output})


   def double(config, needs, root):
       return Result("double", "converged", {"value": 2 * root.values["root"]})


   root = Task("root", "newton", "1", {"square": 2.0, "start": 1.0}, square_root)
   doubled = Task("double", "product", "1", {}, double, reads=((root, ("root",)),))

   store = TaskStore("tasks.checkpoint")
   print([(line.task.kind, line.action) for line in store.plan(doubled, ["value"])])
   result = store.run(doubled, ["value"])
   assert abs(result.values["value"] - 2 * 2**0.5) < 1e-12

   store.run(doubled, ["value"])  # reads the stored result
   assert store.computed == {"root": 1, "double": 1}

   in_memory = TaskStore().run(doubled, ["value"])  # writes no file
   assert in_memory.values["value"] == result.values["value"]

``store.plan`` lists the action for each task. It calls no function. The actions are
``reuse``, ``backfill`` and ``compute``.

``TaskStore`` keeps the results in memory only. A new process calls the functions
again. Each function then continues from its saved steps.

``checkpoint_directory()`` returns ``None`` when the store has no directory. The function
must then use ``Execution()``, which stays in memory. The value is also ``None``
outside a calculation function and in a thread that the function started.

Changes that the program cannot find
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

One kind, method and version belongs to one function. A changed function with the old
version is rejected with ``method_conflict``. A calculation function must use only its
arguments. The program cannot find these three changes:

- The function reads an external variable that the task does not declare. Put each
  input in ``config`` or ``reads``.
- A helper function that the function calls has changed. Increase the version of the
  method.
- A value in the closure of the function has changed. The function inside a decorator
  is such a value. Increase the version of the method.

In these cases, the store can return an old result, or an old step can be used.

Limits of tasks and executions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Call ``close()`` when an execution ends. Without it, the directory stays locked until
  the process ends.
- An execution cannot resume when the program caught an error of a middle stage and
  then ran another stage. The resume is rejected with ``state_mismatch``.
- ``run_sqd_embedded`` also takes its executions from ``execution_factory`` when you call
  it in such a block. One execution can run the loop of one reference frame in one call
  only. Another call or another frame on the same execution raises ``RuntimeError``.
  Supply a new execution for each call. With ``report_frame_loss=True``, supply a new one
  for each of the two frames. Without a factory, the executions stay in memory.
- ``Task.config`` cannot contain a ``MappingProxyType``. Convert it to a ``dict`` first.
- Two versions of Python give different function digests. The store rejects a task file
  of another version with ``software_mismatch``.

Reduced models and closure declarations
---------------------------------------

.. versionadded:: 0.7.0

A reduced operator can lose a part of its full model. ``q2m3.tcsir`` records this
relation as a ``Reduction``. ``q2m3.exciton`` requires the declaration of each operator
that it propagates. See :doc:`/api-reference/exciton` for an example.

- ``closed``: the full operator does not lead out of the selected states, within the
  tolerance.
- ``leaky``: the full operator leads out of the selected states.
- ``unknown``: nobody checked the relation. The declaration gives the reason.

``check_closure`` makes the first two declarations. A request for populations of the
full model is rejected with ``not_closed`` when an operator is not ``closed``. Without
such a request, the populations belong to the reduced model only.

Obey these rules:

- The leakage norm is not an error bound of a population. Do not report it as an
  accuracy.
- When you change the basis of the full space, change the basis name in the axis
  declaration. The program cannot find a change that the axes do not declare.
- Use one projection basis for all operators of a sequence. The declaration of a
  sequence with different projection bases is ``unknown``.
