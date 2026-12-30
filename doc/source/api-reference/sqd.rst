SQD API
=======

The SQD API is optional. Install it with ``uv sync --frozen --extra sqd``.
Configuration and result contracts remain importable without the optional
sampling backend. Workflow functions load on access when the environment contains
``ffsim`` and ``qiskit-addon-sqd``.

Public Workflows
----------------

.. autofunction:: q2m3.sqd.orchestrator.run_sqd

.. autofunction:: q2m3.sqd.orchestrator.run_sqd_from_integrals

Embedded Active-Space Workflow
------------------------------

``run_sqd_embedded`` solves the QM active space in an MM environment until the
density and the environment response are self-consistent. The ``model``
argument selects vacuum (``None``), MM point charges (``"point_charge"``) or
polarizable embedding (``"pe"``). The ``solver`` argument selects ``"hf"``,
``"casci"`` or ``"sqd"``. ``model="pe"`` needs the ``pe`` extra:
``uv sync --frozen --extra sqd --extra pe``. A loop that does not converge
raises :class:`~q2m3.sqd.exceptions.PELoopConvergenceError`. The Exceptions
section below lists it.

.. autofunction:: q2m3.sqd.embedded.run_sqd_embedded

The ``active`` argument takes an ``ActiveSpaceSpec`` from
``q2m3.interfaces.embedded_frame``.

.. autoclass:: q2m3.interfaces.embedded_frame.ActiveSpaceSpec
   :members: contiguous, avas

The ``integrals`` argument takes an ``IntegralSpec`` from the same module. The
default is ``IntegralSpec.exact()``. See :doc:`/user-guide/sqd` for the measured
domain and the memory limits of density fitting.

.. autoclass:: q2m3.interfaces.embedded_frame.IntegralSpec
   :members: exact, density_fitting

.. autoclass:: q2m3.sqd.embedded.EmbeddedSQDResult

Embedded Result Documents
-------------------------

Import these names from ``q2m3.sqd.embedded_contract``. The functions convert an
``EmbeddedSQDResult`` to an ``embedded.result.v1`` document and check it. The reader
returns the document, not a result object.

.. autoclass:: q2m3.sqd.embedded_contract.EmbeddedInput

.. autofunction:: q2m3.sqd.embedded_contract.embedded_document

.. autofunction:: q2m3.sqd.embedded_contract.check_embedded_document

.. autofunction:: q2m3.sqd.embedded_contract.write_embedded_result

.. autofunction:: q2m3.sqd.embedded_contract.read_embedded_result

Checkpointed Embedded Runs
--------------------------

These functions save the steps of ``run_sqd_embedded``, resume a run and read its
record. A rejection raises :class:`~q2m3.tcsir.TcsirError`. See :doc:`/user-guide/sqd`
for an example, the reason codes and the limits.

.. autofunction:: q2m3.sqd.embedded_checkpoint.run_sqd_embedded_checkpointed

.. autofunction:: q2m3.sqd.embedded_checkpoint.read_embedded_checkpoint

.. autofunction:: q2m3.sqd.embedded_checkpoint.read_v1_result

Configuration Contracts
-----------------------

.. autoclass:: q2m3.sqd.LUCJConfig
   :members:

.. autoclass:: q2m3.sqd.ReferenceConfig
   :members:

.. autoclass:: q2m3.sqd.SQDConfig
   :members:

.. autoclass:: q2m3.sqd.IntegralContext
   :members:

.. autoclass:: q2m3.sqd.CCSDSeed
   :members:

Result Contracts
----------------

See :doc:`sqd-results` for field units and absence rules.

.. autoclass:: q2m3.sqd.SQDResult
   :members:

.. autoclass:: q2m3.sqd.ReferenceResult
   :members:

.. autoclass:: q2m3.sqd.ReferenceAttempt
   :members:

.. autoclass:: q2m3.sqd.T1Residual
   :members:

.. autoclass:: q2m3.sqd.T2Diagnostics
   :members:

Authenticated Integral Assembly
-------------------------------

These lower-level producers create the provenance records required by
``run_sqd_from_integrals``. The integral tensor uses real chemist ordering.
The solver adds ``e_core`` exactly once.

.. autoclass:: q2m3.sqd.integrals.IntegralData
   :members:

.. autofunction:: q2m3.sqd.integrals.build_integrals

.. autofunction:: q2m3.sqd.integrals.hamiltonian_id

.. autofunction:: q2m3.sqd.ansatz.build_ccsd_seed

.. autofunction:: q2m3.sqd.ansatz.build_ccsd_seed_from_integrals

Result Transport
----------------

These functions encode frozen SQD records as tagged tuples that pickle
without custom reducers, and rebuild them in another process.

.. autofunction:: q2m3.sqd.transport.encode_result

.. autofunction:: q2m3.sqd.transport.decode_result

Resource Policy
---------------

.. autofunction:: q2m3.sqd.resources.estimate_rss_mb

.. autofunction:: q2m3.sqd.resources.guard_allocation

.. autofunction:: q2m3.sqd.resources.load_resource_model

Exceptions
----------

.. automodule:: q2m3.sqd.exceptions
   :members:
   :show-inheritance:

``q2m3.sqd`` also exports two exceptions of the polarizable-embedding backend.
They are defined in ``q2m3.interfaces.polarizable_embedding``.

.. autoclass:: q2m3.interfaces.polarizable_embedding.FrameConvergenceError
   :show-inheritance:

.. autoclass:: q2m3.interfaces.polarizable_embedding.InducedDipoleConvergenceError
   :show-inheritance:
