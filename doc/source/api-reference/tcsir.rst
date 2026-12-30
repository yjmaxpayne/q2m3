TCSIR API
=========

.. versionadded:: 0.7.0

``q2m3.tcsir`` holds the records and the executor of resumable calculations. It
depends only on the standard library and NumPy. It needs no optional extra. It
needs a POSIX system, also when an execution stays in memory.

Import all names on this page from ``q2m3.tcsir``. See :doc:`/user-guide/sqd` for
examples and for the limits of checkpoints, tasks and closure declarations.

Reason Codes
------------

A rejection raises ``TcsirError``. Test its ``reason``, not its message. ``REASONS`` is
the set of all codes:

.. list-table::
   :header-rows: 1

   * - Group
     - Reason codes
   * - Files and executions
     - ``corrupt``, ``unknown_version``, ``missing_step``, ``missing_field``,
       ``state_mismatch``, ``request_mismatch``, ``software_mismatch``,
       ``method_conflict``, ``locked``, ``not_converged``
   * - Batches and snapshots
     - ``batch_conflict``, ``duplicate_key``, ``duplicate_time``
   * - Tensors
     - ``non_finite``, ``shape``, ``unknown_unit``, ``unit``, ``convention``,
       ``axis_space``, ``axis_sector``, ``axis_basis``, ``axis_size``, ``axis_labels``,
       ``missing_zero``, ``unknown_zero``, ``missing_reason``, ``source_mismatch``
   * - Reductions
     - ``missing_reduction``, ``missing_evidence``, ``not_closed``,
       ``invalid_projection``

.. autoexception:: q2m3.tcsir.TcsirError
   :show-inheritance:

Tasks
-----

A task store calculates only the tasks that have no usable result.

.. autoclass:: q2m3.tcsir.Task
   :members:

.. autoclass:: q2m3.tcsir.Planned
   :members:

.. autoclass:: q2m3.tcsir.TaskStore
   :members:

.. autofunction:: q2m3.tcsir.checkpoint_directory

.. autofunction:: q2m3.tcsir.function_id

Executions
----------

An execution records each step of an iteration. ``Execution()`` stays in memory.
``Execution.open`` uses a directory.

.. autoclass:: q2m3.tcsir.Execution
   :members:

.. autoclass:: q2m3.tcsir.Step
   :members:

.. autoclass:: q2m3.tcsir.Stage
   :members:

.. autoclass:: q2m3.tcsir.Codec
   :members:

.. autoclass:: q2m3.tcsir.ExecutionRecord
   :members:

.. autofunction:: q2m3.tcsir.read_execution

.. autofunction:: q2m3.tcsir.execution_factory

.. autofunction:: q2m3.tcsir.execution_scope

.. autofunction:: q2m3.tcsir.current_execution

.. autofunction:: q2m3.tcsir.prepare

Results, Batches and Snapshots
------------------------------

.. autoclass:: q2m3.tcsir.Result
   :members:

.. autofunction:: q2m3.tcsir.collect

.. autoclass:: q2m3.tcsir.Batches
   :members:

.. autoclass:: q2m3.tcsir.Snapshot
   :members:

.. autofunction:: q2m3.tcsir.merge_snapshots

Tensors
-------

A tensor declares its axes, unit, convention, energy zero and source.
``ENERGY_UNITS`` maps each energy unit to its value in hartree. Its keys are
``hartree``, ``eV`` and ``cm^-1``.

.. autoclass:: q2m3.tcsir.Axis
   :members:

.. autoclass:: q2m3.tcsir.EnergyZero
   :members:

.. autoclass:: q2m3.tcsir.Tensor
   :members:

.. autofunction:: q2m3.tcsir.check_axes

.. autofunction:: q2m3.tcsir.contract

.. autofunction:: q2m3.tcsir.absolute_energies

.. autofunction:: q2m3.tcsir.array_id

.. autofunction:: q2m3.tcsir.tensor_id

.. autoclass:: q2m3.tcsir.SourceRecord
   :members:

.. autofunction:: q2m3.tcsir.check_source

.. autofunction:: q2m3.tcsir.write_tensor

.. autofunction:: q2m3.tcsir.read_tensor

Closure Declarations
--------------------

The leakage norm is not an error bound of a population.

.. autoclass:: q2m3.tcsir.Reduction
   :members:

.. autofunction:: q2m3.tcsir.check_closure

.. autofunction:: q2m3.tcsir.merge_reductions

Recipes and Sealed Files
------------------------

.. autofunction:: q2m3.tcsir.canonical

.. autofunction:: q2m3.tcsir.typed

.. autofunction:: q2m3.tcsir.recipe_id

.. autofunction:: q2m3.tcsir.write_sealed

.. autofunction:: q2m3.tcsir.read_sealed
