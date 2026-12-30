Exciton API
===========

.. versionadded:: 0.7.0

``q2m3.exciton`` applies :doc:`tcsir` to single-excitation models of site energies and
couplings. It imports a site matrix, checks its declarations and propagates a state.
It needs no optional extra.

This interface is experimental. It can change in a later release.

Scope:

- An import compares the matrix with a registration of its source. Make the
  registration from a separate reading. The check cannot find an error of the source.
- ``propagate`` needs a reduction for each operator. Without ``full_model``, the
  populations belong to the reduced model.
- With ``full_model``, each operator must be ``closed`` within 1e-6 cm^-1. Otherwise, the
  request is rejected.
- The leakage norm is not an error bound of a population.
- When you change the basis of the full space, change the basis name of its axes. The
  program cannot find a change that the axes do not declare.
- A synthetic sequence of site matrices tests the program. Its populations do not
  predict energy transfer in a real complex.

This example imports a matrix, checks its closure and propagates a state:

.. code-block:: python

   import numpy as np

   from q2m3.exciton import import_site_matrix, propagate, site_axes
   from q2m3.tcsir import (
       Axis, EnergyZero, Snapshot, SourceRecord, TcsirError, Tensor, array_id, check_closure
   )

   labels = ("site1", "site2")
   zero = EnergyZero("reference", "ground state of the example")

   # Register the source from a separate reading. Then import the matrix.
   registered = np.array([[100.0, 20.0], [20.0, 0.0]])
   record = SourceRecord(
       "effective_hamiltonian", site_axes(labels), "cm^-1", "", zero, array_id(registered)
   )
   sites = import_site_matrix(
       np.array([[100.0, 20.0], [20.0, 0.0]]),
       labels, "cm^-1", zero, "example input", record, "effective_hamiltonian",
   )


   def checked(coupling):
       """Compare the sites with a full model that has one more state."""
       axes = (Axis("model", 3, "model-bra"), Axis("model", 3, "model-ket"))
       matrix = np.array([[100.0, 20.0, 0.0], [20.0, 0.0, coupling], [0.0, coupling, 900.0]])
       full = Tensor("full_hamiltonian", matrix, axes, "cm^-1", "example input", zero=zero)
       basis = Tensor(
           "projection", np.eye(3)[:, :2], (axes[1], sites.axes[1]), "dimensionless", "example input"
       )
       return check_closure(full, basis, sites, tolerance=1e-6)


   closed, leaky = checked(0.0), checked(5.0)
   assert (closed.reduction.kind, leaky.reduction.kind) == ("closed", "leaky")
   assert abs(leaky.reduction.leakage - 5.0) < 1e-9  # cm^-1, not an error of a population

   start = np.array([1.0, 0.0])


   def frames(operator):
       return [Snapshot(number, 10.0 * number, operator) for number in range(3)]


   # Without full_model, the populations belong to the reduced model.
   reduced = propagate(frames(leaky), start, 10.0, "fs")
   assert reduced.populations.shape == (3, 2)
   assert reduced.reduction.kind == "leaky"

   propagate(frames(closed), start, 10.0, "fs", full_model=closed.reduction.model)
   try:
       propagate(frames(leaky), start, 10.0, "fs", full_model=leaky.reduction.model)
   except TcsirError as error:
       assert error.reason == "not_closed"

Functions
---------

.. autofunction:: q2m3.exciton.site_axes

.. autofunction:: q2m3.exciton.import_site_matrix

.. autofunction:: q2m3.exciton.assemble

.. autofunction:: q2m3.exciton.shift_sites

.. autofunction:: q2m3.exciton.controlled_phase

.. autofunction:: q2m3.exciton.propagate

.. autofunction:: q2m3.exciton.sequence_reduction

.. autofunction:: q2m3.exciton.operators_id

.. autofunction:: q2m3.exciton.declare

Result
------

.. autoclass:: q2m3.exciton.Propagation
