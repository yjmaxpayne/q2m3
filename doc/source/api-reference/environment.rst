Environment API
===============

``q2m3.environment`` holds the MM environment data model. A solvent species
holds two charge sets. Classical site charges give the solvent–solvent term.
Optional polarizable-embedding (PE) parameters give the QM–MM charges, the
higher multipoles and the polarizabilities. ``SolventModel`` and
``SolventAtom`` moved here from ``q2m3.solvation.solvent``. The old import path
still gives the same classes.

The module imports without the ``pe`` extra. Only a PE calculation needs cppe.

.. automodule:: q2m3.environment
   :members:
   :show-inheritance:
