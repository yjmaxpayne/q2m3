# Third-party test data

These files are not covered by the q2m3 MIT license.

## `s66_18_water_pyridine.xyz`

- Content: the S66 water ... pyridine dimer geometry (system 18), 14 atoms, in Angstrom.
  Atoms 1-3 are the water. Atoms 4-14 are the pyridine. The atom order is the source order.
- Source file: `psi4/share/psi4/databases/S66.py`, key `GEOS['%s-%s-dimer' % (dbse, '18')]`.
- Source URL: https://raw.githubusercontent.com/psi4/psi4/00af92ab266c62cde676536cb7221631705bbe52/psi4/share/psi4/databases/S66.py
- Psi4 commit: `00af92ab266c62cde676536cb7221631705bbe52` (branch `master`, read on 2026-12-02).
- Original publication: J. Řezáč, K. E. Riley, P. Hobza, J. Chem. Theory Comput. 7, 2427 (2011).
- Changes: only the coordinate lines were copied. The file format was changed to XYZ.
- License: GNU Lesser General Public License, version 3 (LGPL-3.0), Copyright (c) 2007-2026
  The Psi4 Developers. The full text is in `COPYING.LESSER`. The LGPL-3.0 adds terms to the GNU
  General Public License, version 3, which is in `COPYING`.
