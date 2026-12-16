# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""
Centralized physical constants for quantum chemistry and QM/MM simulations.

All values are Python floats (NOT JAX scalars) for compatibility with both
pure Python and @qjit compiled code.
"""

# =============================================================================
# Unit Conversion Constants
# =============================================================================
HARTREE_TO_KCAL_MOL = 627.5094
KCAL_TO_HARTREE = 1.0 / HARTREE_TO_KCAL_MOL
HARTREE_TO_KJ_MOL = HARTREE_TO_KCAL_MOL * 4.184  # thermochemical calorie
ANGSTROM_TO_BOHR = 1.8897259886
BOLTZMANN_CONSTANT = 3.1668114e-6  # Hartree/K
COULOMB_CONSTANT = 332.0637  # kcal/mol * Angstrom / e^2

# =============================================================================
# TIP3P Water Model Parameters
# Reference: Jorgensen et al., J. Chem. Phys. 79, 926 (1983)
# =============================================================================
TIP3P_OH_BOND_LENGTH = 0.9572  # Angstrom
TIP3P_HOH_ANGLE = 104.52  # degrees
TIP3P_OXYGEN_CHARGE = -0.834  # e
TIP3P_HYDROGEN_CHARGE = 0.417  # e
TIP3P_SIGMA_OO = 3.15061  # Angstrom (Lennard-Jones sigma)
TIP3P_EPSILON_OO = 0.152  # kcal/mol (Lennard-Jones epsilon)

# =============================================================================
# GAFF Lennard-Jones Parameters (aromatic C "ca", aromatic N "nb")
# Reference: Wang et al., J. Comput. Chem. 25, 1157 (2004)
# Source: gaff-1.81.dat (GAFF 1.81, May 2017), openmm/openmmforcefields commit
# 0edd3bb8111b400db01f0a9666091bf8a9247baf, MOD4 RE section: line 7143 (ca),
# line 7169 (nb). R* = R_min/2 in Angstrom, epsilon in kcal/mol.
# =============================================================================
GAFF_CA_RMIN_HALF = 1.9080  # Angstrom
GAFF_CA_EPSILON = 0.0860  # kcal/mol
GAFF_NB_RMIN_HALF = 1.8240  # Angstrom
GAFF_NB_EPSILON = 0.1700  # kcal/mol

# =============================================================================
# Accuracy Thresholds
# =============================================================================
CHEMICAL_ACCURACY_HA = 0.0016  # ~1 kcal/mol
RELAXED_ACCURACY_HA = 0.016  # ~10 kcal/mol

# =============================================================================
# Honest Reporting
# =============================================================================
# Terms that reports must not contain. Report renderers reject any text that
# contains one of them (case-insensitive).
BANNED_TERMS: tuple[str, ...] = ("量子优势", "quantum advantage")
