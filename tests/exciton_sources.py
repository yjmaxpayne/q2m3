"""Registered declarations and values of the exciton data, from a reading apart from the import.

The records exist before any import. A value is found by its two labels, not by its position. This
module must not use ``q2m3.exciton`` or the files that the tests import, because a mistake of the
import would then be in both.
"""

import numpy as np

from q2m3.tcsir import Axis, EnergyZero, SourceRecord, array_id

GROUND_STATE = EnergyZero("reference", "ground state of the complex")
COUPLING_ZERO = EnergyZero("difference", "a coupling does not depend on the zero")

# Gao et al., J. Phys. Chem. B (2013), DOI 10.1021/jp3109418.
FMO_2013_LABELS = ("BChl1", "BChl2", "BChl3", "BChl4", "BChl5", "BChl6", "BChl7", "BChl8")
# Figure 3, in eV. The energies come from the first reading of tests/data/fmo_2013.md, as those of
# fmo_2013.csv do. So they find a mistake of the import, but not one of that reading.
FMO_2013_ENERGIES = {
    "BChl8": 1.620,
    "BChl1": 1.591,
    "BChl5": 1.560,
    "BChl6": 1.528,
    "BChl7": 1.516,
    "BChl2": 1.510,
    "BChl4": 1.510,
    "BChl3": 1.488,
}
# Table 1, in cm^-1, transcribed apart from fmo_2013.csv. Both triangles are written out.
FMO_2013_COUPLINGS = {
    "BChl1": (0, -87.6, 4.3, -6.9, 6.7, -20.7, -11.8, 27.8),
    "BChl2": (-87.6, 0, 29.4, 8.4, 1.2, 13.4, -1.0, 4.0),
    "BChl3": (4.3, 29.4, 0, -48.8, -6.9, -10.6, 3.0, 0.2),
    "BChl4": (-6.9, 8.4, -48.8, 0, -83.6, -17.1, -58.9, -1.4),
    "BChl5": (6.7, 1.2, -6.9, -83.6, 0, 76.0, 5.2, 3.4),
    "BChl6": (-20.7, 13.4, -10.6, -17.1, 76.0, 0, 52.2, -7.8),
    "BChl7": (-11.8, -1.0, 3.0, -58.9, 5.2, 52.2, 0, -10.9),
    "BChl8": (27.8, 4.0, 0.2, -1.4, 3.4, -7.8, -10.9, 0),
}


def register(quantity, table, labels, unit, zero, reduction=None):
    """Return the record of a site matrix. ``table`` maps each pair (bra label, ket label)."""
    labels = tuple(labels)
    values = np.array([[table[bra, ket] for ket in labels] for bra in labels])
    axes = tuple(
        Axis("single-excitation", len(labels), basis, "", labels)
        for basis in ("site-bra", "site-ket")
    )
    return SourceRecord(quantity, axes, unit, "", zero, array_id(values), reduction)


def fmo_2013_energies():
    table = {
        (bra, ket): FMO_2013_ENERGIES[bra] if bra == ket else 0.0
        for bra in FMO_2013_LABELS
        for ket in FMO_2013_LABELS
    }
    return register("site_energies", table, FMO_2013_LABELS, "eV", GROUND_STATE)


def fmo_2013_couplings():
    table = {
        (bra, ket): float(value)
        for bra, row in FMO_2013_COUPLINGS.items()
        for ket, value in zip(FMO_2013_LABELS, row, strict=True)
    }
    return register("site_couplings", table, FMO_2013_LABELS, "cm^-1", COUPLING_ZERO)


CM_PER_EV = 1.602176634e-19 / (6.62607015e-34 * 2.99792458e10)  # e/(hc) in cm^-1, exact


def fmo_2013_sequence(signs):
    """Return one matrix in cm^-1 for each sign. A sign moves the energy of BChl8 by 10 meV."""
    matrices = []
    for sign in signs:
        matrix = np.array([FMO_2013_COUPLINGS[label] for label in FMO_2013_LABELS], dtype=float)
        for i, label in enumerate(FMO_2013_LABELS):
            matrix[i, i] = CM_PER_EV * (
                FMO_2013_ENERGIES[label] + 0.010 * sign * (label == "BChl8")
            )
        matrices.append(matrix)
    return matrices
