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


# 3ENI sample, in cm^-1. The values come from H_A_cm.csv and H_image_cm.csv of the source package
# FMO_Exciton_Lean.zip. The tests import other files of this package, A.npz and image.npz.
FMO_3ENI_ZERO = EnergyZero("unknown", "the files of the sample do not declare it")
FMO_3ENI_ARCHIVE_ZERO = EnergyZero("reference", "mean site energy of the model file")
FMO_3ENI_LABELS = {
    "A": ("A371", "A372", "A373", "A374", "A375", "A376", "A377", "A378"),
    "image": ("A371", "A372", "A373", "A374", "A375", "A376", "A377", "A378_BIOMT2"),
}
FMO_3ENI_ENERGIES = {
    "A": {
        "A371": 24526.697247976794,
        "A372": 24610.52359605186,
        "A373": 24633.465317693986,
        "A374": 24773.246031212835,
        "A375": 24006.032285211906,
        "A376": 25019.252293275946,
        "A377": 24989.152885064417,
        "A378": 24538.701227804606,
    },
    "image": {
        "A371": 24523.511262363812,
        "A372": 24611.57704548414,
        "A373": 24633.25591484132,
        "A374": 24773.105278096726,
        "A375": 24005.716982789527,
        "A376": 25020.13121902665,
        "A377": 24988.98663328131,
        "A378_BIOMT2": 24535.242128161593,
    },
}
# Both matrices are symmetric, and they have the same couplings between the first seven sites.
FMO_3ENI_COUPLINGS = {
    ("A371", "A372"): -134.5002340802257,
    ("A371", "A373"): -5.76560511033513,
    ("A371", "A374"): -7.262267633769769,
    ("A371", "A375"): 8.675175524517964,
    ("A371", "A376"): -21.77880379848348,
    ("A371", "A377"): -11.598711831864994,
    ("A372", "A373"): -41.32092392510932,
    ("A372", "A374"): 10.471268365446877,
    ("A372", "A375"): 1.3428146664674783,
    ("A372", "A376"): 16.237818016103443,
    ("A372", "A377"): 5.787716252660353,
    ("A373", "A374"): 83.95761428451338,
    ("A373", "A375"): 0.5194854652675068,
    ("A373", "A376"): 11.97131260580789,
    ("A373", "A377"): 8.057398053598643,
    ("A374", "A375"): -84.87817389351942,
    ("A374", "A376"): -23.613237433673497,
    ("A374", "A377"): -63.02274594048018,
    ("A375", "A376"): 115.20626061546776,
    ("A375", "A377"): -0.004610656244281376,
    ("A376", "A377"): 46.43342034306808,
    ("A371", "A378"): -0.2559247411000789,
    ("A372", "A378"): -1.091729846077079,
    ("A373", "A378"): 3.0496963425759533,
    ("A374", "A378"): 1.3603778163150602,
    ("A375", "A378"): -7.437905841859875,
    ("A376", "A378"): 6.2547654045849885,
    ("A377", "A378"): 9.122374577900642,
    ("A371", "A378_BIOMT2"): -42.885204602558275,
    ("A372", "A378_BIOMT2"): -5.611932209775262,
    ("A373", "A378_BIOMT2"): 1.3465550900069336,
    ("A374", "A378_BIOMT2"): 2.278077481761262,
    ("A375", "A378_BIOMT2"): -5.702798102276181,
    ("A376", "A378_BIOMT2"): 14.13463368837603,
    ("A377", "A378_BIOMT2"): 15.11316800048311,
}


def fmo_3eni(name, reduction):
    """Return the record of the model ``A`` or ``image`` with its registered reduction."""
    labels = FMO_3ENI_LABELS[name]
    table = {(label, label): value for label, value in FMO_3ENI_ENERGIES[name].items()}
    for (bra, ket), value in FMO_3ENI_COUPLINGS.items():
        table[bra, ket] = table[ket, bra] = value
    return register("effective_hamiltonian", table, labels, "cm^-1", FMO_3ENI_ZERO, reduction)
