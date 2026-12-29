# 3ENI sample of the exciton model

This directory holds exciton Hamiltonians of eight bacteriochlorophylls from the PDB entry 3ENI,
and site populations that were propagated with them. The tests of the exciton model use these
files.

## Files and digests

This table is the only authority for the digests.

| File | Bytes | SHA-256 |
|---|---|---|
| `A.npz` | 35973 | `d88e895910403838c35fc2dace80e3831a8d0136c76b2f22bb4548878af45555` |
| `image.npz` | 35698 | `52d39a3e6e9b2de3df7a693f45f1c535ff3c8460af782e7f01f53d1315ea0b02` |
| `evolution_unitary.npz` | 13277 | `22c56d087ad0ba04b77c1591fdc82674d296d4aaa62a8355faa8262b660a4a90` |
| `evolution_imageU.npz` | 13285 | `acd673783241a1883452fb0f074371f94ea373334ee20589c9001a8ebde4e1b4` |
| `manifest.json` | 4129 | `d08838e72e910cd821ca449055b3cae98e67ba657a3fffd31e6c19c29eb18b59` |
| manifest.json, as received | 4128 | `4833123130df3b6ebb8f0d5c13beb1fc07cda3d9157bc0d58a6a113f833b54b3` |

- The four `.npz` files are byte-identical to the source files.
- `manifest.json` has one more byte than the source file. A commit hook added the final newline.
- The digests in `manifest.json` do not apply to the two `evolution_*.npz` files. They describe
  the full trajectories. The files here hold only the steps 0, 100, 1000 and 5000 of them.
- `manifest.json` also lists files that are not in this directory.

## Origin

| Item | Source |
|---|---|
| Structure | Chain A of the PDB entry 3ENI |
| Structure preparation | Each pigment keeps a 41-atom macrocycle with Mg. Hydrogens were added, and only their positions were optimized |
| Electronic structure of the site gaps | CASCI(10,10)/STO-3G with orbitals from a vacuum RHF calculation |
| Protein force field and charges | ff14SB from OpenMM, 358 residues and 5525 charge sites |

Structure reference: PDB 3ENI, DOI
[10.1007/s11120-009-9430-6](https://doi.org/10.1007/s11120-009-9430-6).

## Reading rules

- **Site labels.** `A.npz` and `evolution_unitary.npz` use the `site_order` of `manifest.json`.
  In `image.npz` and `evolution_imageU.npz`, the eighth site is `A378_BIOMT2`, not `A378`. Do not
  apply `site_order` to these two files.
- **Energy zero.** The files do not declare the energy zero of `H`. The `H` of an `evolution_*.npz`
  file is not equal to the `H` of its model file. It is lower by the mean of the diagonal, which
  `manifest.json` gives as `qubits.A.zero` and `qubits.image.zero`.
- **Populations.** The stored populations `p` belong to the projected model with 8 states. They are
  not populations of the full 256-state matrix `full`.

## License

The author of q2m3 created the source packages and releases these five files under the MIT license
of q2m3. The PDB archive publishes its data under CC0 1.0 and recommends that users credit the
authors of a structure.

## Limits

- The sample is a static model of a single frame. It uses the STO-3G basis and truncated
  macrocycles.
- Use it only to check the import and the transformations of an exciton model. Do not use it for
  scientific conclusions about the FMO complex.
