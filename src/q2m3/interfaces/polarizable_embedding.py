# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""Optional polarizable-embedding backend based on PySCF and cppe."""


def check_pe_environment() -> None:
    """Check that the polarizable-embedding backend can be imported.

    The check imports the PySCF module because that module also needs ``packaging``.
    In a development environment, run ``uv sync --inexact --extra pe``. Without
    ``--inexact``, uv removes the packages of the other extras.

    Raises:
        ImportError: The import of ``pyscf.solvent.pol_embed`` fails.
    """
    try:
        import pyscf.solvent.pol_embed  # noqa: F401
    except ImportError as error:
        raise ImportError(
            f"Cannot import the polarizable-embedding backend: {error}. "
            "Install it with: uv sync --extra pe"
        ) from error
