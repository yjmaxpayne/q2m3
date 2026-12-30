# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT
"""Rejections with stable reason codes."""

REASONS = frozenset(
    {
        # Files and executions
        "corrupt",
        "unknown_version",
        "missing_step",
        "missing_field",
        "state_mismatch",
        "request_mismatch",
        "software_mismatch",
        "method_conflict",
        "locked",
        "not_converged",
        # Batches and snapshots
        "batch_conflict",
        "duplicate_key",
        "duplicate_time",
        # Tensors
        "non_finite",
        "shape",
        "unknown_unit",
        "unit",
        "convention",
        "axis_space",
        "axis_sector",
        "axis_basis",
        "axis_size",
        "axis_labels",
        "missing_zero",
        "unknown_zero",
        "missing_reason",
        "source_mismatch",
        # Reductions
        "missing_reduction",
        "missing_evidence",
        "not_closed",
        "invalid_projection",
    }
)


class TcsirError(ValueError):
    """A TCSIR check rejected its input.

    Args:
        reason: One code of ``REASONS``. Callers can branch on it.
        message: Text for the user. It can change between releases.

    Raises:
        ValueError: ``reason`` is not in ``REASONS``.
    """

    def __init__(self, reason: str, message: str) -> None:
        if reason not in REASONS:
            raise ValueError(f"{reason!r} is not a registered TCSIR reason code")
        super().__init__(reason, message)  # both arguments, so that pickle can rebuild the error
        self.reason = reason
        self.message = message

    def __str__(self) -> str:
        return f"{self.reason}: {self.message}"
