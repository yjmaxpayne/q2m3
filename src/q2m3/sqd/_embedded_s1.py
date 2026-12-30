# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""Temporary program that runs the self-consistent loop of ``embedded`` on TCSIR executions.

``embedded`` still has its own loop, which cannot resume. ``installed_s1`` puts this program in its
place during one checkpointed call. Delete this file when ``embedded`` uses executions itself.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import numpy as np

from q2m3 import tcsir
from q2m3.sqd import embedded

# The names of ``embedded`` and ``tcsir`` are read at each call, because callers can replace them.


def _record_s1(steps: tuple[tcsir.Step, ...]) -> embedded._LoopStage:
    return embedded._LoopStage(
        tuple(step.state["d_in"] for step in steps), tuple(step.output for step in steps)
    )


def _stage_s1(
    problem: embedded.EmbeddedProblem, determinants: tuple[np.ndarray, np.ndarray] | None = None
) -> tuple[embedded._LoopStage, bool]:
    """Run one stage from D0 and report whether it converged. Only a polarizable run iterates."""
    # The density does not show the empty active orbitals, so the state holds all of them.
    state = {
        "d_in": embedded._reference_density(problem),
        "active_coeff": problem.frame_data.active_coeff,
    }
    if determinants is not None:
        state["alpha"], state["beta"] = determinants

    def step(state: Mapping[str, np.ndarray]) -> embedded.StepOutput:
        given = (state["alpha"], state["beta"]) if "alpha" in state else None
        return embedded.embedded_step(problem, state["d_in"], given)

    single = problem.model != "pe"
    steps, status = tcsir.current_execution().iterate(
        "sampled_set" if determinants is None else "fixed_set",
        state,
        step,
        advance=lambda state, output: {**state, "d_in": output.d_out},
        stop=lambda steps: single or embedded._converged(_record_s1(steps)),
        max_steps=1 if single else embedded._LOOP_MAX_ITER,
    )
    return _record_s1(steps), status == "converged"


def _sensitivity_s1(
    problem: embedded.EmbeddedProblem,
    determinants: tuple[np.ndarray, np.ndarray],
    e_main: float,
) -> tuple[float | None, str | None]:
    """Return the energy change on the last sampled set, or the reason why there is none."""
    name = "rerun on the last sampled set"
    try:
        stage, converged = _stage_s1(problem, determinants)
    except embedded.InducedDipoleConvergenceError as error:
        return None, f"The {name} raised InducedDipoleConvergenceError: {error}"
    if not converged:
        return None, str(embedded._not_converged(name, stage))
    return stage.outputs[-1].e_total - e_main, None


def _program_s1(problem: embedded.EmbeddedProblem) -> embedded._LoopStage:
    """Run the loop like ``embedded._run_loop``, with the same result and the same errors."""
    with tcsir.execution_scope(problem, embedded.PELoopConvergenceError):
        stage, converged = _stage_s1(problem)
        if problem.solver != "sqd":
            if not converged:
                raise embedded._not_converged(f"{problem.solver!r} embedded loop", stage)
            return stage
        if converged:
            return embedded._SQDLoop(stage.d_ins, stage.outputs, phase1=stage)
        fixed, converged = _stage_s1(problem, stage.outputs[0].determinants)
        if not converged:
            raise embedded._not_converged("SQD embedded loop on the first sampled set", fixed)
        sensitivity, reason = _sensitivity_s1(
            problem, stage.outputs[-1].determinants, fixed.outputs[-1].e_total
        )
        return embedded._SQDLoop(fixed.d_ins, fixed.outputs, stage, 1, sensitivity, reason)


@contextmanager
def installed_s1() -> Iterator[None]:
    """Replace the loop and the frame builder of ``embedded`` in this block, for all threads."""
    loop, build = embedded._run_loop, embedded.build_frame

    def saved_frame_s1(mol: Any, frame: str, *arguments: Any, **options: Any) -> Any:
        return tcsir.prepare(
            frame, "reference_frame", lambda: build(mol, frame, *arguments, **options), mol
        )

    embedded._run_loop, embedded.build_frame = _program_s1, saved_frame_s1
    try:
        yield
    finally:
        embedded._run_loop, embedded.build_frame = loop, build
