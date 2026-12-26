"""Typed SQD failures shared by optional numerical backends."""


class ResourceLimitError(RuntimeError):
    """A run exceeds its allowed resource budget."""


class ResourceModelDomainError(ResourceLimitError):
    """No calibrated or measured resource bound permits the requested operation."""


class CCSDConvergenceError(RuntimeError):
    """The ansatz seed did not converge."""


class BaselineUnavailableError(RuntimeError):
    """No permitted reference solver can supply a baseline."""


class ReferenceUnavailableError(RuntimeError):
    """An optional reference solver is unavailable."""


class ReferenceTimeoutError(TimeoutError):
    """A reference solve exhausted its time budget."""


class ReferenceNumericalError(RuntimeError):
    """A reference solve failed its numerical acceptance checks."""


class SamplingIntegrityError(RuntimeError):
    """Samples violate the sampling contract."""


class ComparisonUnavailableError(RuntimeError):
    """A required matched comparison cannot be produced."""


class ProvenanceMismatchError(ValueError):
    """Inputs refer to different orbital frames or Hamiltonians."""


class SubspaceDomainError(ValueError):
    """Raised when the SQD subspace is smaller than the full CI space.

    A Monte Carlo step raises this error unless
    ``SQDSolvationConfig.allow_partial_subspace`` is True.
    """


class PELoopConvergenceError(RuntimeError):
    """The polarizable-embedding self-consistent loop did not converge."""


class ActiveSpaceSwitchError(RuntimeError):
    """The active space of a Monte Carlo step differs from the last accepted step.

    The minimum singular value of the active-orbital overlap is below 0.9.
    """
