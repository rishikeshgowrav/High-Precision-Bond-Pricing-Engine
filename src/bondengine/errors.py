"""Typed errors: every rejected input raises one of these, never a silent NaN."""


class BondEngineError(Exception):
    """Base class for all engine errors."""


class ConventionError(BondEngineError):
    """A day-count, calendar or schedule rule was applied with invalid inputs."""


class SettlementError(BondEngineError):
    """Settlement date falls outside the life of the instrument."""


class NoSolutionError(BondEngineError):
    """No yield or spread reproduces the requested price."""


class MarketDataError(BondEngineError):
    """Market data is unusable."""
