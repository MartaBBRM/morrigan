"""The errors morrigan raises, and how they show the values they complain about."""


class MorriganError(ValueError):
    """Base of every error morrigan raises for a value it cannot use."""


class NotTernaryError(MorriganError):
    """A weight is not exactly -1, 0 or 1."""


class InvalidNumberError(MorriganError):
    """A count, a size or a cost is negative, not finite, or cannot do its job."""


class InvalidFileError(MorriganError):
    """A model file is damaged or is not in the format it should be."""
