class DomainError(Exception):
    """Base domain exception."""


class ValidationError(DomainError):
    """Raised for invalid input payloads."""


class FeatureUnavailableError(DomainError):
    """Raised when no prefix feature is available for requested robot."""


class StaleFeatureError(DomainError):
    """Raised when the latest prefix feature is older than allowed."""
