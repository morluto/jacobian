"""Exact comparisons of computed mathematical values with supplied claims."""

from jacobian._models import StrictModel

_MISSING = object()


def matches_computed_value(expected: object, claimed: object) -> bool:
    """Compare a bounded, kernel-produced value to the declared fields of a claim."""
    if expected is claimed:
        return True
    if type(expected) is not type(claimed):
        return False
    if isinstance(expected, StrictModel):
        return all(
            matches_computed_value(
                getattr(expected, field), getattr(claimed, field, _MISSING)
            )
            for field in type(expected).model_fields
        )
    if isinstance(expected, tuple) and isinstance(claimed, tuple):
        return len(expected) == len(claimed) and all(
            matches_computed_value(left, right)
            for left, right in zip(expected, claimed, strict=True)
        )
    return bool(expected == claimed)
