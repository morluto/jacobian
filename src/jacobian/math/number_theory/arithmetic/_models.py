"""Integer arithmetic request and result contracts."""

from pydantic import Field

from jacobian._exact import ExactInteger
from jacobian._models import StrictModel

_MAX_BASE = 10_000
_MAX_NTH_ROOT_DEGREE = 100_000
MAX_BASE_DIGITS = 1_024


class IntegerNthRootRequest(StrictModel):
    """One canonical integer and a positive root degree.

    A negative value requires an odd degree; an even root of a negative integer
    is not integral-real.
    """

    value: ExactInteger
    degree: int = Field(ge=1, le=_MAX_NTH_ROOT_DEGREE)


class IntegerNthRootResult(StrictModel):
    """The floor nth root of one integer and whether it is exact."""

    root: ExactInteger
    exact: bool
