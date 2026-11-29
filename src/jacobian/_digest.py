"""Private digest wire primitive shared by unrelated mathematical owners."""

from __future__ import annotations

from typing import Annotated

from pydantic import StringConstraints

Sha256Digest = Annotated[
    str,
    # The length also rules out a final newline in JSON Schema regex engines.
    StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$", max_length=71, strict=True),
]
