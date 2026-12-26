"""Shared assertions for additive native API contracts."""

from collections.abc import Sequence
from types import ModuleType


def assert_public_exports(module: ModuleType, required: Sequence[str]) -> None:
    """Allow additions while checking every advertised name, including new ones."""
    names = module.__all__
    exported = set(names)
    assert not (missing := set(required) - exported), (module.__name__, missing)
    assert len(names) == len(exported), f"{module.__name__} repeats an export"
    for name in names:
        assert not name.startswith("_"), f"{module.__name__} exports {name}"
        assert hasattr(module, name), f"{module.__name__}.{name} is missing"
