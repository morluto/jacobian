"""Catalog admission contract for the rational unit-quaternion operations."""

from __future__ import annotations

from jacobian.math.quaternions._tools import TOOLS

OPERATION_IDS = {tool.operation_id for tool in TOOLS}


def test_conjugation_and_inversion_publish_one_catalog_operation() -> None:
    names = {
        "quaternion.rational_unit.conjugate.compute": "inverse",
        "quaternion.rational_unit.inverse.compute": "conjugate",
    }
    (tool,) = [tool for tool in TOOLS if tool.operation_id in names]
    vocabulary = " ".join(
        (tool.title, tool.description, *tool.tags, *tool.discovery_terms)
    ).casefold()
    # The omitted name stays reachable through discovery and the native alias.
    assert names[tool.operation_id] in vocabulary


def test_scalar_part_projection_stays_out_of_the_catalog() -> None:
    assert "quaternion.rational_unit.scalar_part.compute" not in OPERATION_IDS
