"""Tests for the fail-closed mathematical CI selector."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from tools.ci_test_plan import TestPlan


ROOT = Path(__file__).parents[2]


def _load() -> ModuleType:
    path = ROOT / "tools" / "ci_test_plan.py"
    spec = importlib.util.spec_from_file_location("ci_test_plan", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _plan(paths: list[str], *, event: str = "pull_request") -> TestPlan:
    planner = _load()
    plan: TestPlan = planner.build_plan(
        event=event,
        base_revision="a" * 40,
        head_revision="b" * 40,
        changed_paths=paths,
        repository=ROOT,
    )
    return plan


@pytest.mark.parametrize(
    ("path", "math_tests"),
    [
        (
            "src/jacobian/math/combinatorics/codes/general/_models.py",
            "tests/math/combinatorics/codes/general",
        ),
        ("src/jacobian/math/logic/_cnf.py", "tests/math/logic"),
        ("src/jacobian/math/topology/_pseudomanifold.py", "tests/math/topology"),
        ("src/jacobian/math/topology/_structural.py", "tests/math/topology"),
        (
            "src/jacobian/math/number_theory/prime_affine_forms/_interval.py",
            "tests/math/number_theory/prime_affine_forms",
        ),
        ("src/jacobian/math/logic/_sat.py", "tests/math/logic"),
        ("src/jacobian/math/logic/_smt.py", "tests/math/logic"),
        (
            "src/jacobian/math/combinatorics/codes/general/_dual_operations.py",
            "tests/math/combinatorics/codes/general",
        ),
        (
            "src/jacobian/math/number_theory/numerical_semigroups/operations.py",
            "tests/math/number_theory/numerical_semigroups",
        ),
        (
            "src/jacobian/math/number_theory/numerical_semigroups/_tools.py",
            "tests/math/number_theory/numerical_semigroups",
        ),
        ("src/jacobian/math/graphs/values.py", "tests/math/graphs"),
    ],
)
def test_public_math_change_selects_owner_and_public_boundary_evidence(
    path: str, math_tests: str
) -> None:
    plan = _plan([path])

    assert plan.run_math is True
    assert plan.math_tests == (math_tests,)
    assert plan.run_catalog is True
    assert plan.run_catalog_examples is True
    assert plan.run_scale is False
    assert plan.python_lanes == ("dispatch",)
    assert plan.boundary_lanes == ()


@pytest.mark.parametrize(
    ("path", "public_contract", "process_boundary"),
    [
        ("src/jacobian/math/optimization/__init__.py", False, False),
        ("src/jacobian/math/optimization/_arithmetic.py", False, False),
        ("src/jacobian/math/optimization/_general_linear_program.py", False, False),
        ("src/jacobian/math/optimization/_general_models.py", False, False),
        ("src/jacobian/math/optimization/_general_normalization.py", False, False),
        ("src/jacobian/math/optimization/_linear_admission.py", False, False),
        ("src/jacobian/math/optimization/_models.py", True, False),
        ("src/jacobian/math/optimization/_optimality.py", False, False),
        ("src/jacobian/math/optimization/_ppl.py", False, False),
        ("src/jacobian/math/optimization/_ppl_process.py", False, True),
        ("src/jacobian/math/optimization/_ppl_worker.py", False, True),
        ("src/jacobian/math/optimization/_tools.py", True, False),
        ("src/jacobian/math/optimization/operations.py", True, False),
    ],
)
def test_linear_optimization_source_selects_existing_integration_evidence(
    path: str, public_contract: bool, process_boundary: bool
) -> None:
    # No integration-test change may mask the source owner's dependency.
    plan = _plan([path])

    assert plan.run_math is True
    expected = ("tests/math/optimization",)
    if path.endswith("/__init__.py"):
        assert plan.math_tests == (*expected, "tests/math/public_api/test_namespace.py")
    else:
        assert plan.math_tests == expected
    assert [(shard.group, shard.splits) for shard in plan.math_shards] == [(1, 1)]
    assert plan.run_catalog is public_contract
    assert plan.run_catalog_examples is public_contract
    assert plan.python_lanes == (
        ("dispatch", "integration") if public_contract else ("integration",)
    )
    assert plan.boundary_lanes == (("process",) if process_boundary else ())
    assert plan.run_scale is False
    assert plan.run_singular is False
    assert plan.run_qepcad is False
    assert plan.run_wheel is False


def test_lp_carrier_change_selects_integration_without_changing_its_tests() -> None:
    # Source changes from #4456 widened carriers while retaining solver admission.
    # The existing general LP integration tests were missed until after merge.
    plan = _plan(
        [
            "src/jacobian/math/graphs/flows/multicommodity/_lp_solve.py",
            "src/jacobian/math/optimization/_general_linear_program.py",
            "src/jacobian/math/optimization/_general_models.py",
            "src/jacobian/math/optimization/_general_normalization.py",
            "src/jacobian/math/optimization/_linear_admission.py",
            "src/jacobian/math/optimization/_models.py",
            "src/jacobian/math/optimization/_optimality.py",
            "src/jacobian/math/optimization/_ppl_worker.py",
            "src/jacobian/math/optimization/_tools.py",
        ]
    )

    assert plan.math_tests == (
        "tests/math/graphs/flows/multicommodity",
        "tests/math/optimization",
    )
    assert plan.run_catalog is True
    assert plan.run_catalog_examples is True
    assert plan.python_lanes == ("dispatch", "integration")
    assert plan.boundary_lanes == ("process",)


@pytest.mark.parametrize(
    ("path", "math_tests", "lanes"),
    [
        (
            "src/jacobian/math/optimization/submodular/_models.py",
            "tests/math/optimization/submodular",
            ("dispatch",),
        ),
        (
            "src/jacobian/math/optimization/submodular/operations.py",
            "tests/math/optimization/submodular",
            ("dispatch",),
        ),
        (
            "src/jacobian/math/graphs/flows/multicommodity/_lp_solve.py",
            "tests/math/graphs/flows/multicommodity",
            (),
        ),
        ("src/jacobian/math/logic/_cnf.py", "tests/math/logic", ("dispatch",)),
    ],
)
def test_other_math_owners_do_not_inherit_linear_integration_evidence(
    path: str, math_tests: str, lanes: tuple[str, ...]
) -> None:
    plan = _plan([path])

    assert plan.math_tests == (math_tests,)
    assert plan.python_lanes == lanes
    assert plan.boundary_lanes == ()


def test_all_math_package_initializers_select_native_namespace_checks() -> None:
    planner = _load()
    namespace_test = Path("tests/math/public_api/test_namespace.py")
    for initializer in (ROOT / "src/jacobian/math").rglob("__init__.py"):
        path = initializer.relative_to(ROOT).as_posix()
        plan = planner.build_plan(
            event="pull_request",
            base_revision="a" * 40,
            head_revision="b" * 40,
            changed_paths=[path],
            repository=ROOT,
        )
        assert plan.run_math and (
            not plan.math_tests
            or any(namespace_test.is_relative_to(test) for test in plan.math_tests)
        ), path


def test_nested_math_owner_selects_its_top_level_test_root() -> None:
    plan = _plan(["src/jacobian/math/matrices/canonical_forms/_models.py"])

    assert plan.run_math is True
    assert plan.math_tests == ("tests/math/matrices",)


def test_overlapping_math_owner_roots_are_selected_once() -> None:
    plan = _plan(
        [
            "src/jacobian/math/combinatorics/_exact_cover_kernel.py",
            "src/jacobian/math/combinatorics/additive/cyclic_prefix_sum/_sequencing_kernel.py",
        ]
    )

    assert plan.math_tests == ("tests/math/combinatorics",)
    assert plan.python_lanes == ()
    assert plan.reasons == ("selected mathematical owners: tests/math/combinatorics",)


def test_math_test_change_runs_only_the_changed_test() -> None:
    path = "tests/math/combinatorics/codes/general/test_exact_code_enumeration.py"
    plan = _plan([path])

    assert plan.run_math is True
    assert plan.math_tests == (path,)
    assert [(shard.group, shard.splits) for shard in plan.math_shards] == [(1, 1)]
    assert plan.run_catalog is False


def test_shared_runtime_path_falls_back_to_full_math_and_public_contracts() -> None:
    plan = _plan(["src/jacobian/canonical.py"])

    assert plan.run_math is True
    assert plan.math_tests == ()
    assert [(shard.group, shard.splits) for shard in plan.math_shards] == [
        (1, 4),
        (2, 4),
        (3, 4),
        (4, 4),
    ]
    assert plan.run_catalog is True
    assert plan.run_catalog_examples is True
    assert "shared CI or runtime path changed" in plan.reasons[0]


def test_unknown_math_owner_falls_back_to_full_math(tmp_path: Path) -> None:
    planner = _load()
    plan = planner.build_plan(
        event="pull_request",
        base_revision="a" * 40,
        head_revision="b" * 40,
        changed_paths=["src/jacobian/math/future_owner/_models.py"],
        repository=tmp_path,
    )

    assert plan.run_math is True
    assert plan.math_tests == ()
    assert plan.run_catalog is True
    assert "no explicit test root" in plan.reasons[0]


def test_documentation_change_skips_product_evidence() -> None:
    plan = _plan(["docs/reference/testing-strategy.md"])

    assert plan.run_math is False
    assert plan.math_shards == ()
    assert plan.run_catalog is False
    assert plan.run_catalog_examples is False
    assert plan.run_scale is False
    assert plan.python_lanes == ()
    assert plan.boundary_lanes == ()
    assert plan.run_singular is False
    assert plan.run_qepcad is False
    assert plan.run_wheel is False


@pytest.mark.parametrize(
    ("path", "lanes"),
    [
        ("tests/dispatch/test_dispatch.py", ("dispatch",)),
        ("tests/cli/test_cli.py", ("cli",)),
        ("tests/tooling/test_make_commands.py", ("tooling",)),
        ("tests/integration/algebra/test_linear.py", ("integration",)),
    ],
)
def test_boundary_owner_test_change_selects_only_its_python_lane(
    path: str, lanes: tuple[str, ...]
) -> None:
    plan = _plan([path])

    assert plan.run_math is False
    assert plan.python_lanes == lanes
    assert plan.boundary_lanes == ()


def test_mcp_runtime_change_fails_closed_to_shared_runtime_evidence() -> None:
    plan = _plan(["src/jacobian/mcp/tools.py"])

    assert plan.boundary_lanes == ("mcp", "process")
    assert plan.run_wheel is True
    assert plan.run_math is True


def test_process_polynomial_test_selects_process_and_singular() -> None:
    plan = _plan(["tests/process/polynomials/test_ideals.py"])

    assert plan.boundary_lanes == ("process",)
    assert plan.run_singular is True
    assert plan.run_qepcad is False


@pytest.mark.parametrize(
    "path",
    [
        "src/jacobian/math/polynomials/real_algebra/_plane_components.py",
        "src/jacobian/math/polynomials/real_algebra/_qepcad_plane_worker.py",
        "tests/math/polynomials/test_plane_component_profile.py",
    ],
)
def test_qepcad_owner_change_selects_exact_algebra_runtime(path: str) -> None:
    plan = _plan([path])

    assert plan.run_singular is False
    assert plan.run_qepcad is True


@pytest.mark.parametrize(
    "path",
    [
        "src/jacobian/math/polynomials/real_algebra/_common_interlacing.py",
        "src/jacobian/math/polynomials/real_algebra/_strict_sublevel.py",
        "tests/math/polynomials/test_common_interlacing.py",
        "tests/math/polynomials/test_strict_sublevel_measure.py",
    ],
)
def test_independent_real_algebra_owner_skips_qepcad(path: str) -> None:
    plan = _plan([path])

    assert plan.run_qepcad is False


def test_shared_test_support_fails_closed_to_every_ordinary_boundary() -> None:
    plan = _plan(["tests/support/math_values.py"])

    assert plan.run_math is True
    assert plan.math_tests == ()
    assert plan.python_lanes == ("cli", "dispatch", "integration", "tooling")
    assert plan.boundary_lanes == ("mcp", "process")
    assert plan.run_singular is True
    assert plan.run_qepcad is True
    assert plan.run_wheel is True


def test_merge_group_always_owns_full_math_and_public_contracts() -> None:
    plan = _plan(["docs/reference/testing-strategy.md"], event="merge_group")

    assert plan.run_math is True
    assert plan.math_tests == ()
    assert [(shard.group, shard.splits) for shard in plan.math_shards] == [
        (1, 4),
        (2, 4),
        (3, 4),
        (4, 4),
    ]
    assert plan.run_catalog is True
    assert plan.run_catalog_examples is True
    assert plan.run_scale is False
    assert plan.python_lanes == ("dispatch", "cli", "tooling", "integration")
    assert plan.boundary_lanes == ("process", "mcp")
    assert plan.run_singular is True
    assert plan.run_qepcad is True
    assert plan.run_wheel is True


def test_merge_group_selects_scale_evidence_for_its_owning_math_domain() -> None:
    plan = _plan(
        ["src/jacobian/math/geometry/polytopes/lattice/operations.py"],
        event="merge_group",
    )

    assert plan.run_math is True
    assert plan.math_tests == ()
    assert plan.run_scale is True


def test_main_owns_full_ordinary_suite_and_coverage_without_scale() -> None:
    plan = _plan(["docs/reference/testing-strategy.md"], event="push")

    assert plan.run_math is True
    assert [(shard.group, shard.splits) for shard in plan.math_shards] == [
        (1, 4),
        (2, 4),
        (3, 4),
        (4, 4),
    ]
    assert plan.run_scale is False
    assert plan.python_lanes == ("dispatch", "cli", "tooling", "integration")
    assert plan.boundary_lanes == ("process", "mcp")


@pytest.mark.parametrize("event", ["schedule", "workflow_dispatch"])
def test_schedule_and_manual_runs_include_scale_evidence(event: str) -> None:
    plan = _plan([], event=event)

    assert plan.run_scale is True


def test_rejects_non_normalized_paths() -> None:
    planner = _load()

    with pytest.raises(ValueError, match="normalized and repository-relative"):
        planner.build_plan(
            event="pull_request",
            base_revision="a" * 40,
            head_revision="b" * 40,
            changed_paths=["../tests/math/test_anything.py"],
            repository=ROOT,
        )


@pytest.mark.parametrize(
    "path",
    [
        "src/jacobian/math/polynomials/maps/operations.py",
        "src/jacobian/math/polynomials/maps/_singular.py",
        "src/jacobian/math/geometry/algebraic_curves/_singularity.py",
        "src/jacobian/math/geometry/algebraic_curves/_tools.py",
        "tests/math/geometry/algebraic_curves/test_projective_singularity_profile.py",
        "tests/process/geometry/test_projective_singularity_point_worker.py",
    ],
)
def test_singular_consumers_select_runtime_lane(path: str) -> None:
    plan = _plan([path])

    assert plan.run_singular is True
    assert plan.run_qepcad is False


def test_shared_process_change_selects_both_exact_runtime_suites() -> None:
    plan = _plan(["src/jacobian/process.py"])

    assert plan.boundary_lanes == ("process",)
    assert plan.run_singular is True
    assert plan.run_qepcad is True


@pytest.mark.parametrize(
    "path",
    [
        "src/jacobian/math/number_theory/_factorization_kernels.py",
        "src/jacobian/math/finite_fields/_fixed_subspace_process.py",
        "src/jacobian/math/finite_fields/_fixed_subspace_worker.py",
    ],
)
def test_owner_local_process_kernels_select_process_boundary(path: str) -> None:
    plan = _plan([path])

    assert plan.run_math is True
    assert plan.boundary_lanes == ("process",)


def test_backend_runtime_lanes_do_not_duplicate_generic_process_lane() -> None:
    plan = _plan(
        ["src/jacobian/math/polynomials/real_algebra/_qepcad_plane_process.py"]
    )

    assert plan.run_qepcad is True
    assert plan.boundary_lanes == ()
