from tests.math.public_api._exports import assert_public_exports

from jacobian.math.graphs import rooted_trees


def test_required_rooted_tree_public_api() -> None:
    expected = (
        "RootedTreeFinePartition",
        "RootedTreeFinePartitionConstructed",
        "RootedTreeNotATree",
        "RootedTreeShrub",
        "construct_fine_partition",
    )

    assert_public_exports(rooted_trees, expected)
    assert not hasattr(rooted_trees, "RootedTreeFinePartitionRequest")
