"""Native solver crashes must remain inside request-owned tool workers."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap


def test_concurrent_z3_tools_do_not_load_z3_in_the_service_host() -> None:
    script = textwrap.dedent(
        """
        import json
        import sys
        from itertools import combinations
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        from jacobian.catalog.catalog import Catalog

        catalog = Catalog.open()
        maximum_cut = catalog.operation("graph.cut.maximum.compute")
        discrepancy = catalog.operation("discrepancy.theory.optimum.compute")
        assert maximum_cut is not None
        assert discrepancy is not None

        # The bipartite shortcut bypasses Z3. K4 needs a genuine search.
        maximum_cut_payload = {
            "graph": {
                "vertices": list("abcd"),
                "edges": list(combinations("abcd", 2)),
            }
        }
        discrepancy_payload = {
            "set_system": {
                "ground_set_size": 15,
                "sets": [sorted((i, (i + 1) % 15)) for i in range(15)],
            }
        }

        # Start two requests per operation together, including same-tool races.
        ready = Barrier(4)

        def invoke(index):
            operation, payload = (
                (maximum_cut, maximum_cut_payload)
                if index % 2
                else (discrepancy, discrepancy_payload)
            )
            request = operation.request_type.model_validate(payload)
            ready.wait(timeout=10)
            result = operation.run(request).model_dump(mode="json")
            return result["cut_value" if index % 2 else "optimal_discrepancy"]

        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(invoke, range(4)))
        print(json.dumps([results, "z3" in sys.modules]))
        """
    )

    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        env={**os.environ, "SYMPY_GROUND_TYPES": "python"},
        text=True,
        timeout=180,
    )

    assert completed.returncode == 0, completed.stderr
    # An odd cycle forces a monochromatic edge. K4 has a maximum 2-by-2 cut.
    assert json.loads(completed.stdout) == [[2, 4, 2, 4], False]
