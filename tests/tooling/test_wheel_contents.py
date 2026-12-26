from __future__ import annotations

import zipfile
from pathlib import Path

from tools.check_wheel_contents import wheel_content_failures


def test_wheel_source_parity_and_forbidden_modules(tmp_path: Path) -> None:
    package = tmp_path / "src/jacobian"
    (package / "math").mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "math/__init__.py").touch()
    wheel = tmp_path / "jacobian.whl"

    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("jacobian/__init__.py", "")
        archive.writestr("jacobian/math/__init__.py", "")
    assert wheel_content_failures(tmp_path, wheel) == ()

    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("jacobian/__init__.py", "")
        archive.writestr("jacobian/contracts/value.py", "")
        archive.writestr("deploy/smoke.py", "")
        archive.writestr("benchmarks/tooling/telemetry.py", "")
    assert wheel_content_failures(tmp_path, wheel) == (
        "wheel is missing installed module: jacobian/math/__init__.py",
        "wheel contains unexpected module: jacobian/contracts/value.py",
        "wheel contains repository-only tooling: benchmarks/tooling/telemetry.py",
        "wheel contains repository-only tooling: deploy/smoke.py",
        "wheel contains retired runtime path: jacobian/contracts/value.py",
    )
