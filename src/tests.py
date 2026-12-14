#!/usr/bin/env python3
"""Test entrypoint. Matches the `test` run target in .cpad.

    python src/tests.py            # default suite
    python src/tests.py --slow     # include the 460 MB scale tests
    python src/tests.py -k sma     # pass anything through to pytest

Exits non-zero if any test fails, or if the entire suite skipped because the
implementation under src/ is not present. A fully-skipped run is not a pass.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str]) -> int:
    args = [a for a in argv if a != "--slow"]
    marker = [] if "--slow" in argv else ["-m", "not slow"]

    cmd = [sys.executable, "-m", "pytest", str(ROOT / "tests"), "-ra", *marker, *args]
    result = subprocess.run(cmd, cwd=ROOT)

    if result.returncode == 0:
        try:
            sys.path.insert(0, str(ROOT / "tests"))
            import conftest

            if not conftest.IMPL:
                sys.stderr.write(
                    "\n"
                    "  The oracle and corpus tests passed, but everything that exercises\n"
                    f"  src/ was skipped: {conftest.IMPL_REASON}\n"
                    "  A fully-skipped suite is not a passing suite.\n\n"
                )
                return 2
        except Exception:  # noqa: BLE001
            pass
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
