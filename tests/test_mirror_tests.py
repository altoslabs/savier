"""Every module of the package has a test file at the mirror path."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "savier"

#: Modules without behaviour of their own.
NO_TEST_FILE = {"__init__.py", "__main__.py"}


def test_every_module_has_a_mirror_test_file() -> None:
    missing = [
        str(module.relative_to(PACKAGE))
        for module in sorted(PACKAGE.rglob("*.py"))
        if module.name not in NO_TEST_FILE
        and not (
            ROOT / "tests" / module.relative_to(PACKAGE).parent / f"test_{module.name}"
        ).exists()
    ]
    assert missing == [], f"modules without tests/<path>/test_<module>.py: {missing}"
