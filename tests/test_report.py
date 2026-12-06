"""Report checks: every table and number macro used in main.tex is generated from results/."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HAVE = (ROOT / "results" / "q4_summary.csv").exists()
NEWCOMMAND = re.compile(r"\\newcommand\{\\(\w+)\}")


@pytest.mark.skipif(not HAVE, reason="results not available")
def test_report_uses_only_generated_tables_and_macros():
    from retention_rl.tables import run
    run()
    tex = (ROOT / "report" / "main.tex").read_text(encoding="utf-8")
    numbers = (ROOT / "report" / "tables" / "numbers.tex").read_text(encoding="utf-8")
    defined = set(NEWCOMMAND.findall(numbers)) | set(NEWCOMMAND.findall(tex))
    for name in re.findall(r"\\gen(?:wide)?\{(\w+)\}", tex):
        assert (ROOT / "report" / "tables" / f"{name}.tex").exists(), name
    # our macros start with a capital letter; skip "\\" line breaks and the few standard capitalized ones
    used = set(re.findall(r"(?<!\\)\\([A-Z][A-Za-z]+)", tex))
    missing = sorted(used - defined - {"Big", "IfFileExists"})
    assert not missing, f"macros used in main.tex but not generated: {missing}"
