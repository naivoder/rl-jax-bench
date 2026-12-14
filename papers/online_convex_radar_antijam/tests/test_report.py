import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_report_regenerates_table_from_shipped_results():
    out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "report.py"), "--dir",
                          os.path.join(ROOT, "results")], capture_output=True, text=True, check=True).stdout
    assert "| OMD-OME | SMSP (deterministic) | own previous pulse | 1 | 1.2e3 | 2051 | 2140 +- 16 (10/10) |" in out
    assert "| OMD-OME | no history | stationary | 8 | 1: 31; 3: 16; 10: 11; 30: 10 |" in out
    with open(os.path.join(ROOT, "results", "table2.md")) as f:
        assert f.read().strip() == out.strip()
