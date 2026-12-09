import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _fake(lr, n=5):
    t = lambda m, sd: dict(mean=m, sd=sd, last50=m)
    v = lambda m: {k: t(m, 0.1) for k in ("nopre", "pre", "packnet")}
    e = {k: dict(mean=0.5, sd=0.1, fixed_len_mean=0.5, slots=10.0) for k in ("nopre", "pre", "packnet_m1")}
    return dict(scenario1=dict(per_seed=[0.96] * n, success_mean=0.96), table_IV_env2=v(1.06), table_VI_env3=v(1.37),
                table_V_env1_after_env2={"eps0.0": e, "eps0.1": e}, lr=lr, n_seeds=n)


def test_report_builds_table(tmp_path):
    for lr in ("0.01", "1e-4"):
        json.dump(_fake(float(lr)), open(tmp_path / f"paper_lr{lr}.json", "w"))
    out = subprocess.run([sys.executable, os.path.join(HERE, "..", "scripts", "report.py"), str(tmp_path)],
                         capture_output=True, text=True, check=True).stdout
    assert "Table IV" in out and "MATCH" in out
    assert (tmp_path / "table.md").exists()
