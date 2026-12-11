"""Run the whole project from the raw CSV to the standardized result files, in order.

Usage (from the project root, with the virtual environment):
    .venv\\Scripts\\python Source_Code\\run_all.py            # everything (about 45-60 min on a laptop)
    .venv\\Scripts\\python Source_Code\\run_all.py 08 09      # only some steps (by number prefix)
Start and end time of each script go to Results/Tables/script_runs.csv (used in experiments.csv)
and the full console output to Results/run_log.txt.
"""
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STEPS = ["01_clean_eda.py", "02_temporal_spatial.py", "03_splits.py", "temporal_features.py",
         "07_multivariate_separability.py", "04_train_cv.py", "05_ablation.py", "06_target_rule_check.py",
         "08_tuning.py", "09_final_test.py", "10_robustness.py", "11_statistical_tests.py",
         "12_explainability.py", "13_consolidate.py"]
only = sys.argv[1:]
runs_file = ROOT / "Results" / "Tables" / "script_runs.csv"
runs = pd.read_csv(runs_file) if runs_file.exists() else pd.DataFrame(columns=["script", "start_time", "end_time",
                                                                                "seconds", "status"])
with open(ROOT / "Results" / "run_log.txt", "a", encoding="utf-8") as log:
    for step in STEPS:
        if only and not any(step.startswith(o) for o in only):
            continue
        start = datetime.now()
        print(f"=== {step} started {start:%H:%M:%S}", flush=True)
        log.write(f"\n=== {step} {start.isoformat(timespec='seconds')}\n")
        proc = subprocess.run([sys.executable, "-u", step], cwd=HERE, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", env={**__import__("os").environ,
                                                                       "PYTHONIOENCODING": "utf-8"})
        log.write(proc.stdout + proc.stderr)
        end = datetime.now()
        status = "ok" if proc.returncode == 0 else f"error {proc.returncode}"
        runs = runs[runs.script != step].reset_index(drop=True)
        runs.loc[len(runs)] = [step, start.isoformat(timespec="seconds"), end.isoformat(timespec="seconds"),
                               round((end - start).total_seconds(), 1), status]
        runs.to_csv(runs_file, index=False)
        print(f"=== {step} {status} in {(end - start).total_seconds():.0f}s", flush=True)
        if proc.returncode != 0:
            print(proc.stderr[-3000:])
            sys.exit(1)
print("all requested steps finished")
