"""Run the whole analysis again, in the order of the pipeline graph (figure fig_pipeline_dag).

Usage (from the project folder):
  python code/run_pipeline.py .                 rebuild everything from the saved raw downloads (Bronze)
  python code/run_pipeline.py . --download      first download the FDIC data, FOMC minutes, and FRED series again
  python code/run_pipeline.py . --from step8    start at one step (e.g. after changing the models)

Refreshing with a new quarter: change the last report date in step1_download.py (and add the new
minutes to its list of meetings), and the end date in step1b_download_macro.py, then run with
--download. The time splits in step 4 (training to 2024, validation 2025, test 2026) stay as they are,
so the new quarter is scored as an extra test quarter.
Step 3c is never run here: it rewrites the review packets and would erase the human labels in them.
The script stops at the first step that fails.
"""
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent
DOWNLOADS = ["step1_download.py", "step1b_download_macro.py"]
ORDER = [  # every script comes after all the scripts whose files it reads (checked by tests/test_pipeline_order.py)
    "step2_text.py", "step3_finbert_tfidf.py", "step4_fdic_eda.py", "step3b_review_precision.py",
    "step3d_score_human_review.py", "step3e_score_single_pass_review.py", "step5_quarterly_models.py", "step5b_lag_robustness.py", "step6_figures.py",
    "step7_prep_checks.py", "step8_models.py", "step9_text_vs_macro.py", "step10_final_figures.py",
    "step11_foundational_eda.py", "step12_threshold_drift.py", "step14_backtest_subgroups.py",
    "step13_pipeline_diagram.py",
]


def main(argv):
    project = Path(argv[1]).resolve()
    steps = (DOWNLOADS if "--download" in argv else []) + ORDER
    if "--from" in argv:
        start = argv[argv.index("--from") + 1]
        first = next(i for i, s in enumerate(steps) if s.startswith(start + "_"))
        steps = steps[first:]
    steps.append("../dashboard/build_dashboard.py")
    for script in steps:
        t0 = time.time()
        print(f"--- {script}", flush=True)
        subprocess.run([sys.executable, str(CODE / script), str(project)], check=True)
        print(f"--- {script} finished in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv)
