"""Run the authorized 12 fits, gated evaluation, analysis and incremental pushes."""
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "Results/swap173-20261201"
CONFIG = ROOT / "Code/scorer/run_swap173.json"


def status(phase, **details):
    RUN.mkdir(parents=True, exist_ok=True)
    value = dict(phase=phase, updated_utc=datetime.now(timezone.utc).isoformat(),
                 pid=os.getpid(), **details)
    path = RUN / "status.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)
    print(json.dumps(value), flush=True)


def run(argv, name):
    with (RUN / f"{name}.log").open("a", encoding="utf-8") as log:
        log.write("\n" + json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), argv=argv)) + "\n")
        log.flush()
        result = subprocess.run(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{name} failed with exit {result.returncode}; see {name}.log")


def main():
    # Only this process's lifetime prevents idle system sleep; no power settings
    # are changed. The user's unattended computation remains able to finish.
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    started = datetime.now(timezone.utc).isoformat()
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "runtime.json").write_text(json.dumps(dict(python=sys.executable, started_utc=started,
        supervisor_pid=os.getpid(), source_commit=subprocess.check_output(
            ["git", "-c", "safe.directory=" + str(ROOT), "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        publication_branch="ashwath/swap173-20261201"), indent=2) + "\n")
    train = [sys.executable, "-B", "Code/scorer/train_swap173.py"]
    publish = [sys.executable, "-B", "Code/scorer/publish_swap173.py"]
    try:
        status("preflight")
        run([*train, "check", "--config", str(CONFIG)], "preflight")
        status("preparing_train_validation_cache")
        run([*train, "precache", "--config", str(CONFIG)], "precache")
        status("training", expected_fits=12)
        run([*train, "train", "--config", str(CONFIG), "--resume", "--after-fit-command",
             json.dumps(publish)], "training")
        status("freezing_validation_checkpoints")
        run([*train, "select", "--config", str(CONFIG)], "selection")
        status("evaluating_test")
        if not (RUN / "test_results.json").exists():
            run([*train, "evaluate", "--config", str(CONFIG)], "evaluation")
        status("analyzing")
        run([sys.executable, "-S", "-B", "Analysis/swap173/analyze.py", "--run", str(RUN)], "analysis")
        status("publishing_analysis", completed_fits=12)
        run([*publish, "--final"], "publication")
        status("complete", completed_fits=12, analysis_published=True,
               started_utc=started)
        # Publish the completion marker too, then verify the remote again.
        run([*publish, "--final"], "publication")
    except Exception as exc:
        status("failed", error=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
