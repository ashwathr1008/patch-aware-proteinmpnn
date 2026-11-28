"""Check/install the direct-inference dependencies under this folder only."""
import argparse
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import bootstrap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true")
    parser.add_argument("--inspect-checkpoints", action="store_true")
    args = parser.parse_args()
    missing = []
    for module in ("torch", "numpy", "omegaconf", "yaml"):
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(module)
    if missing and args.install:
        temporary = bootstrap.HERE / ".tmp"
        temporary.mkdir(exist_ok=True)
        environment = dict(os.environ, TMP=str(temporary), TEMP=str(temporary), TMPDIR=str(temporary), PYTHONDONTWRITEBYTECODE="1")
        command = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir",
                   "--target", str(bootstrap.HERE / ".deps"), "-r", str(bootstrap.HERE / "requirements-cpu.txt")]
        if "torch" in missing:
            command += ["torch"]
        if "numpy" in missing:
            command += ["numpy"]
        subprocess.run(command, env=environment, check=True)
        bootstrap.configure()
        importlib.invalidate_caches()
    report = {"python": sys.version, "executable": sys.executable, "dependencies": {}}
    for module in ("torch", "numpy", "omegaconf", "yaml"):
        loaded = importlib.import_module(module)
        report["dependencies"][module] = {"version": str(getattr(loaded, "__version__", "unknown")), "path": loaded.__file__}
    import torch
    report["cpu_arithmetic_check"] = (torch.ones(8, 8, device="cpu") @ torch.ones(8, 8)).sum().item() == 512
    if args.inspect_checkpoints:
        report["checkpoints"] = {}
        for path in sorted((bootstrap.PROJECT / "ThermoMPNN-D/model_weights").glob("*.ckpt")):
            try:
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                state = checkpoint["state_dict"]
                report["checkpoints"][path.name] = {"safe_load": True, "keys": list(checkpoint),
                    "state_keys": len(state), "sample_keys": list(state)[:4]}
            except Exception as error:
                report["checkpoints"][path.name] = {"safe_load": False, "error": str(error)}
    destination = bootstrap.HERE / "runtime/dependency_report.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
