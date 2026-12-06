"""Build the report in isolation, or check its published package without TeX.

Run from any directory. Evidence is copied, never recalculated or rewritten.
Every evidence input must already match its reviewed report_manifest.json pin.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE = HERE / "source"
MANIFEST = HERE / "report_manifest.json"
PROVENANCE = "supplementary/provenance.json"
EVIDENCE = {
    "all_heads_vs_frozen.csv": "Analysis/final_report_audit/all_heads_vs_frozen.csv",
    "all_heads_vs_frozen.json": "Analysis/final_report_audit/all_heads_vs_frozen.json",
    "main_metrics_summary.csv": "Analysis/local_heads/metrics_summary.csv",
    "main_contrasts.csv": "Analysis/local_heads/contrasts.csv",
    "main_per_family.csv": "Analysis/local_heads/per_family.csv",
    "main_per_parent.csv": "Analysis/local_heads/per_parent.csv",
    "main_protocol.json": "Analysis/local_heads/protocol.json",
    "main_results_summary.json": "Analysis/local_heads/results_summary.json",
    "main_validation_selection.json": "Analysis/local_heads/validation_selection.json",
    "ablation173_metrics_summary.csv": "Analysis/swap173/metrics_summary.csv",
    "ablation173_contrasts.csv": "Analysis/swap173/contrasts.csv",
    "ablation173_protocol.json": "Analysis/swap173/protocol.json",
    "regression149_vs_zero.csv": "Analysis/final_report_audit/regression_vs_zero.csv",
    "regression149_vs_zero_details.json": "Analysis/final_report_audit/regression_vs_zero.json",
    "evaluation_parity149.json": "Analysis/final_report_audit/evaluation_parity.json",
    "af2_analysis_corrected.json": "Analysis/af2_swap_run/results/analysis_corrected.json",
    "af2_primary_final.txt": "Analysis/af2_swap_run/results/af2_primary_final.txt",
    "af2_sensitivity.json": "Analysis/af2_swap_run/results/sensitivity.json",
    "af2_sensitivity.txt": "Analysis/af2_swap_run/results/sensitivity.txt",
    "af2_report_geometry_summary.json": "Analysis/af2_swap_run/results/report_geometry_summary.json",
    "mixed_metrics.csv": "Analysis/experiment_registry/kirti_latest_20261130/mixed/metrics.csv",
    "mixed_contrasts.csv": "Analysis/experiment_registry/kirti_latest_20261130/mixed/contrasts.csv",
    "mixed_summary.json": "Analysis/experiment_registry/kirti_latest_20261130/mixed/summary.json",
    "paired_backbone_summary.json": "Analysis/paired_backbone/results/paired_backbone.json",
    "paired_backbone_per_pair.csv": "Analysis/paired_backbone/results/per_pair.csv",
    "sidechain_fit_summary.json": "Analysis/sidechain_fit/results/sidechain_fit.json",
    "sidechain_fit_per_pair.csv": "Analysis/sidechain_fit/results/per_pair.csv",
    "sidechain_fit_per_seed.csv": "Analysis/sidechain_fit/results/per_seed.csv",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_bytes((json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def inventory(source):
    members = {}
    for path in sorted(source.rglob("*")):
        require(not path.is_symlink(), f"Source symlink is not allowed: {path}")
        if path.is_file():
            name = path.relative_to(source).as_posix()
            require(not any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(source).parts),
                    f"Remove temporary/hidden source member: {name}")
            require(path.suffix in {".tex", ".bib", ".bbl", ".cls", ".pdf", ".png", ".json", ".csv", ".txt"}
                    or name == "LICENSE", f"Unexpected source member: {name}")
            require(name != "main.pdf", "Compiled main.pdf belongs outside the canonical source directory")
            members[name] = path.read_bytes()
    require({"main.tex", "main.bbl", "ref.bib", PROVENANCE} <= members.keys(), "Incomplete report source")
    return members


def member_records(members):
    return [{"member": name, "sha256": sha(data), "bytes": len(data)} for name, data in sorted(members.items())]


def package(members):
    """Fixed order, timestamps and permissions make ZIP bytes reproducible."""
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(members.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data, compresslevel=9)
    return stream.getvalue()


def verify_evidence(manifest):
    pins = {entry["path"]: entry for entry in manifest["source_files"]}
    require(len(pins) == len(manifest["source_files"]), "Duplicate evidence pins")
    required = set(EVIDENCE.values())
    required.update(path for item in manifest["items"] for path in item["sources"])
    require(required <= pins.keys(), f"Missing reviewed evidence pins: {sorted(required - pins.keys())}")
    for name, entry in pins.items():
        path = REPO / name
        require(path.resolve().is_relative_to(REPO) and path.is_file(), f"Missing/invalid evidence: {name}")
        data = path.read_bytes()
        require(sha(data) == entry["sha256"] and len(data) == entry["bytes"],
                f"Evidence changed: {name}. Review it and deliberately update its manifest pin before rebuilding.")


def page_count(pdf, log=None):
    try:
        import fitz
    except ImportError:
        if log is None:
            return None
        counts = re.findall(r"Output written on .*?\((\d+) pages?[,)]", log, flags=re.DOTALL)
        return int(counts[-1]) if counts else None
    with fitz.open(stream=pdf, filetype="pdf") as document:
        return len(document)


def check(manifest=None, source=SOURCE, pdf_path=None, archive_path=None):
    manifest = manifest if manifest is not None else read_json(MANIFEST)
    verify_evidence(manifest)
    members = inventory(source)
    require(manifest["source_tree"] == member_records(members), "Source tree differs from the built manifest")
    provenance = json.loads(members[PROVENANCE])
    require(provenance["report_date"] == manifest["date"], "Report dates disagree")
    require(provenance["archive_member_sha256"] == {name: sha(data) for name, data in members.items() if name != PROVENANCE},
            "Supplement provenance has stale source/member hashes")
    expected_crosswalk = []
    for name, evidence in sorted(EVIDENCE.items()):
        member = f"supplementary/{name}"
        data = (REPO / evidence).read_bytes()
        require(members.get(member) == data, f"Supplement differs from reviewed evidence: {member}")
        expected_crosswalk.append({"member": member, "source": evidence, "sha256": sha(data), "bytes": len(data)})
    require(provenance["supplement_sources"] == expected_crosswalk, "Supplement crosswalk is stale")
    require(manifest["build"]["script_sha256"] == sha(Path(__file__).read_bytes()), "Build script changed since publication")
    paths = {"Documentation/Final_Report/Final_Report.pdf": pdf_path or HERE / "Final_Report.pdf",
             "Documentation/Final_Report/Final_Report_LaTeX.zip": archive_path or HERE / "Final_Report_LaTeX.zip"}
    require({entry["path"] for entry in manifest["artifacts"]} == paths.keys(), "Unexpected artifact list")
    for entry in manifest["artifacts"]:
        data = paths[entry["path"]].read_bytes()
        require(sha(data) == entry["sha256"] and len(data) == entry["bytes"], f"Artifact hash mismatch: {entry['path']}")
    archive_bytes = paths["Documentation/Final_Report/Final_Report_LaTeX.zip"].read_bytes()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        require(len(archive.namelist()) == len(set(archive.namelist())), "Duplicate ZIP members")
        require(set(archive.namelist()) == members.keys(), "ZIP and canonical source have different members")
        require(archive.namelist() == sorted(members), "ZIP members are not sorted")
        require(not archive.comment, "Unexpected ZIP archive comment")
        for info in archive.infolist():
            require(info.date_time == (1980, 1, 1, 0, 0, 0)
                    and info.create_system == 3 and info.external_attr == 0o100644 << 16
                    and info.compress_type == zipfile.ZIP_DEFLATED and not info.extra and not info.comment,
                    f"Unexpected ZIP member metadata: {info.filename}")
        for name, data in members.items():
            require(archive.read(name) == data, f"ZIP/source byte mismatch: {name}")
    pages = page_count(paths["Documentation/Final_Report/Final_Report.pdf"].read_bytes())
    require(pages is None or pages == manifest["report_pages"], "PDF page count disagrees with manifest")
    require(isinstance(manifest["report_pages"], int) and manifest["report_pages"] > 0, "Invalid recorded page count")
    return {"status": "passed", "source_members": len(members), "supplement_sources": len(EVIDENCE),
            "evidence_files": len(manifest["source_files"]), "report_pages": manifest["report_pages"],
            "page_count_rechecked": pages is not None,
            "scope": "Package integrity and evidence identity, not scientific recalculation or visual inspection"}


def build(args):
    manifest = read_json(MANIFEST)
    verify_evidence(manifest)
    inventory(SOURCE)
    engine = shutil.which(args.tectonic)
    require(engine is not None, f"Tectonic executable not found: {args.tectonic}")
    version = subprocess.run([engine, "--version"], check=True, capture_output=True, text=True).stdout.strip()
    with tempfile.TemporaryDirectory(prefix="proteinmpnn-report-") as temporary:
        work = Path(temporary)
        staged = work / "source"
        shutil.copytree(SOURCE, staged)
        crosswalk = []
        for name, evidence in sorted(EVIDENCE.items()):
            data = (REPO / evidence).read_bytes()
            (staged / "supplementary" / name).write_bytes(data)
            crosswalk.append({"member": f"supplementary/{name}", "source": evidence, "sha256": sha(data), "bytes": len(data)})
        # Compilation runs in a separate directory so no auxiliary files enter the source archive.
        compilation = work / "compile"
        shutil.copytree(staged, compilation)
        command = [engine, "--untrusted", "--keep-intermediates", "--keep-logs"]
        if args.only_cached:
            command.append("--only-cached")
        command.append("main.tex")
        subprocess.run(command, cwd=compilation, check=True)
        pdf = (compilation / "main.pdf").read_bytes()
        log = (compilation / "main.log").read_text(encoding="utf-8", errors="replace")
        require(not re.search(r"undefined (?:references|citations)|(?:Reference|Citation) .*? undefined", log, re.IGNORECASE),
                "Compilation left undefined citations or references")
        pages = page_count(pdf, log)
        if args.pages is not None:
            require(pages is None or pages == args.pages, "--pages disagrees with the compiled PDF")
            pages = args.pages
        require(pages is not None and pages > 0, "Cannot count PDF pages. Install PyMuPDF or provide verified --pages.")
        shutil.copyfile(compilation / "main.bbl", staged / "main.bbl")
        old = read_json(staged / PROVENANCE)
        provenance = {
            "schema_version": 2, "report_date": args.date,
            "repository": "https://github.com/ashwathr1008/patch-aware-proteinmpnn",
            "canonical_main_experiment_commit": manifest["evidence_snapshot_commit"],
            "main_experiment": "149 features, Analysis/local_heads",
            "exploratory_feature_extension": "173 features, Analysis/swap173",
            "main_cohort": {"train": 26408, "validation": 952, "test": 885},
            "historical_provenance": old.get("historical_provenance", {
                "original_report_date": old.get("report_date"),
                "original_supplement_source_sha256": old.get("supplement_source_sha256", {}),
            }),
            "supplement_sources": crosswalk,
            "archive_member_hash_scope": "Every canonical source member except this provenance file itself",
            "archive_member_sha256": {name: sha(data) for name, data in inventory(staged).items() if name != PROVENANCE},
            "notes": [
                "The main 149-feature and exploratory 173-feature numerical results are preserved.",
                "AlphaFold2 geometry is a retrospective analysis on the 885 screened test swaps, not a trained stability head.",
                "Paired-backbone inference uses the fixed frozen scorer on variant-specific predicted backbones, without fitting a new head.",
                "The side-chain primary comparison is an exploratory clash-count preference on a selected similar-backbone subset.",
                "Expanded mixed training is a separate pipeline with its own 72.87% frozen reference.",
                "The source crosswalk identifies exact checked-in evidence bytes. No model is trained or scored by this build.",
            ],
        }
        write_json(staged / PROVENANCE, provenance)
        members = inventory(staged)
        new_pdf, new_zip = work / "Final_Report.pdf", work / "Final_Report_LaTeX.zip"
        new_pdf.write_bytes(pdf)
        new_zip.write_bytes(package(members))
        manifest.update(schema_version=2, date=args.date, report_pages=pages,
                        source_directory="Documentation/Final_Report/source", source_tree=member_records(members))
        manifest["build"] = {"engine": version, "engine_sha256": sha(Path(engine).read_bytes()),
                             "only_cached": args.only_cached, "untrusted": True,
                             "script_sha256": sha(Path(__file__).read_bytes()),
                             "archive": "Sorted paths, fixed 1980-01-01 timestamps, mode 0644, ZIP_DEFLATED level 9",
                             "archive_determinism": "Identical source bytes and zlib produce identical ZIP bytes; checks validate member bytes/metadata without recompressing",
                             "pdf_determinism": "PDF identity is recorded per build; TeX/runtime metadata may change PDF bytes"}
        manifest["artifacts"] = [{"path": f"Documentation/Final_Report/{path.name}", "sha256": sha(path.read_bytes()),
                                  "bytes": path.stat().st_size} for path in (new_pdf, new_zip)]
        # Check all staged artifacts before replacing any delivered file.
        result = check(manifest, staged, new_pdf, new_zip)
        for name, data in members.items():
            target = SOURCE / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        shutil.copyfile(new_pdf, HERE / new_pdf.name)
        shutil.copyfile(new_zip, HERE / new_zip.name)
        write_json(MANIFEST, manifest)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check existing source, ZIP, PDF, manifest and evidence without TeX")
    parser.add_argument("--tectonic", default="tectonic", help="Tectonic executable path (default: PATH)")
    parser.add_argument("--only-cached", action="store_true", help="Disallow TeX bundle downloads during compilation")
    parser.add_argument("--date", help="Reviewed report date, YYYY-MM-DD (required for a build)")
    parser.add_argument("--pages", type=int, help="Verified page count if neither PyMuPDF nor the TeX log supplies one")
    args = parser.parse_args()
    if not args.check:
        require(args.date is not None, "A build requires an explicit --date YYYY-MM-DD")
        dt.date.fromisoformat(args.date)
    print(json.dumps(check() if args.check else build(args), indent=2))


if __name__ == "__main__":
    main()
