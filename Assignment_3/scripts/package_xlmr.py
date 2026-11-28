"""Package the current main model without changing historical experiments."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "Assignment_3"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
from Assignment_3.src.deliverables import current_deliverable


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    archive = BASE / "xlmr_final_package.zip"
    manifest_path = BASE / "PACKAGE_MANIFEST.json"
    receipt_path = BASE / "final_package.json"
    # Preserve the historical package's supporting source and permitted data.
    # Only Assignment_3 is written; the additional trees are read-only inputs.
    roots = [BASE, ROOT / "src", ROOT / "tests", ROOT / "configs",
             ROOT / "Assignment_2/src", ROOT / "Assignment_2/tests",
             ROOT / "Assignment_2/configs", ROOT / "data/raw/dev/SV"]
    candidates = {p for folder in roots for p in folder.rglob("*") if p.is_file()}
    candidates.update([ROOT / "README.md", ROOT / "requirements.txt",
                       ROOT / "Assignment_2/evaluate.py"])
    excluded_parts = {".deps", "__pycache__", ".pytest_cache", "model_cache", ".git"}
    files = sorted(p for p in candidates if p.is_file()
                   and not excluded_parts.intersection(p.relative_to(ROOT).parts)
                   and p.suffix.lower() not in {".zip", ".pyc", ".pyo"}
                   and p not in {manifest_path, receipt_path}
                   and not p.name.startswith(("features.partial.", "inference_features."))
                   and current_deliverable(p))
    verification = json.loads((BASE / "best_xlmr/results/verification.json").read_text())
    ablations = json.loads((BASE / "best_xlmr/ablations/verification.json").read_text())
    with (BASE / "best_xlmr/ablations/summary.csv").open(newline="") as stream:
        full = next(row for row in csv.DictReader(stream) if row["variant"] == "full")
    checkpoint = BASE / "best_xlmr/artifacts/model.joblib"
    if sha256(checkpoint) != verification["checkpoint_sha256"]:
        raise AssertionError("Main checkpoint differs from the verified checkpoint")
    if verification["reference_check"]["status"] != "exact_match":
        raise AssertionError("Main reference predictions are not verified")
    metadata = {
        "selected_model": "xlmr_target_layers_word_poly_svm",
        "encoder": "FacebookAI/xlm-roberta-base",
        "official_f1": verification["official_f1"],
        "score_protocol": "Five-fold grouped development CV, reference seed 42; not hidden-test F1",
        "three_seed_mean_official_f1": float(full["mean_official_f1"]),
        "three_seed_std_official_f1": float(full["std_over_split_seeds"]),
        "main_checkpoint_sha256": verification["checkpoint_sha256"],
        "ablation_prediction_sets_verified": ablations["official_prediction_sets_verified"],
        "ablation_checkpoints_replayed": ablations["primary_seed_checkpoints_replayed"],
        "historical_comparisons_included": True,
        "pretrained_weights_included": False,
        "readme": "Assignment_3/best_xlmr/README.md",
        "reproduce": "python -B Assignment_3/best_xlmr/run.py reproduce --data-dir data/raw/dev/SV --allow-download",
        "supporting_files": "Existing shared source, tests, configs, Assignment_2 dependencies and permitted reference data are included; they are read-only packaging inputs.",
    }
    manifest = {**metadata, "files_sha256": {
        p.relative_to(ROOT).as_posix(): sha256(p) for p in files}}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    files.append(manifest_path)
    temporary = BASE / "xlmr_final_package.building.zip"
    print(f"Packaging {len(files)} files", flush=True)
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as package:
        for path in files:
            package.write(path, path.relative_to(ROOT).as_posix())
    # Check both ZIP CRCs and the uncompressed content against source SHA-256s.
    with zipfile.ZipFile(temporary) as package:
        expected = {p.relative_to(ROOT).as_posix() for p in files}
        if set(package.namelist()) != expected or len(package.namelist()) != len(expected):
            raise AssertionError("Archive file inventory differs")
        for name, expected_hash in manifest["files_sha256"].items():
            digest = hashlib.sha256()
            with package.open(name) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != expected_hash:
                raise AssertionError(f"Archive content mismatch: {name}")
        if json.loads(package.read("Assignment_3/PACKAGE_MANIFEST.json")) != manifest:
            raise AssertionError("Archive manifest differs")
    temporary.replace(archive)
    receipt = {"archive": archive.name, "bytes": archive.stat().st_size,
               "sha256": sha256(archive), "files": len(files),
               "archive_content_verified": True, **metadata}
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
