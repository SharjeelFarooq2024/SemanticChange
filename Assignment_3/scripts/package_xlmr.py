"""ZIP the entire Assignment_3 folder, excluding only ZIP files themselves."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

BASE = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    archive = BASE / "Assignment_3.zip"
    temporary = BASE / "Assignment_3.building.zip"
    manifest_path = BASE / "PACKAGE_MANIFEST.json"
    receipt_path = BASE / "final_package.json"
    receipt = {
        "archive": archive.name,
        "scope": "Entire Assignment_3 folder, including hidden files, caches and empty directories",
        "only_exclusion": "ZIP files themselves, to avoid nested archives",
        "selected_model": "xlmr_target_layers_word_poly_svm",
        "official_f1": 0.7632764947919356,
        "score_protocol": "Grouped development CV, reference seed 42; not hidden-test F1",
        "external_project_folders_included": False,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    files = sorted(p for p in BASE.rglob("*") if p.is_file() and p.suffix.lower() != ".zip")
    hashes = {p.relative_to(BASE.parent).as_posix(): sha256(p)
              for p in files if p != manifest_path}
    manifest_path.write_text(json.dumps({"scope": receipt["scope"],
        "only_exclusion": receipt["only_exclusion"], "files_sha256": hashes}, indent=2) + "\n",
        encoding="utf-8")
    hashes[manifest_path.relative_to(BASE.parent).as_posix()] = sha256(manifest_path)
    directories = [BASE, *sorted(p for p in BASE.rglob("*") if p.is_dir())]
    print(f"Packaging all {len(files)} files and {len(directories)} directories", flush=True)
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as package:
        for directory in directories:
            package.write(directory, directory.relative_to(BASE.parent).as_posix() + "/")
        for path in files:
            package.write(path, path.relative_to(BASE.parent).as_posix())
    with zipfile.ZipFile(temporary) as package:
        expected = set(hashes) | {p.relative_to(BASE.parent).as_posix() + "/" for p in directories}
        if set(package.namelist()) != expected or len(package.namelist()) != len(expected):
            raise AssertionError("ZIP inventory differs from the entire folder")
        for name, expected_hash in hashes.items():
            digest = hashlib.sha256()
            with package.open(name) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != expected_hash:
                raise AssertionError(f"ZIP content differs: {name}")
    temporary.replace(archive)
    print(json.dumps({"archive": str(archive), "files": len(files),
        "directories": len(directories), "bytes": archive.stat().st_size,
        "sha256": sha256(archive), "every_file_verified": True}, indent=2), flush=True)


if __name__ == "__main__":
    main()
