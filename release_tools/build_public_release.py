"""Export a Git revision without local links; normalize only path metadata.

Never edits the source checkout or frozen scientific files. Public exports have
their own manifests and disclose original/public hashes for changed JSON bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile
import zipfile


# The existing report sanitizer tests intentionally use the literal user example.
PRIVATE_PATH = re.compile(rb"/(?:Users|home)/(?!example/)[A-Za-z0-9_.-]+/")
TOKEN = re.compile(rb"(?:gh[pousr]_|github_pat_|hf_)[A-Za-z0-9_]{25,}")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalize(value, pointer=""):
    changed = []
    if isinstance(value, dict):
        output = {}
        for key, item in value.items():
            escaped = key.replace("~", "~0").replace("/", "~1")
            output[key], fields = normalize(item, pointer + "/" + escaped)
            changed.extend(fields)
        return output, changed
    if isinstance(value, list):
        output = []
        for index, item in enumerate(value):
            new, fields = normalize(item, pointer + "/" + str(index))
            output.append(new)
            changed.extend(fields)
        return output, changed
    if isinstance(value, str) and PRIVATE_PATH.match(value.encode()):
        if pointer.rsplit("/", 1)[-1] not in {"tasks", "out", "adapter", "directory"}:
            raise ValueError("unexpected private path field: " + pointer)
        for anchor in ("/artifacts/", "/results/", "/models/"):
            if anchor in value:
                return anchor.lstrip("/") + value.split(anchor, 1)[1], [pointer]
        raise ValueError("cannot make path project-relative: " + pointer)
    return value, []


def export(source, revision, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    commit = subprocess.check_output(["git", "rev-parse", revision], cwd=source, text=True).strip()
    archive = subprocess.check_output(["git", "archive", "--format=tar", commit], cwd=source)
    destination.mkdir(parents=True)
    changes, omitted = [], []
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar:
            path = Path(member.name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("unsafe archive path")
            if member.isdir():
                continue
            if not member.isfile() or path.parts[0] in {".cache", ".venv", "artifacts", "dist"}:
                omitted.append(member.name)
                continue
            data = tar.extractfile(member).read()
            if path.suffix == ".json" and PRIVATE_PATH.search(data):
                normalized, fields = normalize(json.loads(data))
                public = (json.dumps(normalized, indent=2, ensure_ascii=False) + "\n").encode()
                if not fields:
                    raise ValueError("private path outside expected JSON value: " + member.name)
                changes.append({"file": member.name, "original_sha256": sha(data),
                                "public_sha256": sha(public), "changed_json_fields": fields,
                                "change": "Only local path metadata becomes project-relative; all other JSON values are identical."})
                data = public
            if PRIVATE_PATH.search(data) or TOKEN.search(data):
                raise ValueError("private path or credential-like content in export: " + member.name)
            target = destination / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    mapping = {
        "schema": "world_model_publication_paths_v1", "source_commit": commit,
        "changed_files": changes,
        "interpretation": "Historical receipts and frozen development config hashes identify original measured bytes. This mapping binds the public path-normalized copies. Scientific source, models, task manifests, episode records and numerical metrics are unchanged.",
        "omitted_local_links": omitted,
    }
    mapping_path = destination / "results/v2/publication-path-normalization.json"
    if (destination / "results/v2/experiment-freeze.json").exists():
        mapping_path.write_text(json.dumps(mapping, indent=2) + "\n")
    else:
        (destination / "PUBLICATION-PATHS.json").write_text(json.dumps(mapping, indent=2) + "\n")
    return {"source_commit": commit, "normalizations": len(changes), "omitted_links": len(omitted)}


def package(root, output):
    root, output = Path(root), Path(output)
    files = sorted(p for p in root.rglob("*") if p.is_file()
                   and not {".git", ".cache", ".venv", "__pycache__"}.intersection(p.relative_to(root).parts)
                   and p.name != "PACKAGE-MANIFEST.json")
    manifest = [{"file": str(p.relative_to(root)), "bytes": p.stat().st_size,
                 "sha256": sha(p.read_bytes())} for p in files]
    content = (json.dumps({"schema": "public_release_manifest_v1", "files": manifest}, indent=2) + "\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, "world-model-recovery/" + str(path.relative_to(root)))
        archive.writestr("world-model-recovery/PACKAGE-MANIFEST.json", content)
    return {"files": len(files), "bytes": output.stat().st_size, "sha256": sha(output.read_bytes())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--zip", type=Path)
    args = parser.parse_args()
    result = export(args.source, args.revision, args.out)
    if args.zip:
        result["package"] = package(args.out, args.zip)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
