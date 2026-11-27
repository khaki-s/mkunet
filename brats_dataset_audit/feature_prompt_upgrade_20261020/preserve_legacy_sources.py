#!/usr/bin/env python3
"""Read-only source audit plus a copy-only, hash-verified historical-code snapshot."""
import ast
import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path("/data02/chujingyi/nnUNet")
OUT = Path(__file__).resolve().parent / "retention"
RESULTS = Path("/data02/chujingyi/data/nnUNet_results/Dataset137_BraTS2021")
OLD = "nnunetv2.utilities.brats2021_audit"
V2 = "nnunetv2.utilities.brats2021_audit_v2"
EXCLUDED = {"feature_injection", "interactive", "__pycache__"}
REGISTRY = ROOT / "nnunetv2/training/nnUNetTrainer/variants/brats2021_audit"
OLD_REGISTRIES = {
    "__init__.py", "nnUNetTrainer_BraTSAudit200.py",
    "nnUNetTrainer_BraTSModalityAgent300.py",
    "nnUNetTrainer_BraTSAgentV2Loss300.py",
    "nnUNetTrainer_BraTSAgentGeneralistV2Loss300.py",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def keep(path):
    if any(part in EXCLUDED for part in path.parts):
        return False
    if path.parent == REGISTRY and path.name not in OLD_REGISTRIES:
        return False
    return (path.suffix in {".py", ".json", ".md", ".sh", ".toml", ".cfg"}
            or path.name.startswith("LICENSE"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main():
    OUT.mkdir(exist_ok=True)
    snapshot = OUT / "source_before_upgrade"
    if snapshot.exists():
        raise FileExistsError("Do not replace the original source snapshot: " + str(snapshot))
    source_files = sorted({
        path for base in (ROOT / "nnunetv2", ROOT / "scripts/brats2021_audit",
                          ROOT / "scripts/brats2021_audit_v2")
        for path in base.rglob("*") if path.is_file() and keep(path)
    } | {p for p in (ROOT / "pyproject.toml", ROOT / "setup.py", ROOT / "setup.cfg")
         if p.is_file()})
    hashes = {}
    for source in source_files:
        relative = source.relative_to(ROOT)
        destination = snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        before = digest(source)
        if before != digest(destination):
            raise RuntimeError("Copy verification failed: " + str(source))
        hashes[str(relative)] = before
    write_json(OUT / "source_sha256.json", hashes)
    write_json(OUT / "snapshot_metadata.json", {
        "repository": str(ROOT), "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "scope": "Current code before the 2026-10-20 additions, not a claim of exact training-time code",
        "excluded_path_parts": sorted(EXCLUDED),
        "files": len(hashes), "bytes": sum(p.stat().st_size for p in source_files),
        "contains_patient_data_or_checkpoints": False,
        "writes_to_source_or_results": False,
    })

    imports = []
    for path in source_files:
        if path.suffix != ".py":
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            elif isinstance(node, ast.Import):
                modules = [x.name for x in node.names]
            else:
                continue
            for module in modules:
                if module == OLD or module.startswith(OLD + "."):
                    imports.append({"file": str(path.relative_to(ROOT)), "line": node.lineno,
                                    "module": module,
                                    "outside_legacy_package": not str(path.relative_to(ROOT)).startswith(
                                        "nnunetv2/utilities/brats2021_audit/")})
    write_json(OUT / "legacy_imports.json", imports)

    classes = {}
    for path in REGISTRY.glob("*.py"):
        if path.name not in OLD_REGISTRIES:
            continue
        for node in ast.parse(path.read_text()).body:
            if not isinstance(node, ast.ClassDef):
                continue
            classes[node.name] = {
                "registry": str(path.relative_to(ROOT)), "line": node.lineno,
                "bases": [ast.unparse(x) for x in node.bases],
                "class_options": {target.id: ast.unparse(statement.value)
                                  for statement in node.body if isinstance(statement, ast.Assign)
                                  for target in statement.targets if isinstance(target, ast.Name)},
            }
    write_json(OUT / "public_trainer_registry.json", classes)

    rows, contracts = [], {}
    for directory in sorted(RESULTS.glob("nnUNetTrainer_BraTS*")):
        name = directory.name.split("__")[0]
        fold = directory / "fold_0"
        if not fold.is_dir():
            continue
        children = sorted(p for p in fold.iterdir() if p.is_dir())
        rows.append({
            "trainer": name,
            "registered_now": name in classes,
            "registry": classes.get(name, {}).get("registry", ""),
            "fold_path": str(fold),
            "checkpoints": ";".join(p.name for p in sorted(fold.glob("checkpoint*.pth"))),
            "output_directories": ";".join(p.name for p in children),
        })
        saved = fold / "agent_v2_source_hashes.json"
        if saved.is_file():
            record = json.loads(saved.read_text())
            comparison = []
            for relative, old_digest in record.items():
                if relative == "trainer_registry":
                    source = REGISTRY / "nnUNetTrainer_BraTSAgentV2Loss300.py"
                elif relative == "generalist_trainer_registry":
                    source = REGISTRY / "nnUNetTrainer_BraTSAgentGeneralistV2Loss300.py"
                else:
                    source = ROOT / "nnunetv2/utilities/brats2021_audit_v2" / relative
                copy = snapshot / source.relative_to(ROOT)
                comparison.append({"path": relative, "saved_sha256": old_digest,
                                   "snapshot_sha256": digest(copy) if copy.is_file() else None,
                                   "match": copy.is_file() and digest(copy) == old_digest})
            archived_hash = OUT / "saved_training_hashes" / name / saved.name
            archived_hash.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(saved, archived_hash)
            current_keys = {
                str(p.relative_to(snapshot / "nnunetv2/utilities/brats2021_audit_v2"))
                for p in (snapshot / "nnunetv2/utilities/brats2021_audit_v2").rglob("*.py")
            }
            contracts[name] = {
                "comparison": comparison,
                "matched_saved_files": sum(x["match"] for x in comparison),
                "saved_files": len(record),
                "additional_current_module_paths": sorted(current_keys - set(record)),
                "note": "Even if all saved files match, newly added .py paths change whole-package contracts.",
            }
    with (OUT / "models_and_outputs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(OUT / "saved_training_hash_comparison.json", contracts)
    print(json.dumps({"snapshot_files": len(hashes), "legacy_imports": len(imports),
                      "preserved_result_models": len(rows),
                      "missing_historical_trainer_names": [
                          row["trainer"] for row in rows if not row["registered_now"]]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
