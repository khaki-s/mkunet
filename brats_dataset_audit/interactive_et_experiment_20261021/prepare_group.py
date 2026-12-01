#!/usr/bin/env python3
"""Prepare a fixed manifest group after probability export; never trains a model.

Default: print argv only. --execute runs the existing prepare_case.py, after
checking every probability file and output path. Use the lightmunet interpreter.
"""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True,
                        choices=("train32", "train320", "val8", "val80", "test100"))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    root = Path('/data02/chujingyi/data/SAM_unet/interactive_et_experiment_20261021')
    project = Path("/data02/chujingyi/nnUNet")
    split_file = Path("/data02/chujingyi/data/nnUNet_preprocessed/"
                      "Dataset137_BraTS2021/splits_final.json")
    raw = Path("/data02/chujingyi/data/nnUNet_raw/Dataset137_BraTS2021")
    split = json.loads(split_file.read_text())[0]
    cases = json.loads((root / "manifests" / (args.group + "_full.json")).read_text())["cases"]
    role = ("train" if args.group.startswith("train") else
            "validation" if args.group.startswith("val") else "test")
    commands = []
    for row in cases:
        case_id = row["case_id"]
        if role == "train" and case_id not in split["train"]:
            raise ValueError(f"Not in original training split: {case_id}")
        if role == "validation" and case_id not in split["val"]:
            raise ValueError(f"Not in original validation split: {case_id}")
        if role == "test" and case_id in set(split["train"]) | set(split["val"]):
            raise ValueError(f"Test case overlaps train/validation: {case_id}")
        probability = root / "predictions" / args.group / (case_id + ".npz")
        output = root / "prepared" / args.group / (case_id + ".npz")
        command = [sys.executable, str(project / "scripts/brats2021_audit_v2/"
                                      "interactive/prepare_case.py")]
        for name, flag in (("T1", "--t1"), ("T1ce", "--t1ce"),
                           ("T2", "--t2"), ("FLAIR", "--flair")):
            if name in row["modalities"]:
                source = Path(row["modalities"][name])
                if not source.is_file():
                    raise FileNotFoundError(source)
                command.extend([flag, str(source)])
        command.extend(["--probabilities", str(probability), "--probability-axis-order",
                        "zyx", "--case-id", case_id, "--split", role, "--output", str(output)])
        if role == "train":
            labels = raw / "labelsTr" / (case_id + ".nii.gz")
            if not labels.is_file():
                raise FileNotFoundError(labels)
            command.extend(["--training-labels", str(labels), "--splits-file",
                            str(split_file), "--fold", "0"])
        if args.execute:
            if not probability.is_file():
                raise FileNotFoundError(f"Export probabilities first: {probability}")
            if output.exists():
                raise FileExistsError(f"Refusing to overwrite prepared case: {output}")
        commands.append(command)
    # All path checks complete before starting any preparation.
    for command in commands:
        print(shlex.join(command), flush=True)
        if args.execute:
            subprocess.run(command, cwd=project, check=True)


if __name__ == "__main__":
    main()
