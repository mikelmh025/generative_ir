"""Rebuild missing GenIR paths using a single local snapshot. Dry run by default."""

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

from ChatIR.round_files import usable


def read_rounds(path, uid):
    if not path:
        return {}
    doc = json.loads(path.read_text(encoding="utf-8"))
    if str(doc["image_id"]) != uid:
        raise ValueError(f"Unexpected image_id in {path}")
    rows = {r["round"]: r for r in doc["rounds"]}
    if len(rows) != len(doc["rounds"]):
        raise ValueError(f"Duplicate round in {path}")
    return rows


def repair(root, apply=False):
    """Only create absent files. Never replace existing entries or symlinks."""
    counts = Counter()
    incomplete = {}
    folders = sorted(p for p in root.glob("image_*") if p.is_dir())
    if not folders:
        raise ValueError("Expected a snapshot root containing image_<id> folders")

    def pair(a, b, text=None):
        source = a if usable(a) else b if usable(b) else None
        if source is None and not text:
            return None
        for dst in (a, b):
            if os.path.lexists(dst):
                if not usable(dst):
                    counts["blocked_existing"] += 1
                continue
            counts["from_file" if source else "from_dialogue"] += 1
            if apply:
                if root.resolve() not in dst.resolve().parents:
                    raise ValueError(f"Refusing to write outside the snapshot: {dst}")
                data = source.read_bytes() if source else text.encode("utf-8")
                dst.parent.mkdir(parents=True, exist_ok=True)
                with dst.open("xb") as out:
                    out.write(data)
        return source

    for folder in folders:
        uid = folder.name[len("image_") :]
        if not re.fullmatch(r"[0-9]+", uid):
            continue
        counts["samples"] += 1
        dialogue_paths = (
            folder / "dialogue.json",
            root / "dialogues" / f"{uid}_dialogue.json",
        )
        rows = read_rounds(next((p for p in dialogue_paths if usable(p)), None), uid)
        pair(*dialogue_paths)
        for i in range(11):
            image = pair(
                folder / "generated_images" / f"generated_{i}.jpg",
                root / "generated_images" / f"{uid}_{i}.jpg",
            )
            if not image:
                incomplete.setdefault(uid, []).append(i)
            row = rows.get(i, {})
            pair(
                folder / "captions" / f"caption_{i}.txt",
                root / "captions" / f"{uid}_caption_{i}.txt",
                row.get("caption"),
            )
            if i:
                # Comparison i-1 describes the previous image and informs caption i.
                pair(
                    folder / "comparisons" / f"comparison_{i - 1}.txt",
                    root / "comparisons" / f"{uid}_comparison_{i - 1}.txt",
                    row.get("comparison"),
                )
    if not counts["samples"]:
        raise ValueError("No numeric image_<id> folders found")
    return {
        "mode": "apply" if apply else "preview",
        "samples": counts["samples"],
        "paths_to_restore": counts["from_file"] + counts["from_dialogue"],
        "from_file": counts["from_file"],
        "from_dialogue": counts["from_dialogue"],
        "blocked_existing": counts["blocked_existing"],
        "missing_image_rounds": incomplete,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--apply", action="store_true", help="Create missing files")
    args = parser.parse_args()
    try:
        report = repair(args.root, args.apply)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
