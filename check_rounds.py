"""Check nested GenIR outputs before evaluation. No GPU or model imports."""
import argparse
import json
from pathlib import Path


def missing_rounds(folder, rounds):
    images = folder / "generated_images"
    missing = []
    for i in range(rounds + 1):
        path = images / f"generated_{i}.jpg"
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(i)
    return missing


def expected_folders(path):
    """Read literal IDs or the repository's VisDial query list."""
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        entries = json.loads(text)
        if not isinstance(entries, list):
            raise ValueError("Expected a JSON array of string IDs or query objects")
    else:
        entries = [line.strip() for line in text.splitlines() if line.strip()]

    names = set()
    for number, item in enumerate(entries, 1):
        if isinstance(item, dict) and isinstance(item.get("img"), str):
            item = Path(item["img"]).stem
        if not isinstance(item, str) or not item.strip() or any(c in item for c in "/\\\0"):
            raise ValueError(f"Invalid ID or query at entry {number} in {path}")
        names.add("image_" + item.strip())
    if not names:
        raise ValueError(f"No IDs found in {path}")
    return names


def check(root, rounds, expected=None):
    if rounds < 0:
        raise ValueError("--rounds must be non-negative")
    if not root.is_dir():
        raise ValueError("No image_<id> directories found. Check the dataset root.")
    folders = sorted(p for p in root.glob("image_*") if p.is_dir())
    if not folders and not expected:
        raise ValueError("No image_<id> directories found. Check the dataset root.")
    missing = {}
    for folder in folders:
        gaps = missing_rounds(folder, rounds)
        if gaps:
            missing[folder.name] = gaps
    absent = sorted((expected or set()) - {p.name for p in folders})
    return {
        "rounds": rounds,
        "folders_checked": len(folders),
        "incomplete_folders": len(missing),
        "missing_rounds": missing,
        "missing_folders": absent,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing image_<id> folders")
    parser.add_argument("--rounds", type=int, default=10, help="Refinement rounds after round 0")
    parser.add_argument("--expected-ids", type=Path, help="One ID per line or a JSON array of IDs or VisDial queries")
    parser.add_argument("--json", action="store_true", help="Print the report as JSON")
    args = parser.parse_args(argv)
    try:
        expected = expected_folders(args.expected_ids) if args.expected_ids else None
        report = check(args.root, args.rounds, expected)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for name, gaps in report["missing_rounds"].items():
            print(f"{name} missing rounds {', '.join(map(str, gaps))}")
        for name in report["missing_folders"]:
            print(f"{name} missing folder")
        print(f"{report['folders_checked']} folders checked, {report['incomplete_folders']} incomplete")
    return int(bool(report["incomplete_folders"] or report["missing_folders"]))


if __name__ == "__main__":
    raise SystemExit(main())
