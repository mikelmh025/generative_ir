"""Check nested GenIR outputs before evaluation. No GPU or model imports."""
import argparse
from pathlib import Path


def missing_rounds(folder, rounds):
    images = folder / "generated_images"
    missing = []
    for i in range(rounds + 1):
        path = images / f"generated_{i}.jpg"
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(i)
    return missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing image_<id> folders")
    parser.add_argument("--rounds", type=int, default=10, help="Refinement rounds after round 0")
    args = parser.parse_args()
    if args.rounds < 0:
        parser.error("--rounds must be non-negative")
    folders = sorted(p for p in args.root.glob("image_*") if p.is_dir())
    if not folders:
        parser.error("No image_<id> directories found. Check the dataset root.")
    incomplete = 0
    for folder in folders:
        missing = missing_rounds(folder, args.rounds)
        if missing:
            incomplete += 1
            print(f"{folder.name} missing rounds {', '.join(map(str, missing))}")
    print(f"{len(folders)} folders checked, {incomplete} incomplete")
    return int(incomplete > 0)


if __name__ == "__main__":
    raise SystemExit(main())
