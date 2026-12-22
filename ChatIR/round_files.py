"""Resolve GenIR outputs without borrowing another round or experiment."""

from pathlib import Path


def usable(path):
    """A missing or empty file is not an evaluation example."""
    return path.is_file() and path.stat().st_size > 0


def round_path(directory, image_id, round_id, kind="image"):
    """Accept the snapshot root, its flat subfolder, or a custom flat folder."""
    folder, stem, ext = {
        "image": ("generated_images", "generated", "jpg"),
        "caption": ("captions", "caption", "txt"),
    }[kind]
    directory = Path(directory)
    root = directory.parent if directory.name == folder else directory
    flat = (
        f"{image_id}_{round_id}.jpg"
        if kind == "image"
        else f"{image_id}_caption_{round_id}.txt"
    )
    nested = root / f"image_{image_id}" / folder / f"{stem}_{round_id}.{ext}"
    candidates = [directory / flat, nested]
    if root == directory:
        candidates.append(root / folder / flat)
    for path in candidates:
        if usable(path):
            return str(path)
    return None
