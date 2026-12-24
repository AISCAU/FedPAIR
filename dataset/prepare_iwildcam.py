"""Prepare iWildCam 2020 client splits from cached arrays or the 256px archive.

The competition test JSON has no per-image labels. Match its images to WCS
camera-trap annotations and check the same method on known training labels.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image


NAME = "iWildCam"
SEED = 100
NUM_CLIENTS = 20
CLUSTER_TARGETS = {0: 30, 17: 28, 42: 32}
RAW = Path(__file__).resolve().parent / "raw"
CACHE = "iwildcam2020_top10"
CATEGORY_IDS = (372, 374, 96, 317, 10, 3, 2, 371, 71, 6)


def add_metadata(config):
    """Map consecutive class labels back to the original species IDs."""
    config["original_category_ids"] = CATEGORY_IDS


def load_iwildcam(path):
    """Load RGB images and map species IDs to labels in CATEGORY_IDS order."""
    with np.load(path, allow_pickle=False) as archive:
        x, y = archive["x"], archive["y"]
    if y.ndim != 1 or not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"{path}: expected one integer category ID per image")
    if x.dtype != np.uint8 or x.shape != (len(y), 64, 64, 3):
        raise ValueError(f"{path}: expected uint8 RGB images with shape (N, 64, 64, 3)")
    classes = set(np.unique(y))
    if classes == set(CATEGORY_IDS):
        mapping = {label: i for i, label in enumerate(CATEGORY_IDS)}
        y = np.array([mapping[label] for label in y], dtype=np.int64)
    elif classes != set(range(10)):
        raise ValueError(f"{path}: expected the ten original species IDs or labels 0-9")
    return x, y.astype(np.int64, copy=False)


def load_raw(raw_dir):
    """Reuse a complete cache or convert the local image archive once."""
    folder = raw_dir
    files = ("train.npz", "test.npz")
    if not any((folder / name).exists() for name in files):
        folder = raw_dir / CACHE
    if not any((folder / name).exists() for name in files):
        convert_sources(raw_dir, folder)
    if not all((folder / name).is_file() for name in files):
        raise FileNotFoundError(f"Incomplete iWildCam cache at {folder}. Supply train.npz and test.npz.")
    return tuple(load_iwildcam(folder / name) for name in files)


def metadata_key(row):
    return tuple(row[k] for k in ("datetime", "width", "height", "frame_num", "seq_num_frames"))


def ordered_matches(choices):
    """Bound every possible increasing alignment by its earliest and latest rows."""
    first, last = [], []
    try:
        for indices in choices:
            first.append(min(i for i in indices if not first or i > first[-1]))
        for indices in reversed(choices):
            last.append(max(i for i in indices if not last or i < last[-1]))
    except ValueError as exc:
        raise ValueError("Competition images do not follow the WCS metadata order") from exc
    return zip(first, reversed(last))


def match_split(rows, images, index, labels, training_labels=None):
    # Unambiguous metadata matches establish the camera correspondence.
    cameras = defaultdict(set)
    for row in rows:
        matches = index[metadata_key(row)]
        if len(matches) == 1:
            cameras[row["location"]].add(images[matches[0]]["location"])
    if any(len(cameras[row["location"]]) != 1 for row in rows):
        raise ValueError("Missing or conflicting WCS camera correspondence")

    # All frames of a competition sequence must map to the same WCS sequence.
    sequences, choices = {}, []
    for row in rows:
        candidates = [i for i in index[metadata_key(row)]
                      if images[i]["location"] in cameras[row["location"]]]
        choices.append(candidates)
        ids = {images[i]["seq_id"] for i in candidates}
        seq = row["seq_id"]
        sequences[seq] = sequences.get(seq, ids) & ids
    for row, candidates in zip(rows, choices):
        allowed = sequences[row["seq_id"]]
        candidates[:] = [i for i in candidates if images[i]["seq_id"] in allowed]

    selected = []
    for row, candidates, (lo, hi) in zip(rows, choices, ordered_matches(choices)):
        possible = {labels[images[i]["id"]] for i in candidates if lo <= i <= hi}
        if training_labels is not None and training_labels[row["id"]] not in possible:
            raise ValueError(f"Training label disagrees with WCS for {row['id']}")
        if possible.isdisjoint(CATEGORY_IDS):
            continue
        if lo != hi:
            raise ValueError(f"Ambiguous WCS match for target image {row['id']}")
        selected.append((row["file_name"], possible.pop()))
    return selected, {next(iter(ids)) for ids in cameras.values()}


def select_images(source):
    wcs_path = source / "wcs_camera_traps.json.zip"
    alternate = source / CACHE / "sources" / wcs_path.name
    if not wcs_path.is_file() and alternate.is_file():
        wcs_path = alternate
    with ZipFile(wcs_path) as archive, archive.open("wcs_camera_traps.json") as file:
        wcs = json.load(file)
    labels = {a["image_id"]: a["category_id"] for a in wcs.pop("annotations")}
    images = wcs["images"]
    train = json.loads((source / "iwildcam2020_train_annotations.json").read_bytes())
    test = json.loads((source / "iwildcam2020_test_information.json").read_bytes())
    truth = {a["image_id"]: a["category_id"] for a in train.pop("annotations")}
    index = {metadata_key(row): [] for split in (train, test) for row in split["images"]}
    for i, image in enumerate(images):
        key = metadata_key(image)
        if key in index:
            index[key].append(i)

    training, train_cams = match_split(train["images"], images, index, labels, truth)
    testing, test_cams = match_split(test["images"], images, index, labels)
    if train_cams & test_cams:
        raise ValueError("Training and test cameras overlap")
    names = {name for split in (training, testing) for name, _ in split}
    if len(names) != len(training) + len(testing):
        raise ValueError("Duplicate competition image names")
    for split in (training, testing):
        counts = Counter(label for _, label in split)
        if set(counts) != set(CATEGORY_IDS):
            raise ValueError("Each split must include all ten FedPAIR species")
    return {"train": training, "test": testing}


def read_images(archive, split, rows):
    """Read in archive order for locality, storing rows in competition order."""
    members = [archive.getinfo(f"256_images/{split}/images/{name}") for name, _ in rows]
    x = np.empty((len(rows), 64, 64, 3), dtype=np.uint8)
    for i in sorted(range(len(rows)), key=lambda i: members[i].header_offset):
        with Image.open(BytesIO(archive.read(members[i]))) as image:
            x[i] = image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
    return x, np.asarray([label for _, label in rows], dtype=np.int64)


def convert_sources(source_dir, output_dir):
    if any((output_dir / name).exists() for name in ("train.npz", "test.npz")):
        raise FileExistsError(f"Choose a new output directory or reuse the archives at {output_dir}.")
    archive_path = source_dir / "iwildcam2020_256.zip"
    if not archive_path.is_file():
        raise FileNotFoundError(
            f"Missing {archive_path}. Provide the four source files or a train.npz and test.npz cache.")
    splits = select_images(source_dir)
    for name, rows in splits.items():
        print(f"{name}: {len(rows)} verified images", flush=True)
    with ZipFile(archive_path) as archive:
        arrays = {name: read_images(archive, name, rows) for name, rows in splits.items()}
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, (x, y) in arrays.items():
        with (output_dir / f"{name}.npz").open("xb") as file:
            np.savez(file, x=x, y=y)
    print(f"Saved iWildCam arrays in {output_dir}")


def main():
    # Keep the original --source_dir / --output_dir conversion command working.
    if any(arg.split("=", 1)[0] in ("--source_dir", "--convert-only") for arg in sys.argv[1:]):
        parser = argparse.ArgumentParser(description="Convert the iWildCam sources to NPZ archives.")
        parser.add_argument("--convert-only", action="store_true")
        parser.add_argument("--source_dir", type=Path, default=RAW)
        parser.add_argument("--output_dir", type=Path, default=RAW / CACHE)
        args = parser.parse_args()
        try:
            convert_sources(args.source_dir, args.output_dir)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        return

    if __package__:
        from .prepare_common import run_dataset
    else:
        from prepare_common import run_dataset
    run_dataset(NAME, load_raw, CLUSTER_TARGETS, seed=SEED, num_clients=NUM_CLIENTS,
                add_metadata=add_metadata)


if __name__ == "__main__":
    main()
