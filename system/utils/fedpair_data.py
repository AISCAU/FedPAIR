"""Read and validate precomputed FedPAIR image splits."""

import json
from pathlib import Path

import numpy as np
import torch

DATASETS = Path(__file__).resolve().parents[2] / "dataset"


def _read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        if archive.files != ["data"]:
            return {key: archive[key] for key in archive.files}
    # Legacy PFLlib archives store a pickled dict. Only use trusted datasets.
    with np.load(path, allow_pickle=True) as archive:
        return archive["data"].item()


def _images(data):
    x = torch.as_tensor(data["x"], dtype=torch.float32)
    if not x.numel() or not (-1 <= x.min() and x.max() <= 1):
        raise ValueError("Expected normalized fedpair_image_v1 pixels in [-1, 1]")
    return x


def validate_prepared_split(args):
    """Require the selected script's split before starting any training work."""
    name, seed = args.dataset, args.fedpair_seed
    root = Path(args.fedpair_data_dir) if args.fedpair_data_dir else DATASETS / name / f"seed_{seed}"
    manifest = root / "config.json"
    command = f"python dataset/prepare_{name.lower()}.py"
    if args.fedpair_data_dir and not root.exists():
        command += f' --output_dir "{root}"'
    if not manifest.is_file():
        raise FileNotFoundError(
            f"No prepared {name} split for seed {seed}. Missing {manifest}. Run {command} first.")
    config = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("schema") != "fedpair_image_v1":
        raise ValueError(f"Invalid split manifest {manifest}. Expected fedpair_image_v1.")
    if config.get("dataset_name") != name or config.get("seed") != seed:
        raise ValueError(
            f"Split mismatch at {manifest}. Expected {name} seed {seed}, "
            f"found {config.get('dataset_name')} seed {config.get('seed')}. "
            f"Check fedpair_data_dir and SEED in dataset/prepare_{name.lower()}.py.")
    count = args.num_clients + args.num_new_clients
    available = config.get("num_clients")
    if type(available) is not int or count > available or args.num_classes != config.get("num_classes"):
        raise ValueError(f"Check num_clients, num_new_clients and num_classes against {manifest}.")
    required = ["reserved/fext_train.npz", "test/pool.npz"]
    required.extend(f"train/{i}.npz" for i in range(count))
    for relative in required:
        if not (root / relative).is_file():
            raise FileNotFoundError(
                f"Incomplete {name} split for seed {seed}. Missing {root / relative}. "
                f"Restore the file or run {command} with --output_dir pointing to a new directory.")
    return root


def load_fedpair_data(args, seed):
    """Use the script's split for every run, even if the training RNG seed is offset."""
    root = validate_prepared_split(args)
    count = args.num_clients + args.num_new_clients
    public = _read_npz(root / "reserved/fext_train.npz")
    test = _read_npz(root / "test/pool.npz")
    if any(len(data["x"]) != len(data["source_indices"]) for data in (public, test)):
        raise ValueError("Expected a source index for each auxiliary and test image")
    if np.intersect1d(public["source_indices"], test["source_indices"]).size:
        raise ValueError("FExt auxiliary data overlap the evaluation pool")
    auxiliary = _images(public)
    pool = _images(test), torch.as_tensor(test["y"], dtype=torch.long)
    trains = []
    for i in range(count):
        data = _read_npz(root / "train" / f"{i}.npz")
        x = _images(data)
        y = torch.as_tensor(data["y"], dtype=torch.long)
        trains.append((x, y))
    views = [slice(0, len(pool[1]))] * count
    if auxiliary.ndim != 4 or auxiliary.size(1) not in (1, 3):
        raise ValueError("FedPAIR expects NCHW grayscale or RGB images")
    for x, y in [*trains, pool]:
        if x.shape[1:] != auxiliary.shape[1:] or y.shape != (len(x),) or not len(x):
            raise ValueError("Expected non-empty image splits with matching shapes and labels")
        if y.min() < 0 or y.max() >= args.num_classes:
            raise ValueError("Expected labels in [0, num_classes)")
    if args.few_shot > 0:
        for i, (x, y) in enumerate(trains):
            keep = torch.cat([torch.where(y == c)[0][:args.few_shot] for c in y.unique()])
            trains[i] = x[keep], y[keep]
    return trains, auxiliary, pool, views
