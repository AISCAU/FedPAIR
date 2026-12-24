"""Shared FedPAIR partitioning, file layout and command-line settings."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def load_vision(dataset_class, raw_dir):
    """Read the original train and test sets from a torchvision cache."""
    data = []
    for train in (True, False):
        source = dataset_class(root=raw_dir, train=train, download=True)
        data.append((np.asarray(source.data), np.asarray(source.targets, dtype=np.int64)))
    return data


def sample_class_pairs(rng, num_clients, target):
    """Draw class pairs covering all ten classes with exactly target distinct pairs."""
    for _ in range(10000):
        pairs = np.array([np.sort(rng.choice(10, 2, replace=False)) for _ in range(num_clients)])
        if np.unique(pairs).size == 10 and np.unique(pairs, axis=0).shape[0] == target:
            return pairs
    raise ValueError(f"Could not draw {target} different class pairs covering all ten classes")


def split_indices(train_y, test_y, num_clients, seed, target=None):
    """Assign random class pairs and partition each class among its owners."""
    rng = np.random.default_rng(seed)
    if num_clients < 5 or num_clients > 5 * np.bincount(train_y, minlength=10).min():
        raise ValueError("Need at least five clients and one image per assigned class")
    if target is not None:
        pairs = sample_class_pairs(rng, num_clients, target)
        # Keep auxiliary sampling independent of class assignment retries.
        test_rng = np.random.default_rng([seed, 99173])
    else:
        # Each block of five clients covers all ten classes.
        blocks = [rng.permutation(10) for _ in range((num_clients + 4) // 5)]
        pairs = np.concatenate(blocks).reshape(-1, 2)[:num_clients]
        test_rng = rng
    clients = [[] for _ in range(num_clients)]
    public, evaluation = [], []
    for label in range(10):
        owners = np.flatnonzero((pairs == label).any(axis=1))
        rows = rng.permutation(np.flatnonzero(train_y == label))
        if len(rows) < len(owners):
            raise ValueError(f"Class {label} has fewer examples than assigned clients")
        for client, chunk in zip(owners, np.array_split(rows, len(owners))):
            clients[client].append(chunk)
        # The original test split supplies both pools, with no shared rows.
        rows = test_rng.permutation(np.flatnonzero(test_y == label))
        if len(rows) < 2:
            raise ValueError(f"Need disjoint auxiliary and evaluation examples for class {label}")
        cut = max(1, len(rows) // 5)
        public.append(rows[:cut])
        evaluation.append(rows[cut:])
    train = [rng.permutation(np.concatenate(chunks)) for chunks in clients]
    return train, test_rng.permutation(np.concatenate(public)), test_rng.permutation(np.concatenate(evaluation))


def evaluation_views(labels, classes, seed, client):
    """Index the shared pool by local classes, other classes and a balanced mix."""
    local = np.isin(labels, classes)
    inside, outside = np.flatnonzero(local), np.flatnonzero(~local)
    count = min(len(inside), len(outside))
    rng = np.random.default_rng([seed, client, 2])
    mixed = np.concatenate([rng.choice(rows, count, replace=False) for rows in (inside, outside)])
    rng.shuffle(mixed)
    return {"id": inside, "ood": outside, "mix": mixed}


def save_split(path, images, labels, indices):
    """Write normalized NCHW images without pickling Python objects."""
    x = images[indices]
    if x.ndim == 3:
        x = x[:, None, :, :]
    else:
        x = x.transpose(0, 3, 1, 2)
    x = np.ascontiguousarray(x, dtype=np.float32) / 127.5 - 1
    np.savez_compressed(path, x=x, y=labels[indices], source_indices=indices)


def parse_args(argv=None, *, dataset=None):
    """Preparation uses the selected script's constants independently of training YAML."""
    parser = argparse.ArgumentParser(
        description=f"Prepare one {dataset or 'FedPAIR'} split. Set SEED in the dataset script.")
    if dataset is None:
        parser.add_argument("--dataset", required=True, help="MNIST, CIFAR10, FashionMNIST or iWildCam")
    else:
        parser.set_defaults(dataset=dataset)
    parser.add_argument("--num_clients", type=int, help="Total partitions including new clients")
    parser.add_argument("--raw_dir", type=Path, default=ROOT / "raw", help="Local cache of raw images")
    parser.add_argument("--output_dir", type=Path, help="Output directory for this split")
    return parser.parse_args(argv)


def write_split(root, dataset, raw, num_clients, seed, target=None, add_metadata=None):
    (train_x, train_y), (test_x, test_y) = raw
    clients, public, evaluation = split_indices(train_y, test_y, num_clients, seed, target)
    classes = [np.unique(train_y[rows]).tolist() for rows in clients]
    if not all(len(pair) == 2 for pair in classes):
        raise ValueError("Every client must have samples from two classes")
    for parts, total in ((clients, len(train_y)), ([public, evaluation], len(test_y))):
        if not np.array_equal(np.sort(np.concatenate(parts)), np.arange(total)):
            raise ValueError("Each source row must occur exactly once in its partition")

    config = dict(schema="fedpair_image_v1", dataset_name=dataset, seed=seed,
                  num_clients=num_clients, num_classes=10, classes_per_client=2,
                  input_channels=1 if train_x.ndim == 3 else 3, image_size=train_x.shape[1],
                  client_train_classes=classes, train_samples=[len(rows) for rows in clients],
                  num_clusters=len(set(map(tuple, classes))), cluster_target=target,
                  raw_train_samples=len(train_y), raw_test_samples=len(test_y),
                  train_class_counts=np.bincount(train_y).tolist(),
                  test_class_counts=np.bincount(test_y).tolist(),
                  reserved_fext_samples=len(public), test_pool_samples=len(evaluation))
    if add_metadata is not None:
        add_metadata(config)

    root.mkdir(parents=True, exist_ok=False)
    for subdir in ("train", "reserved", "test"):
        (root / subdir).mkdir()
    if target:
        for view in ("id", "ood", "mix"):
            (root / "test" / view).mkdir()
    labels = test_y[evaluation]

    def write_client(i):
        save_split(root / "train" / f"{i}.npz", train_x, train_y, clients[i])
        if target:
            for name, indices in evaluation_views(labels, classes[i], seed, i).items():
                np.savez(root / "test" / name / f"{i}.npz", pool_indices=indices, y=labels[indices])

    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(write_client, range(num_clients)))
    save_split(root / "reserved/fext_train.npz", test_x, test_y, public)
    save_split(root / "test/pool.npz", test_x, test_y, evaluation)
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"{dataset} seed {seed}: {len(clients)} clients, {config['num_clusters']} clusters, "
          f"{len(public)} auxiliary and {len(evaluation)} evaluation images saved to {root}", flush=True)


def check_split(root, dataset, seed, num_clients, target):
    """Only reuse a complete split with the requested settings."""
    manifest = root / "config.json"
    saved = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    expected = dict(schema="fedpair_image_v1", dataset_name=dataset, seed=seed,
                    num_clients=num_clients)
    # Older manifests only need the actual cluster count and matching view files.
    if "cluster_target" in saved:
        expected["cluster_target"] = target
    if target is not None:
        expected["num_clusters"] = target
    if any(saved.get(name) != value for name, value in expected.items()):
        raise SystemExit(f"Conflicting split at {root}. Choose a new --output_dir.")
    folders = ["train"]
    if target is not None:
        folders.extend(["test/id", "test/ood", "test/mix"])
    files = ["reserved/fext_train.npz", "test/pool.npz"]
    files.extend(f"{folder}/{i}.npz" for folder in folders for i in range(num_clients))
    for filename in files:
        if not (root / filename).is_file():
            raise SystemExit(f"Incomplete split at {root}. Missing {filename}.")


def run_dataset(name, load_raw, cluster_targets, *, seed, num_clients, add_metadata=None, args=None):
    """Create or validate exactly one split using the dataset script's SEED."""
    if args is None:
        args = parse_args(dataset=name)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise SystemExit(f"Set SEED in prepare_{name.lower()}.py to an integer from 0 to 4294967295.")
    count = num_clients if args.num_clients is None else args.num_clients
    target = cluster_targets.get(seed) if count == 50 else None
    root = args.output_dir or ROOT / name / f"seed_{seed}"
    if root.exists():
        check_split(root, name, seed, count, target)
        print(f"Reusing {root}")
        return
    try:
        raw = load_raw(args.raw_dir)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    write_split(root, name, raw, count, seed, target, add_metadata)
