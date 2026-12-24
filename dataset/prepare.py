"""Launch one dataset's preparation script with its own SEED."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset import prepare_cifar10, prepare_fashionmnist, prepare_iwildcam, prepare_mnist
from dataset.prepare_common import parse_args, run_dataset


DATASETS = {module.NAME: module for module in (
    prepare_mnist, prepare_cifar10, prepare_fashionmnist, prepare_iwildcam
)}


def main(argv=None):
    args = parse_args(argv)
    if args.dataset not in DATASETS:
        raise SystemExit(f"Unsupported dataset {args.dataset}. Choose from {', '.join(DATASETS)}.")
    module = DATASETS[args.dataset]
    run_dataset(module.NAME, module.load_raw, module.CLUSTER_TARGETS,
                seed=module.SEED, num_clients=module.NUM_CLIENTS,
                add_metadata=getattr(module, "add_metadata", None), args=args)


if __name__ == "__main__":
    main()
