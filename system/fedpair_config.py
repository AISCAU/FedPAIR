"""Training settings for an existing FedPAIR dataset split."""

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset.prepare import DATASETS

DEFAULT_CONFIG = ROOT / "config.yaml"
OPTIONAL_SETTINGS = {"fedpair_data_dir", "fedpair_fext_checkpoint", "fedpair_join_round"}


def read_settings(path, parser, keys):
    """Resolve paths relative to the file that supplied them."""
    try:
        settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        parser.error(f"Cannot load {path}: {exc}")
    if not isinstance(settings, dict):
        parser.error(f"{path} must contain a mapping of option names to values")

    for name, value in settings.items():
        if name in ("seed", "fedpair_seed"):
            parser.error(f"{path}: remove {name} and set SEED in the dataset's prepare script")
        if name not in keys:
            parser.error(f"{path}: unknown setting {name!r}")
        if value is None and name in OPTIONAL_SETTINGS:
            continue
        if not isinstance(value, (str, int, float)):
            parser.error(f"{path}: expected a single value for {name}")
        if name in ("fedpair_data_dir", "fedpair_fext_checkpoint"):
            if not isinstance(value, str) or not value.strip():
                parser.error(f"{path}: set {name} to a path or null")
            settings[name] = (path.parent / Path(value).expanduser()).resolve()
    if "dataset" not in settings:
        parser.error(f"Set dataset in {path} to one of {', '.join(DATASETS)}")
    return settings


def parse_bool(value):
    if value.lower() in ("true", "1"):
        return True
    if value.lower() in ("false", "0"):
        return False
    raise argparse.ArgumentTypeError("Expected true or false")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train FedPAIR on a federated image split.",
                                     allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="Optional explicit overrides for the shared config.yaml")
    parser.add_argument("-algo", "--algorithm", choices=["FedPAIR"])
    parser.add_argument("-data", "--dataset", choices=DATASETS)
    parser.add_argument("-ncl", "--num_classes", type=int)
    parser.add_argument("-nc", "--num_clients", type=int)
    parser.add_argument("-m", "--model", choices=["VGG8", "CNN"])
    parser.add_argument("-dev", "--device", choices=["cpu", "cuda"])
    parser.add_argument("-did", "--device_id")
    parser.add_argument("-go", "--goal", help="Experiment name used in output files")
    parser.add_argument("-t", "--times", type=int, help="Number of runs")
    parser.add_argument("-pv", "--prev", type=int, help="First run index")
    parser.add_argument("-gr", "--global_rounds", type=int)
    parser.add_argument("-eg", "--eval_gap", type=int)
    parser.add_argument("-ls", "--local_epochs", type=int)
    parser.add_argument("-lbs", "--batch_size", type=int)
    parser.add_argument("-lr", "--local_learning_rate", type=float)
    flag = dict(nargs="?", const=True, type=parse_bool)
    parser.add_argument("-ld", "--learning_rate_decay", **flag)
    parser.add_argument("-ldg", "--learning_rate_decay_gamma", type=float)
    parser.add_argument("-fs", "--few_shot", type=int, help="Limit per class per client")
    parser.add_argument("-jr", "--join_ratio", type=float)
    parser.add_argument("-rjr", "--random_join_ratio", **flag)
    parser.add_argument("-nnc", "--num_new_clients", type=int)
    parser.add_argument("--fedpair_join_round", type=int, help="First round for new clients (1-based)")
    parser.add_argument("-ab", "--auto_break", **flag)
    parser.add_argument("-tc", "--top_cnt", type=int, help="Early stopping patience")
    parser.add_argument("--fedpair_data_dir", help="Directory containing the prepared split")
    parser.add_argument("--fedpair_fext_epochs", type=int)
    parser.add_argument("--fedpair_fext_lr", type=float)
    parser.add_argument("--fedpair_fext_weight_decay", type=float)
    parser.add_argument("--fedpair_fext_crop_padding", type=float)
    parser.add_argument("--fedpair_fext_flip_prob", type=float)
    parser.add_argument("--fedpair_fext_checkpoint", help="FExt state dict or FedPAIR checkpoint")
    parser.add_argument("--fedpair_tau", type=float, help="Client LAR threshold")
    parser.add_argument("--fedpair_gamma", type=float, help="BM aggregation threshold")
    parser.add_argument("--fedpair_lar_dropout", type=float)
    parser.add_argument("-sg", "--sigma", type=float, help="Prototype noise scale")
    parser.add_argument("--fedpair_server_epochs", type=int)
    parser.add_argument("--fedpair_server_lr", type=float)
    parser.add_argument("--fedpair_server_eps", type=float, help="Server Adam epsilon")

    argv = sys.argv[1:] if argv is None else argv
    cli = parser.parse_args(argv)
    keys = vars(cli).keys() - {"config"}
    settings = read_settings(DEFAULT_CONFIG, parser, keys)
    missing = keys - settings.keys() - OPTIONAL_SETTINGS
    if missing:
        parser.error(f"{DEFAULT_CONFIG}: missing settings {', '.join(sorted(missing))}")
    # Only explicit overrides can change the common training settings.
    if cli.config.resolve() != DEFAULT_CONFIG.resolve():
        settings.update(read_settings(cli.config, parser, keys))
    options = [f"--{name}={value}" for name, value in settings.items() if value is not None]
    args = parser.parse_args([*options, *argv])
    if not 0 <= args.prev < args.times:
        parser.error("Expected 0 <= prev < times")
    if args.num_new_clients < 0 or args.top_cnt < 1 or args.few_shot < 0:
        parser.error("Invalid new client count, patience or few-shot limit")
    if not 0 <= args.fedpair_lar_dropout < 1:
        parser.error("fedpair_lar_dropout must be in [0, 1)")
    if not args.fedpair_fext_lr > 0 or not args.fedpair_fext_weight_decay >= 0:
        parser.error("FExt requires a positive learning rate and nonnegative weight decay")
    if not 0 <= args.fedpair_fext_crop_padding < 1 or not 0 <= args.fedpair_fext_flip_prob <= 1:
        parser.error("FExt requires crop padding in [0, 1) and flip probability in [0, 1]")
    if not args.goal or args.goal in (".", "..") or any(char in args.goal for char in "/\\:"):
        parser.error("Use a simple name for goal")
    # The dataset script is the single source for the split and the initial training seed.
    args.fedpair_seed = DATASETS[args.dataset].SEED
    if type(args.fedpair_seed) is not int or not 0 <= args.fedpair_seed <= 2**32 - args.times:
        parser.error(f"Invalid SEED in dataset/prepare_{args.dataset.lower()}.py for {args.times} runs")
    args.goal = args.goal.replace("{split}", f"seed_{args.fedpair_seed}")
    args.goal = args.goal.replace("{seed}", str(args.fedpair_seed))
    return args
