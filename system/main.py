"""FedPAIR training entry point, adapted from PFLlib for image experiments."""

import os

import numpy as np
import torch

from fedpair_config import parse_args
from fedpair.servers.serverfedpair import FedPAIR
from utils.fedpair_data import validate_prepared_split


def run(args):
    validate_prepared_split(args)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    for index in range(args.prev, args.times):
        seed = args.fedpair_seed + index
        torch.manual_seed(seed)
        np.random.seed(seed)
        FedPAIR(args, index).train()


if __name__ == "__main__":
    try:
        run(parse_args())
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"FedPAIR error: {error}") from error
