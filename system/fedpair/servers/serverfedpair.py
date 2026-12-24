import copy
import time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from fedpair.clients.clientfedpair import FedPAIRClient, batched_logits
from fedpair.trainmodel.fedpair import FeatureExtractor, ModulePair, SmallCNN, VGG8, pretrain_fext
from utils.fedpair_data import load_fedpair_data

ROOT = Path(__file__).resolve().parents[3]


def state_bytes(module):
    return sum(t.numel() * t.element_size() for t in module.state_dict().values())


@torch.no_grad()
def weighted_average(target, modules, counts):
    """Sample-weighted full states including running statistics, preserving integer counters."""
    states = [module.state_dict() for module in modules]
    total = sum(counts)
    for key, dest in target.state_dict().items():
        if dest.is_floating_point():
            dest.zero_()
            for state, count in zip(states, counts):
                dest.add_(state[key], alpha=count / total)
        else:
            dest.copy_(torch.stack([s[key] for s in states]).amax(dim=0))


def global_prototypes(clients):
    sums, counts = {}, defaultdict(int)
    for client in clients:
        for label, (count, prototype) in client.prototypes.items():
            sums[label] = sums.get(label, 0) + prototype * count
            counts[label] += count
    return {c: sums[c] / counts[c] for c in sums}


def ood_examples(prototypes, classes, size, sigma):
    others = [p for c, p in prototypes.items() if c not in classes]
    if not others:
        return None
    means = torch.stack(others)
    # Sample without replacement before adding noise to avoid unused features.
    slots = torch.randperm(size * len(others), device=means.device)[:size]
    h = means[slots // size]
    return h + sigma * torch.randn_like(h)


class FedPAIR:
    def __init__(self, args, times):
        self.args = args
        self.device = args.device
        self.num_classes = args.num_classes
        self.num_clients = args.num_clients
        self.global_rounds = args.global_rounds
        self.batch_size = args.batch_size
        self.eval_gap = args.eval_gap
        self.times = times
        self.clients = []
        self.rs_test_acc = []
        self.rs_train_loss = []
        if not 0 <= args.fedpair_gamma < 1 or not 0 < args.fedpair_tau < 1 or args.sigma < 0:
            raise ValueError("FedPAIR requires 0 <= gamma < 1, 0 < tau < 1 and sigma >= 0")
        if not 0 < args.join_ratio <= 1 or self.num_clients < 1:
            raise ValueError("FedPAIR requires clients and 0 < join_ratio <= 1")
        if min(self.batch_size, args.local_epochs, self.global_rounds, self.eval_gap,
               args.fedpair_server_epochs) < 1 or args.fedpair_fext_epochs < 0:
            raise ValueError("Invalid FedPAIR batch size, epochs, rounds or evaluation gap")
        if args.fedpair_server_eps <= 0 or args.fedpair_server_lr <= 0:
            raise ValueError("FedPAIR server learning rate and Adam epsilon must be positive")
        if args.num_new_clients and (args.fedpair_join_round is None or
                                     not 1 <= args.fedpair_join_round <= self.global_rounds):
            raise ValueError("Set --fedpair_join_round within the training rounds for new clients")

        self.seed = args.fedpair_seed + times
        trains, auxiliary, self.pool, self.test_views = load_fedpair_data(args, self.seed)
        channels = auxiliary.size(1)
        if args.model == "CNN":
            self.global_model = SmallCNN(channels, self.num_classes, auxiliary.size(-1))
        else:
            self.global_model = VGG8(channels, self.num_classes)
        print(self.global_model, flush=True)
        self.global_model.to(self.device)
        self.fext = FeatureExtractor(channels).to(self.device)
        if args.fedpair_fext_checkpoint:
            state = torch.load(args.fedpair_fext_checkpoint, map_location="cpu",
                               weights_only=True)
            self.fext.load_state_dict(state.get("fext", state))
            self.fext.eval().requires_grad_(False)
        else:
            if args.fedpair_fext_epochs > 0:
                print("Feature extractor pretraining start...", flush=True)
            pretrain_fext(
                self.fext, auxiliary, args.fedpair_fext_epochs, self.batch_size,
                lr=args.fedpair_fext_lr, weight_decay=args.fedpair_fext_weight_decay,
                crop_padding=args.fedpair_fext_crop_padding, flip_prob=args.fedpair_fext_flip_prob,
            )
            if args.fedpair_fext_epochs > 0:
                print("Feature extractor pretraining finish...", flush=True)
        self.test_features = batched_logits(self.fext, self.pool[0], self.batch_size, self.device)
        self.clusters = defaultdict(list)
        self.pairs = {}
        self.history = defaultdict(list)
        self.initial_bytes = 0
        self.bm_bytes = state_bytes(self.global_model)
        initial_pair = self._new_pair()
        self.pair_bytes = state_bytes(initial_pair)
        self.pending = trains[self.num_clients:]
        self._join(trains[:self.num_clients], initial_pair)

    def _new_pair(self):
        return ModulePair(self.num_classes, dropout=self.args.fedpair_lar_dropout).to(self.device)

    def _join(self, trains, initial_pair=None):
        for train in trains:
            pair = initial_pair if initial_pair is not None else self._new_pair()
            client = FedPAIRClient(self.args, len(self.clients), train, self.global_model, self.fext, pair)
            self.clients.append(client)
            self.clusters[client.classes].append(client)
            # Initial distribution and one int64 class index per ID class.
            self.initial_bytes += self.bm_bytes + self.pair_bytes + state_bytes(self.fext) + 8 * len(client.classes)
        self.num_clients = len(self.clients)

    def select_clients(self):
        count = max(1, int(self.num_clients * self.args.join_ratio))
        if self.args.random_join_ratio:
            count = np.random.randint(count, self.num_clients + 1)
        return list(np.random.choice(self.clients, count, replace=False))

    def _train_server_lar(self, lar, negatives):
        lar.train()
        # Bound the Adam gain so the negative-only update does not overwhelm
        # the preceding positive-only SGD steps at the same learning rate.
        optimizer = torch.optim.Adam(lar.parameters(), lr=self.args.fedpair_server_lr,
                                     eps=self.args.fedpair_server_eps)
        for _ in range(self.args.fedpair_server_epochs):
            for idx in torch.randperm(len(negatives), device=self.device).split(self.batch_size):
                logits = lar(negatives[idx])
                loss = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

    def update_pairs(self, clients):
        prototypes = global_prototypes(clients)
        active = defaultdict(list)
        for client in clients:
            active[client.classes].append(client)
        for classes, group in active.items():
            if classes not in self.pairs:
                self.pairs[classes] = copy.deepcopy(group[0].pair)
            pair = self.pairs[classes]
            weighted_average(pair, [c.pair for c in group], [c.train_samples for c in group])
            members = self.clusters[classes]
            size = int(sum(c.train_samples for c in members) / len(members) + 0.5)
            negatives = ood_examples(prototypes, classes, size, self.args.sigma)
            if negatives is not None:
                self._train_server_lar(pair.lar, negatives)
            pair.eval()
            for client in members:
                client.pair.load_state_dict(pair.state_dict())
                client.received_pair = True
        return sum(len(self.clusters[key]) for key in active)

    def update_bm(self, clients):
        counts = [c.train_samples for c in clients]
        progress = np.average([c.progress() for c in clients], weights=counts)
        sync = progress > self.args.fedpair_gamma
        if sync:
            weighted_average(self.global_model, [c.model for c in clients], counts)
            for client in self.clients:
                client.sync_bm(self.global_model)
        return progress, sync

    @torch.no_grad()
    def correct(self, h):
        """Use the PM with the highest LAR score for each query."""
        pairs = list(self.pairs.values())
        scores = torch.stack([pair.score(h) for pair in pairs])
        best = scores.argmax(dim=0)
        correction = h.new_empty(len(h), self.num_classes)
        for i, pair in enumerate(pairs):
            mask = best == i
            correction[mask] = pair.pm(h[mask])
        return correction

    def evaluate(self, round_no, sync):
        x, labels = self.pool
        base = batched_logits(self.global_model, x, self.batch_size, self.device) if sync else None
        correct = samples = 0
        for c in self.clients:
            view = self.test_views[c.id]
            y = labels[view]
            if not len(y):
                continue
            fused, _ = c.predict(x[view], self.correct, features=self.test_features[view],
                                 base=base[view] if sync else None)
            correct += (fused.argmax(1).cpu() == y).sum().item()
            samples += len(y)
        if not samples:
            raise ValueError("No test examples for the clients currently in the federation")
        # Weight clients by the number of evaluated examples.
        accuracy = correct / samples
        self.history["eval_round"].append(round_no)
        self.history["test_correct"].append(correct)
        self.history["test_samples"].append(samples)
        self.rs_test_acc.append(accuracy)
        self.rs_train_loss.append(self.history["bm_loss"][-1])

    def train(self):
        for round_no in range(1, self.global_rounds + 1):
            start = time.perf_counter()
            if self.pending and round_no == self.args.fedpair_join_round:
                self._join(self.pending)
                self.pending = []
            clients = self.select_clients()
            for client in clients:
                client.train()
            recipients = self.update_pairs(clients)
            progress, sync = self.update_bm(clients)
            loss = np.average([c.train_loss for c in clients], weights=[c.train_samples for c in clients])
            # Per upload: pair, FP32 progress, class prototypes and int64 class counts.
            upload = sum(self.pair_bytes + 4 + sum(p.numel() * p.element_size() + 8
                         for _, p in c.prototypes.values()) for c in clients)
            download = self.pair_bytes * recipients
            if sync:
                upload += self.bm_bytes * len(clients)
                download += self.bm_bytes * len(self.clients)
            self.history["upload_bytes"].append(upload)
            self.history["download_bytes"].append(download)
            self.history["bm_loss"].append(loss)
            self.history["bm_progress"].append(progress)
            evaluate_now = round_no % self.eval_gap == 0 or round_no == self.global_rounds
            if evaluate_now:
                self.evaluate(round_no, sync)
            elapsed = time.perf_counter() - start
            print(f"Round {round_no}/{self.global_rounds} | time cost: {elapsed:.2f}s", flush=True)
            if evaluate_now and self.args.auto_break:
                best_index = np.argmax(self.rs_test_acc)
                if len(self.rs_test_acc) - 1 - best_index >= self.args.top_cnt:
                    break

        self.save_results()
        self.save_global_model(sync)
        print(f"Final Test Accuracy: {self.rs_test_acc[-1]:.2%}", flush=True)

    def save_results(self):
        folder = ROOT / "results"
        folder.mkdir(exist_ok=True)
        path = folder / f"{self.args.dataset}_FedPAIR_{self.args.goal}_{self.times}.h5"
        with h5py.File(path, "w") as hf:
            hf.create_dataset("rs_test_acc", data=self.rs_test_acc)
            hf.create_dataset("rs_train_loss", data=self.rs_train_loss)
            hf.attrs["initial_bytes"] = self.initial_bytes
            hf.attrs["seed"] = self.seed
            hf.attrs["accuracy_metric"] = "total_correct_over_total_samples"
            for key, values in self.history.items():
                hf.create_dataset(key, data=values)

    def save_global_model(self, sync):
        # A global BM alone cannot reproduce personalized inference after a skipped sync.
        folder = ROOT / "system" / "models" / self.args.dataset
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"FedPAIR_{self.args.goal}_{self.times}.pt"
        torch.save({
            "fext": self.fext.state_dict(),
            "global_bm": self.global_model.state_dict(),
            "client_bms": [] if sync else [c.model.state_dict() for c in self.clients],
            "unassigned_pairs": {c.id: c.pair.state_dict() for c in self.clients if not c.received_pair},
            "classes": [c.classes for c in self.clients],
            "pairs": {key: pair.state_dict() for key, pair in self.pairs.items()},
            "tau": self.args.fedpair_tau,
        }, path)
