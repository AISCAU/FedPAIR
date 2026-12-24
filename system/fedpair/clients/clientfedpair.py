import copy

import torch
from torch.nn import functional as F


@torch.no_grad()
def batched_logits(model, images, batch_size, device):
    model.eval()
    return torch.cat([model(x.to(device)) for x in images.split(batch_size)])


class FedPAIRClient:
    def __init__(self, args, client_id, train, model, fext, pair):
        x, y = train
        self.id = client_id
        self.train_samples = len(y)
        self.batch_size = args.batch_size
        self.local_epochs = args.local_epochs
        self.device = args.device
        self.learning_rate = args.local_learning_rate
        self.learning_rate_decay = args.learning_rate_decay
        self.model = copy.deepcopy(model)
        self.loss = torch.nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.learning_rate)
        self.learning_rate_scheduler = torch.optim.lr_scheduler.ExponentialLR(
            self.optimizer, gamma=args.learning_rate_decay_gamma)
        self.x = x
        self.y = y.to(self.device)
        self.fext = fext
        self.pair = copy.deepcopy(pair)
        self.received_pair = False
        self.tau = args.fedpair_tau
        self.pair_optimizer = torch.optim.SGD(self.pair.parameters(), lr=self.learning_rate)
        self.pair_scheduler = torch.optim.lr_scheduler.ExponentialLR(
            self.pair_optimizer, gamma=args.learning_rate_decay_gamma)

        # FExt and the local dataset are fixed throughout federated training.
        self.features = batched_logits(fext, x, self.batch_size, self.device)
        self.classes = tuple(sorted(y.unique().tolist()))
        self.prototypes = {}
        for label in self.classes:
            h = self.features[self.y == label]
            self.prototypes[label] = (len(h), h.mean(0))
        self.reference_loss = self._current_bm_loss()

    def _current_bm_loss(self):
        logits = batched_logits(self.model, self.x, self.batch_size, self.device)
        return self.loss(logits, self.y).item()

    def _batches(self):
        for _ in range(self.local_epochs):
            yield from torch.randperm(self.train_samples, device=self.device).split(self.batch_size)

    def train(self):
        x = self.x.to(self.device)
        self.model.train()
        total = torch.zeros((), device=self.device)
        for idx in self._batches():
            loss = self.loss(self.model(x[idx]), self.y[idx])
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            total += loss.detach() * len(idx)
        self.train_loss = total.item() / (self.train_samples * self.local_epochs)
        self.optimizer.zero_grad(set_to_none=True)

        # Cache the updated base logits with batch normalization in eval mode.
        base = batched_logits(self.model, x, self.batch_size, self.device)
        self.bm_loss = self.loss(base, self.y).item()
        self.pair.train()
        for idx in self._batches():
            h = self.features[idx]
            pm_loss = self.loss(base[idx] + self.pair.pm(h), self.y[idx])
            logits = self.pair.lar(h)
            lar_loss = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
            # PM and LAR have disjoint parameters and share only frozen inputs.
            self.pair_optimizer.zero_grad(set_to_none=True)
            (pm_loss + lar_loss).backward()
            self.pair_optimizer.step()
        if self.learning_rate_decay:
            self.learning_rate_scheduler.step()
            self.pair_scheduler.step()

    def progress(self):
        return max(0.0, (self.reference_loss - self.bm_loss) / (self.reference_loss + 1e-8))

    def sync_bm(self, global_model):
        self.model.load_state_dict(global_model.state_dict())
        self.reference_loss = self._current_bm_loss()

    @torch.no_grad()
    def predict(self, x, server_correct, *, features=None, base=None):
        """Return fused logits and local decisions. Only rejected features leave the client."""
        self.pair.eval()
        if features is None:
            features = batched_logits(self.fext, x, self.batch_size, self.device)
        if base is None:
            base = batched_logits(self.model, x, self.batch_size, self.device)
        local = self.pair.score(features) > self.tau
        fused = base.clone()
        if local.any():
            fused[local] += self.pair.pm(features[local])
        if (~local).any():
            fused[~local] += server_correct(features[~local])
        return fused, local
