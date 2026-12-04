import os

import torch
import torch.nn.functional as F

from .measures import MSP
from .metrics import AURC

# Same default grids as pNormEstimators.optimize (pNormEstimators is not imported to
# avoid the metrics <-> pNormEstimators circular import).
P_RANGE = torch.arange(8)
T_RANGE = torch.arange(0.01, 2, 0.01)


class pNormCrossEntropyLoss(torch.nn.CrossEntropyLoss):
    '''Drop-in replacement for torch.nn.CrossEntropyLoss that applies the pNormSoftmax
    transform to the logits before the cross-entropy:

        z -> beta * (z - mean(z)) / ||z - mean(z)||_p  -> CrossEntropy

    Accepts every argument of torch.nn.CrossEntropyLoss (weight, ignore_index, reduction,
    label_smoothing, ...) and is called the same way: loss(input, target), with class-index
    or class-probability targets and inputs of shape (C,), (N, C) or (N, C, d1, ...).

    p: norm order. p = 0 or None disables the normalization (only centering and beta scaling).
    beta: scale. If None, uses the heuristic beta (mean p-norm of the batch, detached);
          if p is 0/None, beta = 1.
    logits_path, labels_path: if both are given, p and beta are tuned at initialization with
          self.tune(logits_path, labels_path, **tune_kwargs), overriding the p and beta passed.
          tune_kwargs may hold metric, p_range, T_range and map_location.
    center: if False, skips the mean-centering. center=False, p=2, beta=1/tau is exactly
          LogitNorm (Wei et al., 2022): CE(z / (tau * ||z||_2)).
    '''

    def __init__(self, p=2, beta=None, weight=None, size_average=None, ignore_index: int = -100,
                 reduce=None, reduction: str = 'mean', label_smoothing: float = 0.0,
                 eps: float = 1e-12, logits_path=None, labels_path=None, tune_kwargs=None,
                 center: bool = True):
        super().__init__(weight=weight, size_average=size_average, ignore_index=ignore_index,
                         reduce=reduce, reduction=reduction, label_smoothing=label_smoothing)
        self.p = p
        self.beta = beta
        self.center = center
        self.eps = eps
        if (logits_path is None) != (labels_path is None):
            raise ValueError('logits_path and labels_path must be given together.')
        if logits_path is not None:
            self.tune(logits_path, labels_path, **(dict(tune_kwargs) if tune_kwargs else {}))

    @staticmethod
    def _class_dim(input: torch.Tensor) -> int:
        # Same convention as F.cross_entropy: unbatched (C,) -> dim 0, otherwise dim 1.
        return 0 if input.dim() == 1 else 1

    def _centered_and_norm(self, input: torch.Tensor, p):
        dim = self._class_dim(input)
        if self.center:
            input = input - input.mean(dim, keepdim=True)
        if p is None or p == 0:
            return input, None
        norm = input.norm(p=p, dim=dim, keepdim=True).clamp_min(self.eps)
        return input, norm

    def normalize(self, input: torch.Tensor) -> torch.Tensor:
        '''Returns the centered, p-normalized and beta-scaled logits.'''
        input, norm = self._centered_and_norm(input, self.p)
        if norm is None:
            beta = 1.0 if self.beta is None else self.beta
            return input * beta
        beta = norm.detach().mean() if self.beta is None else self.beta
        return input.div(norm).mul(beta)

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(self.normalize(input), target, weight=self.weight,
                               ignore_index=self.ignore_index, reduction=self.reduction,
                               label_smoothing=self.label_smoothing)

    @staticmethod
    def _load(x, map_location):
        if isinstance(x, (str, os.PathLike)):
            return torch.load(x, map_location=map_location)
        return torch.as_tensor(x)

    @torch.no_grad()
    def tune(self, logits, labels, metric=AURC, p_range=P_RANGE, T_range=T_RANGE,
             map_location='cpu'):
        '''Grid-searches p and beta minimizing a selective-classification metric (AURC by
        default) of the pNormSoftmax MSP on (logits, labels), sets them on the object and
        returns (p, beta). Equivalent to pNormEstimators.optimize.p_and_beta.

        logits, labels: paths to tensors saved with torch.save (or the tensors themselves).
            logits must be (N, C); labels are class indices (N,) or class probabilities (N, C).
            Samples with label == ignore_index are dropped.
        metric: callable(risk, confidence) -> scalar to minimize, where risk is the 0/1 error
            of the argmax prediction and confidence is the MSP of the transformed logits.
        Beta is searched as beta_heuristic(p) / T for T in T_range (same parametrization as
        optimize.p_and_beta), so p = 0 reduces to plain temperature scaling.
        '''
        logits = self._load(logits, map_location).float()
        labels = self._load(labels, map_location).to(logits.device)
        if logits.dim() != 2:
            raise ValueError(f'tune expects (N, C) logits, got shape {tuple(logits.shape)}.')
        if labels.shape == logits.shape:  # class-probability targets
            labels = labels.argmax(-1)
        else:
            keep = labels != self.ignore_index
            logits, labels = logits[keep], labels[keep]
        # The transform preserves the argmax, so the risk is the same for every (p, beta).
        risk = (logits.argmax(-1) != labels).float()

        best_val, best_p, best_beta = float('inf'), None, None
        for p in p_range:
            p = p.item() if torch.is_tensor(p) else p
            z, norm = self._centered_and_norm(logits, p)
            if norm is None:
                beta_h = 1.0
            else:
                beta_h = norm.mean().item()
                z = z.div(norm)
            for T in T_range:
                beta = beta_h / (T.item() if torch.is_tensor(T) else T)
                val = float(metric(risk, MSP(z * beta)))
                if val < best_val:
                    best_val, best_p, best_beta = val, p, beta

        self.p, self.beta = best_p, best_beta
        return best_p, best_beta

    def extra_repr(self) -> str:
        return f'p={self.p}, beta={self.beta}, center={self.center}, reduction={self.reduction}, ' \
               f'label_smoothing={self.label_smoothing}'
