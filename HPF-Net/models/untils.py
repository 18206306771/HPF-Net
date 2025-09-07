# untils.py #


from typing import List, Tuple, Any, Optional
import pandas as pd
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor, as_completed

from torchcross.cd.metrics import get_accuracy_func, get_auroc_func
from torchcross.cd.losses import get_loss_func
from torchcross.cd.activations import get_prob_func
import torch
from torch import Tensor
from torchmetrics import CalibrationError
from torchcross.data.task import TaskTarget


def find_top_performing_layers(
    backbone: nn.Module,
    task: Any,
    feature_dim: int,
    learning_rate: float = 1e-3,
    epochs: int = 100,
    top_k: int = 3,
    num_workers: Optional[int] = None,
) -> Tuple[List[int], pd.DataFrame]:
    """
    Probe each layer of a frozen backbone by training simple linear probes.
    Returns the top_k layer indices (best by AUROC) and a DataFrame of all layer results.

    Args:
        backbone: A model that returns an object with attribute `hidden_states` when called.
        task: Task object with `support` and `query`, and `description` containing classes and task_target.
        feature_dim: Dimensionality of single-layer feature vectors (unused inside probe but kept for compatibility).
        learning_rate: Base learning rate used to scale probe optimizer (per original heuristics).
        epochs: Number of training epochs for each probe.
        top_k: Number of best layers to return.
        num_workers: Number of threads for parallel probing (defaults to number of layers).

    Returns:
        (top_layers, results_df)
    """
    device = next(backbone.parameters()).device
    backbone.eval()

    support_set = task.support
    query_set = task.query
    num_classes = len(task.description.classes)

    acc_func = get_accuracy_func(task.description.task_target, task.description.classes, device)
    auroc_func = get_auroc_func(task.description.task_target, task.description.classes, device)
    loss_func = get_loss_func(task.description.task_target, task.description.classes, device)
    pred_func = get_prob_func(task.description.task_target)

    x_s, y_s = support_set[0].to(device), support_set[1].to(device)
    x_q, y_q = query_set[0].to(device), query_set[1].to(device)

    with torch.no_grad():
        support_outputs = backbone(x_s)
        query_outputs = backbone(x_q)

    hidden_s = support_outputs.hidden_states
    hidden_q = query_outputs.hidden_states
    num_layers = len(hidden_s) - 1
    num_workers = num_workers or num_layers

    def train_and_eval(layer_idx: int) -> dict:
        probe = nn.Linear(feature_dim, num_classes).to(device)

        head_lr = learning_rate * (num_classes ** 3) * 0.001
        optimizer = optim.AdamW(probe.parameters(), lr=head_lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=head_lr * 0.01)

        support_feat = hidden_s[layer_idx][:, 0]
        query_feat = hidden_q[layer_idx][:, 0]

        support_feat = F.normalize(support_feat, p=2, dim=1, eps=1e-6)
        query_feat = F.normalize(query_feat, p=2, dim=1, eps=1e-6)

        probe.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            logits = probe(support_feat)
            loss = loss_func(logits, y_s)
            loss.backward()
            optimizer.step()
            scheduler.step()

        probe.eval()
        with torch.no_grad():
            logits_q = probe(query_feat)
            probs = pred_func(logits_q)
            acc = acc_func(probs, y_q).item()
            auroc = auroc_func(probs, y_q).item()

        return {'layer': layer_idx - 1, 'accuracy': acc, 'auroc': auroc}

    layer_performance = []
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(train_and_eval, i + 1): i for i in range(num_layers)}
        for future in as_completed(futures):
            try:
                res = future.result()
                layer_performance.append(res)
            except Exception as exc:
                # Keep probing even if some probes fail
                print(f"Probe error: {exc}")

    if not layer_performance:
        return [], pd.DataFrame()

    results_df = pd.DataFrame(layer_performance)
    sorted_df = results_df.sort_values(by='auroc', ascending=False)
    top_layers = sorted_df.head(top_k)['layer'].tolist()

    return top_layers, results_df


def load_best_hyperparams(results_file: str, dataset: str, n_shot: int) -> Tuple[float, int]:
    """
    Load best hyperparameters from a CSV produced by hyperparameter search.
    Returns (learning_rate, steps). Defaults are returned on error.
    """
    try:
        results_df = pd.read_csv(results_file)
        filtered_df = results_df[(results_df['dataset'] == dataset) & (results_df['n_shot'] == n_shot)]
        if len(filtered_df) > 0:
            best_row = filtered_df.iloc[0]
            learning_rate = float(best_row['best_backbone_learning_rate'])
            steps = int(best_row['best_finetuning_steps'])
            return learning_rate, steps
        else:
            print(f"No hyperparams found for dataset {dataset}, {n_shot}-shot; using defaults")
            return 0.005, 100
    except Exception as exc:
        print(f"Error loading hyperparams: {exc}; using defaults")
        return 0.005, 100


def brier_score_loss(probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Compute the Brier score loss given predicted probabilities and integer targets.
    """
    one_hot = F.one_hot(targets, num_classes=probs.shape[1]).float()
    return torch.mean(torch.sum((probs - one_hot) ** 2, dim=1))


class ContrastAwareLoss(nn.Module):
    """
    Contrast-aware wrapper that augments a base loss with a feature-contrast term.
    """

    def __init__(self, base_loss_fn, contrast_weight: float = 0.2):
        super().__init__()
        self.base_loss = base_loss_fn
        self.contrast_weight = contrast_weight

    def forward(self, outputs: torch.Tensor, targets: torch.Tensor, features: torch.Tensor = None) -> torch.Tensor:
        base_loss = self.base_loss(outputs, targets)
        if features is not None:
            feature_contrast = features.std(dim=1).mean()
            contrast_loss = -self.contrast_weight * feature_contrast
            return base_loss + contrast_loss
        return base_loss


class BrierLoss(nn.Module):
    """Brier score loss as a nn.Module wrapper."""

    def __init__(self):
        super().__init__()

    def forward(self, probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        one_hot = F.one_hot(targets, num_classes=probs.shape[1]).float()
        return torch.mean(torch.sum((probs - one_hot) ** 2, dim=1))

class ECEMetric:
    """
    Compute Expected Calibration Error (ECE) for binary, multiclass, or multilabel tasks.

    Parameters
    ----------
    task: optional
        Task-like object that exposes `description.task_target` and `description.classes`.
        If provided, `task_target` and `num_classes` will be inferred from it.
    task_target: Optional[TaskTarget]
        Explicit task target enum (used if `task` is not provided).
    num_classes: Optional[int]
        Required for multiclass/ multilabel when `task` is not provided.
    n_bins: int
        Number of bins to partition [0, 1] for calibration calculation (default: 15).
    """

    def __init__(
        self,
        task: Optional[object] = None,
        task_target: Optional[TaskTarget] = None,
        num_classes: Optional[int] = None,
        n_bins: int = 15,
    ):
        if task is not None:
            self.task_target = task.description.task_target
            inferred_num_classes = len(task.description.classes)
            self.num_classes = inferred_num_classes
        else:
            if task_target is None:
                raise ValueError("Either `task` or `task_target` must be provided.")
            self.task_target = task_target
            self.num_classes = num_classes

        self.n_bins = n_bins

        # For multiclass/ordinal and binary we can use torchmetrics.CalibrationError directly.
        if self.task_target in (
            TaskTarget.MULTICLASS_CLASSIFICATION,
            TaskTarget.ORDINAL_REGRESSION,
        ):
            if self.num_classes is None:
                raise ValueError("`num_classes` must be provided for multiclass tasks.")
            self._ce = CalibrationError(n_bins=self.n_bins, task="multiclass", num_classes=self.num_classes)
            self._mode = "multiclass"
        elif self.task_target == TaskTarget.BINARY_CLASSIFICATION:
            self._ce = CalibrationError(n_bins=self.n_bins, task="binary")
            self._mode = "binary"
        elif self.task_target == TaskTarget.MULTILABEL_CLASSIFICATION:
            # For multilabel, accumulate per-batch preds/targets and compute per-class ECE later.
            self._ce = None
            self._mode = "multilabel"
            self._preds: List[Tensor] = []
            self._targets: List[Tensor] = []
        else:
            raise ValueError(f"Unsupported TaskTarget: {self.task_target}")

    def update(self, preds: Tensor, targets: Tensor) -> None:
        """
        Update metric state with a batch of predictions and targets.

        Parameters
        ----------
        preds : Tensor
            Predicted probabilities or scores. For multiclass: shape (N, C).
            For binary: shape (N,) or (N,1). For multilabel: shape (N, C).
        targets : Tensor
            Ground-truth targets. For multiclass: integer labels (N,).
            For binary: binary labels (N,) or (N,1). For multilabel: binary matrix (N, C).
        """
        if self._mode in ("multiclass", "binary"):
            # CalibrationError expects (preds, targets) shapes matching its task type.
            self._ce.update(preds, targets)
        else:  # multilabel
            # Store tensors for later computation; detach to avoid holding graph.
            self._preds.append(preds.detach().cpu())
            self._targets.append(targets.detach().cpu())

    def compute(self) -> Tensor:
        """
        Compute the ECE value from accumulated state.

        Returns
        -------
        Tensor
            Scalar tensor containing the ECE (averaged for multilabel).
        """
        if self._mode in ("multiclass", "binary"):
            return self._ce.compute()
        else:
            # Multilabel: compute binary ECE per class and return the mean across classes.
            if not self._preds:
                return torch.tensor(0.0)
            preds_all = torch.cat(self._preds, dim=0)
            targets_all = torch.cat(self._targets, dim=0)
            num_classes = preds_all.shape[1]

            total_ece = 0.0
            for i in range(num_classes):
                ce = CalibrationError(n_bins=self.n_bins, task="binary")
                ce.update(preds_all[:, i], targets_all[:, i])
                total_ece += ce.compute().item()
            avg_ece = total_ece / float(num_classes)
            return torch.tensor(avg_ece)

    def reset(self) -> None:
        """Reset internal buffers / state."""
        if self._mode in ("multiclass", "binary"):
            self._ce.reset()
        else:
            self._preds = []
            self._targets = []
