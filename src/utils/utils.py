import torch
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from dataclasses import dataclass
from sklearn.metrics import r2_score
from typing import Optional, Dict, Union


def make_ss_mask(x: torch.Tensor, mask_ratio: float = 0.3, mode: str = "mixed",
                 block_len: int = 12, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """
    Self-supervised mask.
    x: [B,T,N,C]
    Returns M_ss ∈ {0,1}[B,T,N,C]
    """
    B, T, N = x.shape
    device = x.device
    M_ss = torch.zeros_like(x, dtype=torch.bool)

    if mode == 'obs':
        return M_ss

    if mode in ("random", "mixed"):
        p = torch.rand((B, T, N), generator=generator, device=device)
        M_rand = (p < mask_ratio).float()
        M_ss = torch.maximum(M_ss.float(), M_rand)

    if mode in ("block", "mixed"):
        num_blocks = max(1, int(mask_ratio * T / max(1, block_len)))
        for _ in range(num_blocks):
            starts = torch.randint(0, max(1, T - block_len + 1), (B, N), generator=generator, device=device)
            t_idx = torch.arange(T, device=device).view(1, T, 1)
            starts_exp = starts.view(B, 1, N)
            block = ((t_idx >= starts_exp) & (t_idx < starts_exp + block_len)).float()
            M_blk = block
            M_ss = torch.maximum(M_ss.float(), M_blk)

    return M_ss > 0


def masked_huber(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    diff = pred - target
    abs_diff = diff.abs()
    quad = torch.minimum(abs_diff, torch.tensor(delta, device=pred.device))
    lin = abs_diff - quad
    loss = 0.5 * quad**2 + delta * lin
    if mask is None:
        return torch.nanmean(loss)
    loss = loss * mask
    denom = mask.sum().clamp_min(1.0)
    return torch.nansum(loss) / denom


def masked_mae(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = mask.sum().clamp_min(1.0)
    return torch.nansum(mask * (pred - target).abs()) / denom


def masked_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, loss_type: str = "huber") -> torch.Tensor:
    if loss_type == "mse":
        denom = mask.sum().clamp_min(1.0)
        return torch.nansum(mask * (pred - target) ** 2) / denom
    return masked_huber(pred, target, mask, delta=1.0)


def state_norm(module: torch.nn.Module, norm_type: Union[float, int, str], group_separator: str = "/") -> Dict[str, float]:
    """Compute each state dict tensor's norm and their overall norm.

    The overall norm is computed over all tensor together, as if they
    were concatenated into a single vector.

    Args:
        module: :class:`torch.nn.Module` to inspect.
        norm_type: The type of the used p-norm, cast to float if necessary.
            Can be ``'inf'`` for infinity norm.
        group_separator: The separator string used by the logger to group
            the tensor norms in their own subfolder instead of the logs one.

    Return:
        norms: The dictionary of p-norms of each parameter's gradient and
            a special entry for the total p-norm of the tensor viewed
            as a single vector.
    """
    norm_type = float(norm_type)
    if norm_type <= 0:
        raise ValueError(f"`norm_type` must be a positive number or 'inf' (infinity norm). Got {norm_type}")

    norms = {
        f"state_{norm_type}_norm{group_separator}{name}": p.data.float().norm(norm_type)
        for name, p in module.state_dict().items()
        if not 'num_batches_tracked' in name
    }
    if norms:
        total_norm = torch.tensor(list(norms.values())).norm(norm_type)
        norms[f"state_{norm_type}_norm_total"] = total_norm
    return norms


@dataclass
class DataPoint:
    seq_ix: int
    step_in_seq: int
    need_prediction: bool
    #
    state: np.ndarray


class PredictionModel:
    def predict(self, data_point: DataPoint) -> np.ndarray:
        # return current state as dummy prediction
        return data_point.state


class ScorerStepByStep:
    def __init__(self, dataset_path: str):
        self.dataset = pd.read_parquet(dataset_path)

        # Calc feature dimension: first 3 columns are seq_ix, step_in_seq & need_prediction
        self.dim = self.dataset.shape[1] - 3
        self.features = self.dataset.columns[3:]

    def score(self, model: PredictionModel) -> dict:
        predictions = []
        targets = []

        next_prediction = None

        for row in tqdm(self.dataset.values):
            seq_ix = row[0]
            step_in_seq = row[1]
            need_prediction = row[2]
            new_state = row[3:]  # the rest is state vector
            #
            if next_prediction is not None:
                predictions.append(next_prediction)
                targets.append(new_state)
            #
            data_point = DataPoint(seq_ix, step_in_seq, need_prediction, new_state)
            next_prediction = model.predict(data_point)

            self.check_prediction(data_point, next_prediction)

        # report metrics
        return self.calc_metrics(np.array(predictions), np.array(targets))

    def check_prediction(self, data_point: DataPoint, prediction: np.ndarray):
        if not data_point.need_prediction:
            if prediction is not None:
                raise ValueError(f"Prediction is not needed for {data_point}")
            return

        if prediction is None:
            raise ValueError(f"Prediction is required for {data_point}")

        if prediction.shape[0] != self.dim:
            raise ValueError(
                f"Prediction has wrong shape: {prediction.shape[0]} != {self.dim}"
            )

    def calc_metrics(self, predictions: np.ndarray, targets: np.ndarray) -> dict:
        scores = {}
        for ix_feature, feature in enumerate(self.features):
            scores[feature] = r2_score(
                targets[:, ix_feature], predictions[:, ix_feature]
            )
        scores["mean_r2"] = np.mean(list(scores.values()))
        return scores
