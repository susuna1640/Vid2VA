import torch
import torch.nn as nn
import torch.nn.functional as F


def concordance_cc(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Concordance Correlation Coefficient (CCC) over a 1D batch tensor."""
    pred = pred.float()
    target = target.float()
    pred_mean = pred.mean()
    target_mean = target.mean()
    pred_diff = pred - pred_mean
    target_diff = target - target_mean
    cov = (pred_diff * target_diff).mean()
    pred_var = (pred_diff * pred_diff).mean()
    target_var = (target_diff * target_diff).mean()
    denom = pred_var + target_var + (pred_mean - target_mean) ** 2 + eps
    return (2.0 * cov) / denom


class VALoss(nn.Module):
    """L_VA = MSE(v) + MSE(a) + lambda_ccc * ((1 - CCC(v)) + (1 - CCC(a)))."""

    def __init__(self, mse_weight: float = 1.0, ccc_weight: float = 1.0):
        super().__init__()
        self.mse_weight = mse_weight
        self.ccc_weight = ccc_weight

    def forward(
        self,
        v_pred: torch.Tensor,
        a_pred: torch.Tensor,
        v_true: torch.Tensor,
        a_true: torch.Tensor,
    ):
        mse_v = F.mse_loss(v_pred, v_true)
        mse_a = F.mse_loss(a_pred, a_true)
        ccc_v = concordance_cc(v_pred, v_true)
        ccc_a = concordance_cc(a_pred, a_true)
        loss = self.mse_weight * (mse_v + mse_a) + self.ccc_weight * ((1.0 - ccc_v) + (1.0 - ccc_a))
        return loss, {
            'loss': loss.item(),
            'mse_v': mse_v.item(),
            'mse_a': mse_a.item(),
            'ccc_v': ccc_v.item(),
            'ccc_a': ccc_a.item(),
        }
