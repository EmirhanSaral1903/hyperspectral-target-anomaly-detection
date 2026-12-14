"""Detection & Unmixing Evaluation Metrics (ROC, AUC, P_D @ fixed P_FA, Abundance RMSE)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

# np.trapz is deprecated in NumPy 2.x (removed later); np.trapezoid is unavailable in NumPy < 2.0.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


@dataclass
class ROCResult:
    fpr: np.ndarray
    tpr: np.ndarray
    thresholds: np.ndarray
    auc: float
    pd_at_pfa: Dict[float, float]


def compute_roc(
    scores: np.ndarray,
    ground_truth_mask: np.ndarray,
    pfa_targets: List[float] | None = None,
) -> ROCResult:
    if pfa_targets is None:
        pfa_targets = [0.05, 0.01, 0.005]
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(ground_truth_mask, dtype=bool).ravel()

    n_pos, n_neg = int(np.sum(y)), int(np.sum(~y))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Ground truth mask must contain both positive and negative pixels.")

    order = np.argsort(s)[::-1]
    s_sorted, y_sorted = s[order], y[order]
    tps = np.cumsum(y_sorted, dtype=np.float64)
    fps = np.cumsum(~y_sorted, dtype=np.float64)

    distinct = np.where(np.diff(s_sorted) != 0)[0]
    idx = np.r_[distinct, y_sorted.size - 1]
    tpr = np.r_[0.0, tps[idx] / n_pos]
    fpr = np.r_[0.0, fps[idx] / n_neg]
    thresholds = np.r_[np.inf, s_sorted[idx]]
    auc = float(_trapezoid(tpr, fpr))
    return ROCResult(fpr=fpr, tpr=tpr, thresholds=thresholds, auc=auc, pd_at_pfa={p: pd_at_pfa(fpr, tpr, p) for p in pfa_targets})


def pd_at_pfa(fpr: np.ndarray, tpr: np.ndarray, target_pfa: float) -> float:
    """Highest achievable P_D whose operating point satisfies P_FA <= target_pfa.

    ROC curves contain vertical segments (repeated FPR values), on which
    ``np.interp`` is ill-defined; the max over admissible thresholds is the
    standard Neyman-Pearson operating point.
    """
    admissible = np.asarray(fpr) <= target_pfa
    return float(np.max(np.asarray(tpr)[admissible])) if np.any(admissible) else 0.0


def abundance_rmse(estimated: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(np.mean((estimated - true) ** 2)))


def match_abundance_maps(estimated_abundances: np.ndarray, true_abundances: np.ndarray) -> Tuple[np.ndarray, float]:
    """Optimally pair estimated and true abundance channels (Hungarian) and return RMSE.

    The channel counts may differ: with more estimated than true channels the
    surplus ones (e.g. an endmember capturing an outlier) are left unpaired;
    with fewer, only the paired true channels are scored. Returns
    ``(col_ind, rmse)`` where true channel ``row_ind[k]`` is paired with
    estimated channel ``col_ind[k]``.
    """
    p_true, p_est = true_abundances.shape[-1], estimated_abundances.shape[-1]
    est_flat = estimated_abundances.reshape(-1, p_est)
    true_flat = true_abundances.reshape(-1, p_true)
    cost = np.sqrt(np.mean((true_flat[:, :, None] - est_flat[:, None, :]) ** 2, axis=0))
    row_ind, col_ind = linear_sum_assignment(cost)
    return col_ind, abundance_rmse(est_flat[:, col_ind], true_flat[:, row_ind])
