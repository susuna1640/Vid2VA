import numpy as np


def _pearson_r(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    yt = y_true - y_true.mean()
    yp = y_pred - y_pred.mean()
    denom = np.sqrt((yt ** 2).mean() * (yp ** 2).mean()) + eps
    return float((yt * yp).mean() / denom)


def _ccc(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    mean_t, mean_p = y_true.mean(), y_pred.mean()
    var_t = ((y_true - mean_t) ** 2).mean()
    var_p = ((y_pred - mean_p) ** 2).mean()
    cov = ((y_true - mean_t) * (y_pred - mean_p)).mean()
    return float((2.0 * cov) / (var_t + var_p + (mean_t - mean_p) ** 2 + eps))


def va_to_quadrant(v: np.ndarray, a: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    """Map (v, a) in [-1, 1]^2 to Russell 4 quadrants (0..3):
    0 (Q1): v >= 0, a >= 0 (Happy / Energetic)
    1 (Q2): v <  0, a >= 0 (Tense / Angry)
    2 (Q3): v <  0, a <  0 (Sad / Depressed)
    3 (Q4): v >= 0, a <  0 (Calm / Peaceful)
    """
    q = np.zeros_like(v, dtype=np.int64)
    q[(v >= threshold) & (a >= threshold)] = 0
    q[(v < threshold) & (a >= threshold)] = 1
    q[(v < threshold) & (a < threshold)] = 2
    q[(v >= threshold) & (a < threshold)] = 3
    return q


def compute_va_metrics(
    v_true: np.ndarray,
    a_true: np.ndarray,
    v_pred: np.ndarray,
    a_pred: np.ndarray,
    quadrant_threshold: float = 0.0,
) -> dict:
    v_true = np.asarray(v_true, dtype=np.float64)
    a_true = np.asarray(a_true, dtype=np.float64)
    v_pred = np.asarray(v_pred, dtype=np.float64)
    a_pred = np.asarray(a_pred, dtype=np.float64)

    v_mae = float(np.mean(np.abs(v_pred - v_true)))
    a_mae = float(np.mean(np.abs(a_pred - a_true)))
    v_rmse = float(np.sqrt(np.mean((v_pred - v_true) ** 2)))
    a_rmse = float(np.sqrt(np.mean((a_pred - a_true) ** 2)))
    v_r = _pearson_r(v_true, v_pred)
    a_r = _pearson_r(a_true, a_pred)
    v_ccc = _ccc(v_true, v_pred)
    a_ccc = _ccc(a_true, a_pred)

    q_true = va_to_quadrant(v_true, a_true, threshold=quadrant_threshold)
    q_pred = va_to_quadrant(v_pred, a_pred, threshold=quadrant_threshold)
    acc_4q = float(np.mean(q_true == q_pred))
    cm = np.zeros((4, 4), dtype=np.int64)
    for t, p in zip(q_true, q_pred):
        cm[t, p] += 1

    return {
        'num_samples': int(len(v_true)),
        'v_mae': v_mae,
        'a_mae': a_mae,
        'mean_mae': 0.5 * (v_mae + a_mae),
        'v_rmse': v_rmse,
        'a_rmse': a_rmse,
        'v_pearson_r': v_r,
        'a_pearson_r': a_r,
        'mean_pearson_r': 0.5 * (v_r + a_r),
        'v_ccc': v_ccc,
        'a_ccc': a_ccc,
        'mean_ccc': 0.5 * (v_ccc + a_ccc),
        'acc_4q': acc_4q,
        'confusion_matrix_4q': cm.tolist(),
    }
