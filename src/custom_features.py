"""The two features invented by the team (the course requires at least two).

Both are computed from the *raw* 128-sample inertial window of each record, so
they carry information the published 561-feature vector throws away, and both
are cheap enough for a laptop CPU.

Feature 1 - Jerk Index (JI)
    How abruptly the total acceleration changes, relative to how much the
    person is moving at all.  Static activities have almost no jerk; walking
    and especially stairs produce sharp changes.

        JI = mean(|diff(|a_total||)) / mean(|a_total|)

Feature 2 - Angular-Linear Coupling (ALC)
    Correlation between the magnitude of body acceleration and the magnitude of
    body rotation inside the same window.  Stairs and transitions rotate the
    phone while translating it (strong coupling); walking is mostly linear.

        ALC = corr(|a_body|, |w_body|)

Neither feature uses any label, any other record, or any statistic fitted on the
whole dataset, so they cannot leak information across the train/test boundary.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CUSTOM_FEATURES, RAW_SIGNAL_CHANNELS

_CH = {name: i for i, name in enumerate(RAW_SIGNAL_CHANNELS)}


def _magnitude(raw: np.ndarray, prefix: str) -> np.ndarray:
    idx = [_CH[f"{prefix}_x"], _CH[f"{prefix}_y"], _CH[f"{prefix}_z"]]
    return np.sqrt((raw[..., idx] ** 2).sum(axis=-1))


def jerk_index(raw: np.ndarray) -> np.ndarray:
    """Feature 1: normalised mean absolute jerk of the total acceleration."""
    total = _magnitude(raw, "total_acc")            # (n, 128)
    jerk = np.abs(np.diff(total, axis=1))           # (n, 127)
    denom = total.mean(axis=1)
    denom = np.where(denom < 1e-8, 1e-8, denom)
    return jerk.mean(axis=1) / denom


def angular_linear_coupling(raw: np.ndarray) -> np.ndarray:
    """Feature 2: Pearson correlation of body-acc and body-gyro magnitudes."""
    acc = _magnitude(raw, "body_acc")               # (n, 128)
    gyro = _magnitude(raw, "body_gyro")             # (n, 128)
    acc_c = acc - acc.mean(axis=1, keepdims=True)
    gyro_c = gyro - gyro.mean(axis=1, keepdims=True)
    num = (acc_c * gyro_c).sum(axis=1)
    den = np.sqrt((acc_c ** 2).sum(axis=1) * (gyro_c ** 2).sum(axis=1))
    out = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-12)
    return np.clip(out, -1.0, 1.0)


def build_custom_features(raw: np.ndarray) -> pd.DataFrame:
    """Return the team features as a small DataFrame, one row per window."""
    if raw.ndim != 3 or raw.shape[-1] != len(RAW_SIGNAL_CHANNELS):
        raise ValueError(
            f"raw signals must be (n, 128, {len(RAW_SIGNAL_CHANNELS)}), got {raw.shape}"
        )
    values = {
        "jerk_index": jerk_index(raw),
        "angular_linear_coupling": angular_linear_coupling(raw),
    }
    assert list(values) == CUSTOM_FEATURES
    return pd.DataFrame(values)
