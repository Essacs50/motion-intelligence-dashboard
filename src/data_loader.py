"""Loading and validating the UCI HAR dataset.

The dataset ships with an official subject-disjoint split: 21 volunteers in
``train`` and 9 different volunteers in ``test``. We keep that split exactly as
published, because it is the honest way to measure generalisation to *unseen
people* (see docs/شرح-عربي.md for why this matters).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import split as split_rule
from .config import ACTIVITY_NAMES, DATA_DIR, RAW_SIGNAL_CHANNELS


@dataclass
class Dataset:
    """A ready-to-use bundle of one split (train or test)."""

    X: pd.DataFrame          # 561 published features
    y: np.ndarray            # activity id 1..6
    subjects: np.ndarray     # volunteer id
    raw: np.ndarray | None   # (n_windows, 128, 9) raw inertial signals, optional

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.y)


def _read_features_names(data_dir: Path) -> list[str]:
    path = data_dir / "features.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python scripts/download_data.py"
        )
    names = []
    for line in path.read_text().strip().splitlines():
        _, name = line.split(maxsplit=1)
        names.append(name.strip())
    if len(names) != 561:
        raise ValueError(f"expected 561 feature names, found {len(names)}")
    return names


def _make_unique(names: list[str]) -> list[str]:
    """The published feature list contains duplicates (e.g. fBodyAcc-...).

    Pandas needs unique column names, so duplicated names get a suffix.
    """
    seen: dict[str, int] = {}
    out = []
    for name in names:
        if name in seen:
            seen[name] += 1
            out.append(f"{name}__dup{seen[name]}")
        else:
            seen[name] = 0
            out.append(name)
    return out


def _load_raw(split_dir: Path) -> np.ndarray:
    channels = []
    for channel in RAW_SIGNAL_CHANNELS:
        path = split_dir / "Inertial Signals" / f"{channel}_{split_dir.name}.txt"
        channels.append(np.loadtxt(path))
    # (n_windows, 128, 9)
    return np.stack(channels, axis=-1)


def _read_feature_matrix(split_dir: Path, split: str, names: list[str]) -> pd.DataFrame:
    """Read ``X_<split>.txt``, or its gzipped copy when that is what is present.

    The Drive copy of the dataset stores the two large feature matrices
    (X_train, X_test) compressed, because Google Drive refuses single files over
    25 MB.  pandas reads .gz transparently, so the rest of the code is identical
    whether the plain text file or the compressed one is on disk.
    """
    for candidate in (split_dir / f"X_{split}.txt", split_dir / f"X_{split}.txt.gz"):
        if candidate.exists():
            return pd.read_csv(candidate, sep=r"\s+", header=None, names=names)
    raise FileNotFoundError(
        f"neither X_{split}.txt nor X_{split}.txt.gz found in {split_dir}"
    )


def load_split(split: str, data_dir: Path | None = None,
               with_raw: bool = True) -> Dataset:
    data_dir = Path(data_dir or DATA_DIR)
    split_dir = data_dir / split
    if not split_dir.exists():
        raise FileNotFoundError(
            f"{split_dir} not found. Run: python scripts/download_data.py"
        )

    names = _make_unique(_read_features_names(data_dir))
    X = _read_feature_matrix(split_dir, split, names)
    y = pd.read_csv(split_dir / f"y_{split}.txt", header=None)[0].to_numpy(dtype=int)
    subjects = pd.read_csv(
        split_dir / f"subject_{split}.txt", header=None
    )[0].to_numpy(dtype=int)

    _validate(X, y, subjects, split)
    # The raw 128-sample windows are only needed for the team-designed features;
    # the classifiers work on the published 561 features alone.
    raw = _load_raw(split_dir) if with_raw else None
    return Dataset(X=X, y=y, subjects=subjects, raw=raw)


def _validate(X: pd.DataFrame, y: np.ndarray, subjects: np.ndarray, split: str) -> None:
    if not (len(X) == len(y) == len(subjects)):
        raise ValueError(f"{split}: X/y/subject lengths differ")
    if X.isna().any().any():
        raise ValueError(f"{split}: NaNs found in feature matrix")
    unknown = set(np.unique(y)) - set(ACTIVITY_NAMES)
    if unknown:
        raise ValueError(f"{split}: unknown activity ids {unknown}")


def _concat(a: Dataset, b: Dataset) -> Dataset:
    """Stack two splits into one pool, keeping the row order."""
    raw = None if a.raw is None or b.raw is None else np.concatenate([a.raw, b.raw], axis=0)
    return Dataset(
        X=pd.concat([a.X, b.X], ignore_index=True),
        y=np.concatenate([a.y, b.y]),
        subjects=np.concatenate([a.subjects, b.subjects]),
        raw=raw,
    )


def _subset(pool: Dataset, subjects: set[int]) -> Dataset:
    mask = np.isin(pool.subjects, list(subjects))
    return Dataset(
        X=pool.X.loc[mask].reset_index(drop=True),
        y=pool.y[mask],
        subjects=pool.subjects[mask],
        raw=None if pool.raw is None else pool.raw[mask],
    )


def load_dataset(data_dir: Path | None = None,
                 with_raw: bool = True) -> tuple[Dataset, Dataset]:
    """Return (train, test) following the rule in ``src/split.py``.

    With SPLIT_MODE == "official" this is the published split, untouched. With
    SPLIT_MODE == "custom" the two published halves are pooled and regrouped by
    the volunteer ids listed in that file, so no volunteer can end up on both
    sides.
    """
    train = load_split("train", data_dir, with_raw=with_raw)
    test = load_split("test", data_dir, with_raw=with_raw)

    if split_rule.SPLIT_MODE != "official":
        pool = _concat(train, test)
        train = _subset(pool, set(split_rule.train_subjects()))
        test = _subset(pool, set(split_rule.test_subjects()))

    overlap = set(train.subjects.tolist()) & set(test.subjects.tolist())
    if overlap:  # a real leak would show up here immediately
        raise ValueError(f"subject leakage between train and test: {overlap}")
    return train, test


def describe(train: Dataset, test: Dataset) -> pd.DataFrame:
    rows = []
    for name, ds in (("train", train), ("test", test)):
        counts = pd.Series(ds.y).map(ACTIVITY_NAMES).value_counts()
        for activity, n in counts.items():
            rows.append(
                {"split": name, "activity": activity, "windows": int(n),
                 "pct": round(100 * n / len(ds), 2)}
            )
    return pd.DataFrame(rows)
