"""Actual MNIST dataset downloading, local caching, and leak-free splitting."""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

EXPECTED_FEATURES = 784
EXPECTED_CLASSES = tuple(range(10))
STANDARD_TRAIN_END = 60000


@dataclass
class MNISTDatasetSplits:
    """Container for MNIST train, validation, and held-out test splits."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    metadata: dict[str, object]


def _resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    resolved = Path(data_dir or os.getenv("DATA_DIR", "./data")).resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def download_and_cache_mnist(data_dir: str | Path | None = None) -> Path:
    """Download the genuine 70,000-image MNIST dataset and cache it locally as NPZ."""
    resolved_dir = _resolve_data_dir(data_dir)
    cache_file = resolved_dir / "mnist_784_cached.npz"
    if cache_file.exists():
        return cache_file

    openml_cache = resolved_dir / "openml_cache"
    openml_cache.mkdir(parents=True, exist_ok=True)

    mnist = fetch_openml(
        name="mnist_784",
        version=1,
        as_frame=False,
        parser="auto",
        data_home=str(openml_cache),
    )

    X = np.asarray(mnist.data, dtype=np.float32)
    y = np.asarray(mnist.target, dtype=np.int64)

    if X.ndim != 2 or X.shape[1] != EXPECTED_FEATURES:
        raise ValueError(f"Expected MNIST shape (*, {EXPECTED_FEATURES}), got {X.shape}")
    if X.shape[0] < STANDARD_TRAIN_END + 1000:
        raise ValueError(f"Unexpected MNIST dataset size: {X.shape[0]}")

    X_train_full = X[:STANDARD_TRAIN_END]
    y_train_full = y[:STANDARD_TRAIN_END]
    X_test_full = X[STANDARD_TRAIN_END:]
    y_test_full = y[STANDARD_TRAIN_END:]

    np.savez_compressed(
        cache_file,
        X_train=X_train_full,
        y_train=y_train_full,
        X_test=X_test_full,
        y_test=y_test_full,
    )
    return cache_file


def load_mnist_splits(
    data_dir: str | Path | None = None,
    train_sample_size: int = 10000,
    test_sample_size: int = 2000,
    validation_split: float = 0.2,
    random_state: int = 42,
) -> MNISTDatasetSplits:
    """Load cached MNIST data and create deterministic train/val/test splits."""
    if train_sample_size < 100 or train_sample_size > STANDARD_TRAIN_END:
        raise ValueError(
            f"train_sample_size must be between 100 and {STANDARD_TRAIN_END}, got {train_sample_size}"
        )
    if test_sample_size < 50 or test_sample_size > 10000:
        raise ValueError(
            f"test_sample_size must be between 50 and 10000, got {test_sample_size}"
        )
    if not (0.05 <= validation_split <= 0.5):
        raise ValueError(
            f"validation_split must be between 0.05 and 0.5, got {validation_split}"
        )

    cache_file = download_and_cache_mnist(data_dir)
    with np.load(cache_file) as data:
        X_train_pool = np.asarray(data["X_train"], dtype=np.float32)
        y_train_pool = np.asarray(data["y_train"], dtype=np.int64)
        X_test_pool = np.asarray(data["X_test"], dtype=np.float32)
        y_test_pool = np.asarray(data["y_test"], dtype=np.int64)

    if train_sample_size < len(X_train_pool):
        X_train_sub, _, y_train_sub, _ = train_test_split(
            X_train_pool,
            y_train_pool,
            train_size=train_sample_size,
            stratify=y_train_pool,
            random_state=random_state,
        )
    else:
        X_train_sub, y_train_sub = X_train_pool, y_train_pool

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_sub,
        y_train_sub,
        test_size=validation_split,
        stratify=y_train_sub,
        random_state=random_state,
    )

    if test_sample_size < len(X_test_pool):
        X_test, _, y_test, _ = train_test_split(
            X_test_pool,
            y_test_pool,
            train_size=test_sample_size,
            stratify=y_test_pool,
            random_state=random_state,
        )
    else:
        X_test, y_test = X_test_pool, y_test_pool

    metadata = {
        "dataset": "mnist_784",
        "source": "openml:mnist_784:v1",
        "num_features": EXPECTED_FEATURES,
        "num_classes": len(EXPECTED_CLASSES),
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "validation_split": float(validation_split),
        "random_state": int(random_state),
        "cache_path": str(cache_file),
    }

    return MNISTDatasetSplits(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        metadata=metadata,
    )
