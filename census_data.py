"""The fixed Census designs used in the paper; data files are not distributed."""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler


# One-based positions in the prepared 104-column files, including the intercept.
LOW_DIM_COLUMNS = (1, 32, 4, 31, 2, 7, 5, 63, 55)
DROPPED_COLUMNS = (10, 16, 32, 41, 53, 58, 64, 65)
DESIGN_HASHES = {
    9: "c1e990089eb3241a584627163d7c4086fdef6047119b6edd9c1ba3633767015e",
    96: "7fde504192d60f73de3e5ea9b2d46cbf418619abcd41e1355953e27a3da9176e",
}


def load_census(data_dir, dimension):
    """Return CPU float64 X, y and JSON-serializable preprocessing metadata.

    Input: headerless X.csv, X_validation.csv, X_test.csv and corresponding
    y files. All three splits are concatenated, in that order, because this is
    posterior inference on the combined observations, not held-out prediction.
    Both designs reproduce the original float32 rounding before float64 use.
    The d=9 columns are the saved screening result; the d=96 columns are the
    saved rank-revealing QR result. Neither selection is repeated here.
    """
    if dimension not in (9, 96):
        raise ValueError("dimension must be 9 or 96")
    root = Path(data_dir)
    x_files = ("X.csv", "X_validation.csv", "X_test.csv")
    y_files = ("y.csv", "y_validation.csv", "y_test.csv")
    widths = [
        pd.read_csv(root / name, header=None, nrows=1).shape[1]
        for name in x_files
    ]
    if widths != [104, 104, 104]:
        raise ValueError("Each prepared predictor file must have 104 columns")
    columns = (
        list(LOW_DIM_COLUMNS) if dimension == 9
        else [j for j in range(1, 105) if j not in DROPPED_COLUMNS]
    )
    if dimension == 9:
        parts = [pd.read_csv(root / name, header=None) for name in x_files]
        row_counts = [len(part) for part in parts]
        names = [f"feature_{j}" for j in range(1, 105)]
        for part in parts:
            part.columns = names
        frame = pd.concat(parts, ignore_index=True)
        selected = [f"feature_{j}" for j in columns]
        preprocessor = ColumnTransformer([
            ("unscaled", "passthrough", selected[:1]),
            ("scaled", StandardScaler(), selected[1:]),
        ])
        matrix = preprocessor.fit_transform(frame[selected])
    else:
        indices = [j - 1 for j in columns]
        parts = [
            pd.read_csv(root / name, header=None, usecols=indices,
                        dtype=np.float64).to_numpy(copy=False)
            for name in x_files
        ]
        row_counts = [len(part) for part in parts]
        matrix = np.concatenate(parts, axis=0)
        means = matrix[:, 1:].mean(axis=0)
        scales = matrix[:, 1:].std(axis=0, ddof=0)
        if np.any(scales <= 1e-12):
            raise ValueError("The retained design contains a constant predictor")
        matrix[:, 1:] -= means
        matrix[:, 1:] /= scales
    responses = [
        pd.read_csv(root / name, header=None).to_numpy().reshape(-1)
        for name in y_files
    ]
    if [len(part) for part in responses] != row_counts:
        raise ValueError("Predictor and response row counts do not match")
    response = np.concatenate(responses)
    if not np.isfinite(matrix).all() or not np.isin(response, [0, 1]).all():
        raise ValueError("Predictors must be finite and responses must be binary")
    if not np.all(matrix[:, 0] == 1):
        raise ValueError("The first column must be an intercept of ones")
    X = torch.tensor(matrix, dtype=torch.float32).double()
    y = torch.tensor(response, dtype=torch.float32).double()
    digest = hashlib.sha256(
        X.numpy().tobytes() + y.numpy().tobytes()
    ).hexdigest()
    metadata = {
        "observations": len(y),
        "dimension": dimension,
        "split_rows": row_counts,
        "columns_one_based": columns,
        "intercept_scaled": False,
        "standardization": "all combined rows; population standard deviation",
        "rounding": "float64 preprocessing, float32 design, float64 inference",
        "design_sha256": digest,
        "matches_paper_design": digest == DESIGN_HASHES[dimension],
    }
    return X, y, metadata
