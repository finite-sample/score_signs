#!/usr/bin/env python3
"""Compare all three regenerated CSVs by their metric or policy keys."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FILES = {
    "pairwise_cje_reanalysis_metrics.csv": "metric",
    "pairwise_cje_reanalysis_per_policy.csv": "policy",
    "held_out_prompts.csv": "policy",
}


def read_table(path, key):
    data = pd.read_csv(path).set_index(key, verify_integrity=True).sort_index()
    if data.index.hasnans or not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError(f"Missing keys or nonfinite values in {path}")
    return data


def verify(generated, bundle):
    for filename, key in FILES.items():
        pd.testing.assert_frame_equal(
            read_table(generated / filename, key),
            read_table(bundle / filename, key),
            obj=filename,
            check_dtype=False,
            check_exact=False,
            rtol=0,
            atol=1e-9,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    args = parser.parse_args()
    verify(args.generated_dir, args.bundle_dir)
    print("Verification passed.")


if __name__ == "__main__":
    main()
