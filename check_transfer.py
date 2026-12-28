"""Does a margin learned across prompts predict wins on the same prompt?"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from reanalyze_pairwise_cje import (
    fit_symmetric_logit,
    labeled_responses,
    load_jsonl,
    resolve_data_paths,
)


def labels(path):
    """Keep one labeled response per prompt within a policy."""
    data = labeled_responses(load_jsonl(path))
    scores = data.set_index("prompt_id", verify_integrity=True)
    return scores[["judge_score", "oracle_label"]]


def fit_margin(base, reserved):
    """Exclude every probe prompt before forming cross-prompt pairs."""
    train = base.loc[~base.index.isin(reserved)]
    judge, oracle = train.to_numpy().T
    i, j = np.triu_indices(len(train), 1)
    keep = oracle[j] != oracle[i]
    margin = (judge[j] - judge[i])[keep]
    win = (oracle[j] > oracle[i])[keep].astype(float)
    beta, _, _ = fit_symmetric_logit(margin, win)
    return len(train), len(win), beta


def compare(base, probe, beta):
    """Orient all estimates as base versus probe, dropping oracle ties only."""
    matched = base.join(probe, how="inner", rsuffix="_probe", validate="one_to_one")
    gap = matched.oracle_label - matched.oracle_label_probe
    usable = matched.loc[gap != 0]
    if usable.empty:
        raise ValueError("No matched prompts with distinct oracle scores.")
    difference = gap.loc[usable.index]
    margin = usable.judge_score - usable.judge_score_probe
    win = (difference > 0).astype(float)
    forecast = expit(beta * margin)
    return {
        "matched": len(matched),
        "pairs": len(usable),
        "judge_ties": (margin == 0).sum(),
        "correct": (margin * difference > 0).sum(),
        "wrong": (margin * difference < 0).sum(),
        "base_wins": int(win.sum()),
        "base_win_rate": win.mean(),
        "predicted_base_win_rate": forecast.mean(),
        "mean_oracle_base_minus_probe": difference.mean(),
        "brier": ((forecast - win) ** 2).mean(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    paths = resolve_data_paths(args.data_dir)
    base = labels(paths.base)
    probes = {
        "clone": labels(paths.clone_probe),
        "parallel_universe_prompt": labels(paths.parallel_probe),
        "unhelpful": labels(paths.unhelpful_probe),
    }
    reserved = set().union(*(probe.index for probe in probes.values()))
    n, pairs, beta = fit_margin(base, reserved)
    print(f"{len(reserved)} reserved prompts, {n} training prompts, {pairs} pairs")
    print(f"Fitted slope {beta:.6f}")
    summary = pd.DataFrame(
        [{"policy": name, **compare(base, data, beta)} for name, data in probes.items()]
    )
    args.out_dir.mkdir(exist_ok=True, parents=True)
    summary.to_csv(args.out_dir / "held_out_prompts.csv", index=False, float_format="%.6f")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
