# Pairwise CJE replication bundle

This bundle reproduces the empirical numbers reported in **From Scores to Signs: Pairwise Win-Rate Estimation with Calibrated LLM Judges** using the public CJE Arena sample.

## What does a correct comparison tell us?

In a [pair of movie reviews](https://github.com/acmi-lab/counterfactually-augmented-data/blob/6f232a1d2a11462a30ce08fb4825b734ab30828e/sentiment/combined/paired/test_paired.tsv#L2-L3),
a sentiment classifier gave the negative original an 89.0% chance of being
positive and the positive rewrite a 97.5% chance. It got the order right.
At a 50% cutoff it called both positive. The [blog post](https://www.gojiberries.io/comparative-advantage-calibrated-pairwise-win-rates-from-llm-judge-scores/)
uses this distinction to ask what we can learn from an LLM judge.

The 480 labeled base responses answer **480 different prompts**. Of the
111,400 pairs on which the oracle preferred one response, the judge tied on
44,623 and agreed on 49,124 of the other 66,777 (73.6%). These comparisons
reuse the same responses. The all-pairs Wilson bounds in the replication
output treat the pairs as independent. To estimate uncertainty for new
prompts, resample prompts and rebuild the comparisons.

### Two answers to the same prompt

Of 150 probe responses, 55 had a labeled base response to the same prompt.
The oracle tied on six. Here is what happened on the remaining 49 comparisons
(48 distinct prompts). A call is correct when the higher judge score goes
to the response the oracle preferred.

| Compared with base | Pairs | Judge ties | Correct calls | Wrong calls | Predicted base win rate | Oracle base wins |
|---|---:|---:|---:|---:|---:|---:|
| Clone | 14 | 12 | 0 | 2 | 48.1% | 8/14 (57.1%) |
| Parallel-universe prompt | 15 | 9 | 4 | 2 | 50.6% | 6/15 (40.0%) |
| Deliberately unhelpful | 20 | 2 | 18 | 0 | 86.5% | 20/20 (100%) |

The judge got 22 of 26 calls right (84.6%). Eighteen came from the
deliberately unhelpful policy. Across the other two policies it got 4 of 8
right and tied 21 times. The parallel-universe policy won 9 of 15 and had
the higher mean oracle score (0.743 vs. 0.656). The reported difference
of −0.087 is **base minus probe**.

[Check the forecasts](check_transfer.py) against the [held-out results](test_outputs/held_out_prompts.csv).
We set aside all 143 distinct probe prompt IDs **before** forming pairs.
The remaining 426 labeled base responses give 87,710 pairs with unequal
oracle scores. Fitting the same logistic model gives a slope of 4.306.
We predict the probability of a base win from the base score minus the
probe score. A judge tie predicts 50%.

The Brier score averages the squared difference between that probability
and the observed outcome (1 for a base win, 0 for a loss). Lower is better.
On all 49 comparisons it was 0.167, versus 0.250 for a constant 50% forecast.
On the 29 clone and parallel-universe comparisons it was 0.254. This is a
small sample, and the pooled result depends on which policies we compare.

## What is included

- `download_cje_sample.py` downloads the public sample files from a [fixed revision of CJE](https://github.com/cimo-labs/cje/tree/4a0cd9cbadba4e28040b243c2d5cf16d8d43d19e/examples/arena_sample).
- `reanalyze_pairwise_cje.py` recomputes the pointwise, pairwise, and same-prompt metrics used in the paper.
- `verify_against_bundle.py` compares regenerated outputs to the bundled CSV files with a small tolerance.
- `build_pairwise_cje_paper.sh` recompiles the LaTeX paper.
- `requirements.txt` lists the Python packages used by the analysis script.

## Files expected from the public sample

The analysis only needs four files from the public Arena sample:

- `fresh_draws/base_responses.jsonl`
- `probe_slice/clone_probe.jsonl`
- `probe_slice/parallel_universe_prompt_probe.jsonl`
- `probe_slice/unhelpful_probe.jsonl`

The downloader script places them into a flat local directory as:

- `base_responses.jsonl`
- `clone_probe.jsonl`
- `parallel_universe_prompt_probe.jsonl`
- `unhelpful_probe.jsonl`

The analysis script accepts either layout.

## Quick start

Install the packages in `requirements.txt` in a Python environment, then run
these commands from the repository root.

```bash
python3 download_cje_sample.py --out-dir data/cje_public_sample
python3 reanalyze_pairwise_cje.py \
  --data-dir data/cje_public_sample \
  --out-dir outputs
python3 verify_against_bundle.py \
  --generated-dir outputs \
  --bundle-dir test_outputs
python3 check_transfer.py --data-dir data/cje_public_sample --out-dir outputs
python3 -m unittest test_transfer
```

The scripts write the following files to `outputs/`

- `pairwise_cje_reanalysis_metrics.csv`
- `pairwise_cje_reanalysis_per_policy.csv`
- `pairwise_cje_generated_tables.tex`
- `pairwise_cje_reanalysis_summary.txt`
- `held_out_prompts.csv`

## Rebuild the paper

The paper source is separate from this repository. If you have the LaTeX
source and bibliography in the parent directory, run the following command.

```bash
bash build_pairwise_cje_paper.sh ..
```

That recompiles `../pairwise_cje_paper.tex` into `../pairwise_cje_paper.pdf`.

## Notes on exact reproducibility

Most metrics reproduce exactly down to machine precision. One tiny nuisance is the symmetric-logistic AUC, which can vary in the fifth decimal place depending on the exact library version and whether the score is taken from probabilities or margins. The paper only reports that quantity rounded to three decimals, so the scientific claim is unaffected. The verification script therefore uses a small tolerance.

## Metric conventions used in the scripts

The all-pairs construction follows the same orientation used in the paper bundle:

- responses are paired in dataset order with `i < j`
- the pairwise judge signal is `D_ij = S_j - S_i`
- the pairwise oracle outcome is `Y_ij = 1{Q_j > Q_i}`

This choice reproduces the bundled CSV definitions, including the conditional quantities by sign of `D_ij`.

For the same-prompt probe comparisons:

- the base policy is compared against each probe policy on matched `prompt_id`
- oracle ties are dropped before computing the policy-pair counts
- the judge difference is `judge_base - judge_probe`
- the oracle outcome is `1{oracle_base > oracle_probe}`

That convention reproduces the same-prompt table and the per-policy summary in the paper.
