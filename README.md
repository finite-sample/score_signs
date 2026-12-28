# Pairwise CJE replication bundle

This bundle reproduces the empirical numbers reported in **From Scores to Signs: Pairwise Win-Rate Estimation with Calibrated LLM Judges** using the public CJE Arena sample.

## Is it easier for an LLM to compare two answers or to score each one?

Ask the same LLM to rank summaries in two ways. Give it one summary at a
time and sort its scores. Then show it two at a time and combine its
preferences into a ranking. Which ranking agrees more closely with human
judgments?

Both studies below report Spearman rank correlations with human ratings
on SummEval. For each model, compare the two methods on coherence,
consistency, fluency and relevance. Counting each model and criterion once
gives the following results from Table 1 in each paper.

| Study and rows compared | Higher correlation for comparisons | Equal as printed | Lower |
|---|---:|---:|---:|
| [Liusie et al.](https://aclanthology.org/2024.eacl-long.8.pdf#page=6) · Comparative Assessment vs. Prompt Scoring | 20 | 4 | 0 |
| [Liu et al.](https://arxiv.org/pdf/2403.16950#page=8) · PAIRS-beam vs. Scoring | 14 | 0 | 2 |

Against G-Eval, which uses more detailed scoring prompts, the corresponding
counts are 17 higher and 7 lower in Liusie et al. and 14 higher and 2 lower
in Liu et al.

For example, GPT-4 Turbo's correlation with human judgments of coherence
rose from 0.44 to 0.53 in Liu et al. On consistency, Mistral 7B fell from
0.37 to 0.30 and GPT-3.5 Turbo from 0.49 to 0.45. The counts describe the
published tables. The criteria share summaries and the methods can use
different numbers of calls. Liusie et al. compare every pair in both orders.

## What can we learn from scores we already have?

The [CJE sample](https://github.com/cimo-labs/cje/tree/4a0cd9cbadba4e28040b243c2d5cf16d8d43d19e/examples/arena_sample)
has only separate scores. Subtracting them tells us how often the judge
and the oracle agree on the order. We would need a second set of judgments
with both answers in the prompt to do the comparison above.

The 480 labeled base responses answer **480 different prompts**. Of the
111,400 pairs on which the oracle preferred one response, the judge tied on
44,623 and agreed on 49,124 of the other 66,777 (73.6%). These comparisons
reuse the same responses. The approximate 95% interval is **69.2% to 77.9%**
if prompts are independent. To estimate uncertainty, we leave out each
prompt and all comparisons involving it in turn (the jackknife).

The judge gave the same score to many responses. Counting a tie as half a
correct call gives 64.1% agreement. Among pairs whose oracle scores differ
by more than 0.30, agreement was 71.1% with half credit for ties and 82.1%
on calls alone.

### Two answers to the same prompt

All 150 probe responses had a base response to the same prompt. In 55
comparisons the base response had an oracle label. The oracle tied on
six, leaving 49 comparisons on 48 distinct prompts. A call is correct
when the higher judge score goes to the response the oracle preferred.

| Compared with base | Pairs | Judge ties | Correct calls | Wrong calls | Predicted base win rate | Oracle base wins |
|---|---:|---:|---:|---:|---:|---:|
| Clone | 14 | 12 | 0 | 2 | 48.1% | 8/14 (57.1%) |
| Parallel-universe prompt | 15 | 9 | 4 | 2 | 50.6% | 6/15 (40.0%) |
| Deliberately unhelpful | 20 | 2 | 18 | 0 | 86.5% | 20/20 (100%) |

The judge got 22 of 26 calls right (84.6%). Those 26 calls concern 26 distinct
prompts. One prompt appeared twice among the 49 comparisons. The judge
tied both times. Counting each comparison once gives a 46.9% tie rate
(23/49). Giving each prompt equal weight gives 45.8% (22/48). Eighteen correct calls came
from the deliberately unhelpful policy. Across the other two policies it got 4 of 8
right and tied 21 times. The parallel-universe policy won 9 of 15 and had
the higher mean oracle score (0.743 vs. 0.656). The reported difference
of −0.087 is **base minus probe**.

The 84.6% and 73.6% rates describe different comparisons that share some
base responses. Their difference cannot tell us whether the judge is better
at comparing answers to the same prompt.

### Separate check of win probabilities

[Check the forecasts](check_transfer.py) against the [held-out results](test_outputs/held_out_prompts.csv).
This asks how well the probabilities travel from one set of prompts to another.
It does not test whether an LLM judges better when shown both answers together.

We set aside all 143 distinct probe prompt IDs **before** forming pairs.
The remaining 426 labeled base responses give 87,710 pairs with unequal
oracle scores. Fitting the same logistic model gives a slope of 4.309.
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
python3 check_transfer.py --data-dir data/cje_public_sample --out-dir outputs
python3 verify_against_bundle.py \
  --generated-dir outputs \
  --bundle-dir test_outputs
python3 -m unittest discover
```

The scripts write the following files to `outputs/`

- `pairwise_cje_reanalysis_metrics.csv`
- `pairwise_cje_reanalysis_per_policy.csv`
- `pairwise_cje_generated_tables.tex`
- `pairwise_cje_reanalysis_summary.txt`
- `held_out_prompts.csv`

The verifier checks all three CSVs by metric or policy. A duplicate key,
missing row, nonfinite value or numerical difference greater than 1e-9
fails the check.

## Rebuild the paper

The paper source is separate from this repository. If you have the LaTeX
source and bibliography in the parent directory, run the following command.

```bash
bash build_pairwise_cje_paper.sh ..
```

That recompiles `../pairwise_cje_paper.tex` into `../pairwise_cje_paper.pdf`.

## Metric conventions used in the scripts

The all-pairs construction follows the same orientation used in the paper bundle:

- responses are paired in dataset order with `i < j`
- the pairwise judge signal is `D_ij = S_j - S_i`
- the pairwise oracle outcome is `Y_ij = 1{Q_j > Q_i}`

The conditional probabilities by sign and the in-sample AUC depend on the
file order. For instance, reversing it changes the share of judge ties in
which the second response wins from 52.5% to 47.5%. Agreement is unchanged.
We use decimal subtraction for the strict 0.30 cutoff and for equal score
margins. The all-pairs logistic AUC and Brier score describe the training
pairs. The separate held-out check uses new prompts.

For the same-prompt probe comparisons:

- the base policy is compared against each probe policy on matched `prompt_id`
- oracle ties are dropped before computing the policy-pair counts
- the judge difference is `judge_base - judge_probe`
- the oracle outcome is `1{oracle_base > oracle_probe}`

That convention reproduces the same-prompt table and the per-policy summary in the paper.
