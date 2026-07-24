# Analysis Plan — Pre-Registered Before Results (2026-07-25)

Committed before any task in the 15-config (+1 replicate) grid has run.
Written down now specifically so that focal contrasts cannot be chosen
after seeing outcomes — see rationale below.

## Design

5×3 factorial, WebShop shopping task, n=150 tasks/cell (task_file_limit=30
× 5 categories):

- **Write strategy** (5): raw, extracted, summarized, hierarchical, structured
- **Retrieval method** (3): cosine, bm25, hybrid
- 15 cells total, one lane each. Primary outcome: `overall_success` (binary,
  task-level). Secondary: per-step latency, token cost (from
  `results/usage_log.jsonl`, now config-tagged as of commit `4df109e`).

Plus one replicate cell (16th lane) to estimate run-to-run variance,
otherwise fully confounded with between-cell differences with n=1 run/cell.
Replicate config TBD at launch time — pick the cell nearest the median
observed cost/latency once the other 15 are underway, so the variance
estimate isn't itself cherry-picked toward an extreme cell.

## Primary focal contrasts (confirmatory, pre-registered)

Chosen now, before any data exists, because these are the ones the paper's
central claims will rest on:

1. **raw vs. summarized**, marginal over retrieval method (i.e., pooling
   cosine/bm25/hybrid within each write strategy). This is the contrast
   that motivated the whole implementation-parity audit — the original
   concern was raw unexpectedly outperforming summarized. Testing it as a
   planned contrast means that concern gets a real answer either way,
   rather than becoming a post-hoc explanation for whichever cell looks
   good.
2. **structured/hierarchical vs. raw**, marginal over retrieval method —
   does explicit structuring of memory content improve task success over
   unstructured raw storage.
3. **hybrid vs. {cosine, bm25}**, marginal over write strategy — does
   hybrid's extra per-query LLM call (and cost) buy a significant success-rate
   improvement, for the paper's cost-benefit section.

Significance for these three: two-proportion z-test (or Fisher's exact for
small cells), Bonferroni-corrected across the 3 (α=0.05/3≈0.017). Report
effect size (risk difference + 95% CI) alongside p-value, not p-value alone.

## Everything else is exploratory

All other pairwise cell comparisons (the remaining ~102 of 105 possible
pairs across 15 cells) are exploratory: report descriptively, flag as
exploratory in any table/figure, do not present as confirmatory findings,
and do not apply the same corrected-α standard to them (they weren't
pre-registered, so a "significant" result there is hypothesis-generating,
not hypothesis-confirming).

## Why this is written down now, not after

Choosing which 2-3 of 105 pairwise comparisons to foreground *after* seeing
all outcomes is a well-known form of multiple-comparisons bias (garden of
forking paths) — a reviewer cannot distinguish "we predicted this contrast
would matter" from "we picked the contrast that happened to look good,"
and no amount of additional compute or re-analysis repairs that after the
fact. Pre-registering the 3 contrasts above, before task 1 of 2250 has run,
is the only point at which this problem is actually fixable.

## Known limitations carried from `docs/011`

- Not reproducible (temperature=1.0, no seeding) — do not claim seeded
  reproducibility for any contrast above.
- n=1 run/cell (n=2 for the replicate cell only) — the replicate's variance
  estimate is itself low-precision; treat it as a sanity check on
  confound-vs-noise, not a precise variance figure.
- Raw is the only strategy exposed to unbounded-length entries (still
  unmeasured how often turns exceed 2048 tokens) — flag this as a
  potential confound specifically for contrast #1, not just a general
  caveat.
