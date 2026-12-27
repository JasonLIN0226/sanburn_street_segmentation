# What improved after three iterations?

**Keep A08 as the quality baseline.** A11 saved 8.85% in first-run cost and 11.83% in time on 14 held-out scans. It also introduced extra street area and lost four qualifying segments on balance. Use it for a faster draft with human inspection. The additional visual review in A12 did not change any held-out mask. None of the three experiments changed the production defaults or the sign-off requirement.

[Anonymized data](reports/sol-a10-a12.json) · [Settings and rollback](../docs/operations.md#切换-a10a11a12) · [Release commits](../CHANGELOG.md)

## Design

We used the original random ten scans for development. We then froze the A12 candidate, the selection rule, the metric code and the preselected check locations before scoring the 14 remaining compact scans in the same 25-sheet archive. A separate 16-tile map exercised the staged path offline with mocked replies. It contributes no accuracy or cost measurement. This is a holdout for this iteration within a familiar archive. GT v1 is the project's accepted model-assisted reference. Independent cartographic labels and repeated live samples would be needed to test wider validity.

Each arm used GPT-6.2 Sol medium, the evidence street policy, WebSocket transport, the same underlying images, inner-edge fitting and the same per-scan survey. Neither reference geometry nor evaluation points were available to the agent. The inference steps use no sheet identifier for decisions. We used a single draw for each distinct tracing policy per scan, with no selection among retries.

| Version | Evidence and action | Work shared with its control |
|---|---|---|
| A08 | Survey coordinates without tentative verdicts. | Existing development drafts, fresh live control on all 14 holdout scans using the historical revision. |
| A10 | [Check geometry](../streetops/refine.py) for crossings, repeated points and reversals. Request up to two single-street redraws. Reject incompatible changes. | Use the verified A08 drawing to isolate the effect of checking it. |
| A11 | [Atlas prompt](../streetops/policy/atlas.txt) with overview, ordered windows, a 192 px shared strip, positions grouped by view and concise perimeter coordinates. Decode into the existing plan contract. Retain geometry checks. | Reuse only the validated survey. Generate every drawing again. This bundles context, prompt, overlap and serialization changes. |
| A12 | [Select local questions](../streetops/focus.py) from unaccounted survey leads and deep color inside a draft. At most one call with three targets, including at most one possible intrusion. Compare original and tinted draft side by side. | Reuse the verified A11 draft and redraws. Call the model only for fresh questions. An unsupported edit can be declined. |

A12 validates edit locality, evidence, area and collisions before rendering. A single overlapping exclusion can be superseded only if it meets the overlap, paint and collateral checks. We adjusted that rule on development data and reused the same tool proposals there. The rule was frozen before holdout scoring. There is no automatic removal based on color.

Two engineering references shaped the test. [Context engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) motivated retrieving local details only when needed. [Agent evaluation guidance](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) motivated scoring the delivered artifact separately from tool traces. The cutoffs and release decision here are specific to this project.

## Holdout results

| Version | F1 | Exact IoU | Miss | Extra | ≥90% | <10% | Building hits | USD for 14 | Mean | P90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A08 | 98.76% | 96.04% | 1.36% | 1.07% | 193 | 8 | 3 | 2.6193 | 123.3 s | 161.9 s |
| A10 | 98.76% | 96.04% | 1.36% | 1.07% | 193 | 8 | 3 | 2.8193 | 135.4 s | 199.2 s |
| A11 | 98.57% | 95.74% | 1.15% | 1.67% | 189 | 7 | 0 | 2.3875 | 108.7 s | 142.2 s |
| A12 | 98.57% | 95.74% | 1.15% | 1.67% | 189 | 7 | 0 | 2.4450 | 111.4 s | 146.1 s |

- Match over the full scan within 15 native pixels. Then [exclude only documented, exclusively owned outlet extensions](../scripts/grade_exits.py). This retains 96.71% of reference street pixels. All off-street spill still counts. Miss uses reference area and extra uses predicted area. Average each rate and F1 equally across street-positive sheets. Exact IoU uses no tolerance.
- Of 208 segments, A12 gained three and lost seven at the 90% threshold. It recovered two severely missed segments and introduced one. Segment coverage uses only pixels unique to that segment. A larger average recall can coexist with fewer qualifying streets. All versions passed the same 118/119 corridor checks, which require ≥90% path coverage and a connected route between gates.
- Before viewing holdout results, we used original images to mark 123 street cores and 408 small windows inside apparent buildings. Four cores failed against the reference itself and were excluded. All 408 building windows passed the reference check. A hit means ≥10% coverage of a 21 × 21 native pixel window. This sampling favors visible colored structures and cannot certify zero intrusions.
- For a separate diagnostic, we pooled high-risk spill sites across all four versions, shuffled them and inspected original-only crops without an arm marker. Of 38 sites, 17 were judged building interiors clear of GT streets, 17 were uncertain and four were other structures or ground. A08 and A10 hit 16 windows on three sheets. A11 and A12 hit one new window on a fourth sheet. These are targeted windows, can overlap one building and must not be interpreted as prevalence.
- The locked primary comparison was A12 against A08. Six sheets improved, seven declined and one tied. The mean change was −0.195 percentage points. A 20,000-draw paired sheet bootstrap gave a descriptive 95% interval from −1.255 to +0.812 points, or −1.178 to +0.829 when resampling cities. The result establishes neither superiority nor equivalence. These intervals describe sampled maps only. They omit repeated-model uncertainty.
- The six sheets from three cities absent in development improved from 98.62% to 99.23%. The eight from familiar cities fell from 98.86% to 98.07%. Removing another 3% or 5% on all sides after matching drops 10.64% or 20.23% of the remaining GT street area. The A12 gap widens to −0.267 or −0.318 points. These cuts are sensitivity checks only.

## Why some edits helped and others did not

**A10.** Five holdout sheets triggered seven redraws. Six passed the shape checks, one was rejected and four final masks changed. The mean F1 change was −0.00011 points. Geometric validity is a useful guardrail but an expensive reason to re-query on its own. A separate development stress check on archived A09 drawings had one invalid optional response among nine jobs. Its four calls cost $0.127468 in total. The failure is outside the 96 scored masks and inside the budget ledger. A12 keeps a valid draft on a known, settled optional output failure. Unresolved billing and cancellations follow the normal stop path.

**A11.** Eighty-seven percent of the $0.231816 saving comes from 20,273 fewer output tokens at the recorded rate. Total inputs fell only 2.17%, from 671,430 to 656,887. Eleven of 14 scans cost less, and 12 were faster. Pooled across pixels, A11 and A12 actually missed 1,720,268 pixels against 1,685,085 for A08. Sheet-weighted recall improved because the maps have different amounts of road. The new masks fixed 1,091,827 spill pixels and introduced 1,689,235. One connected region alone accounted for 852,242 new spill pixels. That error extended an inferred street across a printed scale without a supported opposite bank. The image set is too small to assign causality to a single prompt or memory change.

**A12.** On development maps six review calls led to nine questions and two accepted additions. The reference coverage of a short alley rose from 2.9% to 100%. A08 already covered it. On the holdout the model declined all four additions and one removal. The five calls cost $0.057580 and added 2.7 seconds per sheet on average. All 14 final mask hashes matched A11. Five of seven severe misses had no survey landmark within 32 pixels of an unmatched exclusive street pixel, even at 64 pixels. One more lacked a qualifying route clue. Only one was targeted. Requested addition windows covered 3.08% of missed area and the removal window covered 0.91% of extra area. These are post-scoring diagnostics. A useful next test would measure how often independent image cues locate missing streets before paying for any more reviews.

## Development and cost accounting

| Version | F1 on nine positives | ≥90% of 125 | Severe | Passed links | Building hits | USD for ten | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| A08 | 97.15% | 110 | 4 | 82/82 | 1/262 | 1.846 | 126.1 s |
| A10 | 97.15% | 110 | 4 | 82/82 | 1/262 | 1.899 | 130.5 s |
| A11 | 97.11% | 108 | 4 | 78/82 | 0/262 | 1.658 | 103.1 s |
| A12 | 97.17% | 109 | 2 | 78/82 | 0/262 | 1.762 | 109.3 s |

All four left the negative control blank. Its cost and duration are included. The small development lead on F1 reversed under both additional border cuts and did not carry to the holdout. The four new development connectivity failures are a separate reason for visual review.

First-run costs sum measured usage for each required stage once. First-run time uses measured time to draft, substitutes the original survey for a cache lookup, substitutes the measured geometry window for a replayed drawing and adds the measured focus stage for A12. This is a per-map estimate. Parallel batch elapsed time and provider invoices measure different quantities. Shared work must not be billed again when totaling the study.

The new study metered 81 calls and $6.649204 including the stress check, repairs and development trials. The holdout subset used $4.920432. Previous project usage was $23.1668652. The project ledger closed at $29.8160692 of $50 with no pending charges. Prices, cache behavior and latency can change.

## Offline verification

The anonymous report includes per-sheet pairs, group aliases, version fingerprints, metrics, thresholds, bootstrap results and the incremental ledger. Run the tests from the `agent` directory. No key is required.

```sh
uv run --frozen python -m pytest -q tests/test_comparison.py
uv run --frozen python scripts/verify_versions.py
```

With the private reference, the original annotation archive and the exported comparison directory, the following commands independently check scan and mask hashes, street ownership, exclusion masks, area scores, corridor and building checks, and margin sensitivity. These files are excluded from Git.

```sh
for group in dev blind
do
  PYTHONPATH=. uv run --frozen python -m scripts.verify_comparison \
    "$REFERENCE" "$ANNOTATIONS" "$BUNDLE/$group"
done
```

The verifier emits one JSON record per scan. Reconstructing paid model outputs bit for bit is outside the scope of this check.
