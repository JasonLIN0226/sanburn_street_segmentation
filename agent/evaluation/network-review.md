# What does a shared road network buy? · A13–A17

**Try A14 first for supervised batches.** Local checks removed some overdraw without another model call. A17 won the prespecified development comparison. In the regression set, its review changed one of fourteen masks relative to A14. This was largely an extension along a sheet edge. The other thirteen were byte-identical. Both modes remain optional and every first draft still requires human approval.

[Run settings and rollback](../docs/operations.md#切换-a13-至-a17) · [Version snapshots](../CHANGELOG.md) · [Numerical evidence](reports/sol-a13-a17.json) · [Checks](../tests/test_iterations.py)

## Five questions, five frozen implementations

The experiment started with [A08](evidence-memory.md), the quality control from [the previous comparison](targeted-review.md). A08 sends the tracer spatial anchors from the survey and original image views. The diagnosis and prediction preceded each development score. The local A13 and A14 runs were committed after their offline measurements and before the next iteration. A15 through A17 were committed before their live measurements. Alternatives branch from a common draft where that isolates the change.

| Version | Diagnosis and test | What happened on the ten development sheets |
|---|---|---|
| [A13](../streetops/frontage.py) | A small local edge search cannot reach a façade deep inside an overdrawn mask. Search across a longer printed side and require repeated ink, tinted structure and pale street support. Roll back cuts that fail topology checks. | 17 local trims. One fixed building hit fell to zero. Hits at 13 previously difficult sites fell from 7 to 2. No new missed pixels beyond tolerance. |
| [A14](../streetops/passages.py) | Shrinking cannot recover an omitted road. Find opposed printed banks, verify a clear core, exclude barriers and require both ends to meet the draft. | Recovered one through street from 1.4% to 89.1% coverage. It cleared the severe-miss threshold and fell short of the 90% target. |
| [A15](../streetops/policy/revisit.txt) | A double-ended test misses other openings. Retrieve unexplained box locations from the draft as well as uncovered survey leads. Give the reviewer paired raw and overlay views. | Four accepted edits from nine calls. One more segment reached 90%. One addition extended an internal passage absent from the reference. |
| [A16](../streetops/policy/concise.txt) | The earlier cheaper drawing changed both its views and its encoding. Keep A14's ordered images, survey and spatial header. Test a shorter edge vocabulary and its format instructions. | Drawing output fell from 72,183 to 59,424 tokens, first-run cost fell 7.73%, and five connections were lost on three sheets. Six segments crossed 90% upward, five downward. Higher F1 alone would hide the disconnected routes. |
| [A17](../streetops/policy/network.txt) | Preserve the detailed A08 trace. Use only unresolved draft coordinates, a shared preview of the proposed road network and distinct raw windows. Check a real entry and its relationship to the surrounding network. | All 82 route checks passed. Three edits were accepted. Review input fell from 88,592 to 80,040 tokens versus A15. Output grew from 5,920 to 9,011. Review cost **rose** from $0.2364 to $0.2502. Qualifying coverage fell from 111 to 110. Both the cost and coverage predictions failed. |

A15 and A17 change target selection and context together. Their difference cannot be attributed to the overview alone. The [review code](../streetops/focus.py) accepts at most three targets in one optional call. It checks the bounding box, local support, connection, area, coloring and validity of the resulting plan. Both research modes propose additions. A missing building island inside a large polygon often survives because no existing road side correctly bounds it. All accepted geometry still passes through rendering, bank alignment, frontage inspection, through-street checks and final surface processing.

## Development and selection

| First draft | F1 | Missed | Extra | Exact IoU | ≥90% of 125 | <10% | Routes / 82 | Hits / 262 | USD for 10 | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A08 | 97.147% | 4.164% | 1.445% | 92.450% | 110 | 4 | 82 | 1 | 1.846 | 126.1 s |
| A13 | 97.289% | 4.164% | 1.155% | 92.742% | 110 | 4 | 82 | 0 | 1.846 | 126.6 s |
| A14 | 97.382% | 3.983% | 1.154% | 92.915% | 110 | 3 | 82 | 0 | 1.846 | 128.1 s |
| A15 | 97.540% | 3.669% | 1.172% | 93.161% | 111 | 2 | 82 | 0 | 2.082 | 139.9 s |
| A16 | 97.579% | 3.508% | 1.236% | 93.191% | 111 | 2 | 77 | 0 | 1.703 | 109.7 s |
| A17 | 97.717% | 3.329% | 1.167% | 93.497% | 110 | 2 | 82 | 0 | 2.096 | 142.9 s |

Nine street sheets contribute equally to quality rates. One empty control contributes to false alarms and resource use. Every arm kept it empty. To qualify, a version had to increase mean F1, stay within 115% of estimated A08 first-run cost, and avoid a net loss on segment coverage, severe misses, route checks, building hits and the empty control. The top eligible F1 wins. Cost and then time break ties. A16 failed the route check. A17 won before any regression scoring. A14 was added as an explanatory control after selection, before the other results were opened.

Against A08, A17 improved six positive sheets, tied three and worsened none. The paired average rose by 0.570 percentage points (descriptive 95% interval +0.072 to +1.209). It cleared 791,715 missed pixels and removed 308,051 extra pixels. It added 30,128 extra pixels and zero missed pixels. One new overreach runs along a tinted strip by a building. Its use is uncertain. Zero hits on the fixed probes cannot establish safety.

## Previously evaluated regression sheets

| First draft | F1 | Missed | Extra | Exact IoU | ≥90% of 208 | <10% | Routes / 119 | Hits / 408 | USD for 14 | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A08 | 98.761% | 1.355% | 1.073% | 96.036% | 193 | 8 | 118 | 3 | 2.619 | 123.3 s |
| A14 | 98.775% | 1.355% | 1.044% | 96.082% | 193 | 8 | 118 | 3 | 2.619 | 125.0 s |
| A17 | 99.080% | 0.780% | 1.044% | 96.647% | 194 | 8 | 118 | 3 | 2.862 | 135.3 s |

- A17 improved four sheets over A08 and tied ten. The mean difference was +0.319 points (descriptive 95% interval +0.001 to +0.940). A single already partially covered street rose from 72.8% to 97.9% and accounted for 95.5% of that mean improvement. Removing the largest contributor leaves +0.016 points on the other thirteen. Added 3% and 5% border exclusions reduce the measured advantage to +0.221 and +0.097 points. The primary score uses neither crop.
- A17 removed 508,301 missed and 63,928 extra pixels. It introduced zero missed and 96 extra pixels. All three versions still covered the same three fixed building windows, along with 16 of 17 supplementary sites previously selected for difficult cases. Two prominent unresolved errors are an entire triangular block and a long strip along a square. Neither set of windows is an exhaustive building survey.
- All 11 visual calls cost $0.242394 together. Of 23 targets, 21 received no proposed edit, one was rejected and one was accepted. An A17 run took 12.0 seconds longer per sheet than A08 on average. The first-run cost grew by 9.25%.

### What did review actually have a chance to fix?

After scoring, we intersected A14's exclusive missed pixels with A17's actual high-resolution windows. Proximity uses the same 61 × 61 cells around a target on the 4-pixel review grid as the local validation code. An overlap indicates an opportunity. A proposal can extend from a nearby target into another street.

| Regression subset | Streets | Touched a raw window | Near a target | Improved | Reached 90% |
|---|---:|---:|---:|---:|---:|
| Coverage below 90% | 15 | 9 | 4 | 1 | 1 |
| Of those, below 10% | 8 | 6 | 3 | 0 | 0 |

Seven of the eight severe misses are on one dense sheet. Of the eight, two had no overlap with any raw window, three were in a window away from the requested location, and three intersected a target neighborhood yet got no proposed edit. The trace establishes these outcomes. It does not reveal model attention or settle whether every narrow access should count as a street. A useful future test would measure proposal recall on independent short streets and interior building islands before paying for more visual reviews.

### Previous candidate A12

A separate retrospective comparison uses [the same recorded A12 masks](reports/sol-a10-a12.json). On these fourteen sheets, A17 beat A12 on eight, tied one and lost on five. Average F1 rose from 98.565% to 99.080% (+0.514 points, paired interval −0.164 to +1.394). Seven segments newly met 90%, while two fell below it. Severe misses increased from seven to eight and fixed building hits went from zero to three. A17 cost 17.04% more and took 23.9 seconds longer per sheet. The two new severe misses and all three additional building hits already existed in the A08 draft. The additional review left them unresolved. On the same 17 historically difficult windows, the hit count increased from one to sixteen. This selected set overrepresents known errors.

## Checks beyond the project reference

- **Two historical human annotations.** The masks were identical between A08 and A17. Full-image F1 was 98.824% for each. Removing 3% on all sides gives 99.836%. No terminal metadata was available. A08 cost $0.318 for both, averaging 98.3 s per sheet. A17 cost $0.340 and averaged 107.2 s.
- **Five scans without full references.** Raw-image probes were fixed before inference. Both versions passed 44/45 routes with zero hits on 158 building windows and 16 water windows. One route appears to end beyond an ink boundary. We retained its failure. No full-mask F1 can be computed. The two sets of masks were identical. First-run estimates were $0.785 and 94.7 s versus $0.870 and 106.3 s.
- These seven sheets do not establish generalization. Their historical exposure is uncertain. The single larger project sheet went through an offline 16-tile routing smoke test only and is excluded from all quality results.

## Reproduction and accounting

All arms use `gpt-6.2-sol` with medium effort, the evidence street policy, untrimmed base tiles and the same surface settings. The experiment freezes one draft per configuration. It reuses only matching source-bound calls, with identical survey records, ordered views and position headers. The reference and scoring artifacts are confined to offline evaluation. The [exit-aware grader](../scripts/grade_exits.py) matches on the native grid at 15 px before waiving documented terminal extensions. Miss and extra divide by reference and predicted area respectively. Exact IoU uses the same valid region. Segment coverage excludes shared junction pixels. [Route checks](../scripts/check_interiors.py) require both 90% core coverage and connectivity between gates. Building and water hits require at least 10% window coverage. Reuse the 119 routes validated against the earlier reference, with the four earlier exclusions unchanged.

A pairwise bootstrap resamples sheets 20,000 times with seed 13417. It captures neither model sampling variability nor dependencies between maps of the same city. Development selection raises optimism. The fourteen regression sheets have been scored in earlier rounds. GT v1 is a project-approved set of model-assisted labels. Results are separate across the four groups.

New usage was **$3.427730 across 59 calls**. It includes $1.489122 for ten new A16 drawings, $0.236384 for A15, $0.598882 for A17 review across all groups and $1.103342 for seven new A08 controls, including a survey repair. No charges remain unresolved. A13 and A14 required no fresh inference. First-run estimates include original costs for steps reused by the experiment. For a shared complete draft we add measured guard durations to parent time. For A16 we substitute measured parent time through survey validation, then count the new drawing and subsequent work. Two file restoration stalls occurred before survey completion. Raw elapsed times are retained locally.

The [anonymous report](reports/sol-a13-a17.json) includes version fingerprints, decision digests, paired rows, the frozen selection rule and the retrospective routing audit. From the agent directory, run the following with Python 3.12 and pinned dependencies.

```sh
uv run --frozen python scripts/verify_versions.py
uv run --frozen python -m pytest -q tests/test_iterations.py
```

The public tests reconstruct the numerical comparisons. Pixel-level verification requires the private scans, labels, renderings and probe coordinates. The local bundle includes separate offline checks. No map data, annotations or call transcripts are published with this study.
