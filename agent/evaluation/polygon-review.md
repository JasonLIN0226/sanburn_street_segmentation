# Which mistakes can a local polygon review correct?

**Keep A22 opt-in.** It passed four more development route checks than A12 and reduced hits on difficult building windows from seven to two. On the 14 regression sheets, no route, segment or building check changed from A12. A14 matched more of the street surface there but covered three fixed building windows. The initial polygon proposal is the next constraint to test.

[Paired evidence](reports/sol-a18-a22.json) · [Operations](../docs/operations.md#切换-a18-至-a22) · [Previous study](network-review.md)

## Ten development sheets

| Version | Inner F1 | IoU | Miss | Excess | Segments ≥90% | Severe | Links | Fixed hits | Supplemental hits | Calls | USD total | Mean s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A12 | 97.7602% | 93.4865% | 3.1276% | 1.2829% | 111/125 | 2 | 78/82 | 0/262 | 7/13 | 27 | 1.7623 | 109.34 |
| A14 | 98.2971% | 94.9273% | 2.4323% | 0.9419% | 112/125 | 3 | 82/82 | 0/262 | 2/13 | 20 | 1.8457 | 128.06 |
| A17 | 98.5237% | 95.3505% | 1.9720% | 0.9572% | 112/125 | 2 | 82/82 | 0/262 | 2/13 | 29 | 2.0958 | 142.89 |
| A18 | 97.7967% | 93.5898% | 3.1287% | 1.2076% | 111/125 | 2 | 78/82 | 0/262 | 5/13 | 27 | 1.7623 | 113.68 |
| A19 | 97.8009% | 93.5906% | 3.1307% | 1.1971% | 111/125 | 2 | 79/82 | 0/262 | 2/13 | 27 | 1.7623 | 117.41 |
| A20 | 97.8020% | 93.6045% | 3.1287% | 1.1970% | 111/125 | 2 | 79/82 | 0/262 | 2/13 | 32 | 1.7974 | 116.78 |
| A21 | 98.0166% | 94.0203% | 2.7223% | 1.1956% | 111/125 | 2 | 82/82 | 0/262 | 2/13 | 32 | 1.8209 | 115.85 |
| A22 | 98.0213% | 94.0309% | 2.7158% | 1.1928% | 111/125 | 2 | 82/82 | 0/262 | 2/13 | 29 | 1.7879 | 114.50 |

Nine nonempty comparisons contributed to mean area scores. The blank sheet had no false alarm in any arm. A22 improved paired F1 on five sheets and tied on four. Its mean change over A12 was +0.2611 percentage points, with a descriptive 95% paired interval from +0.0124 to +0.6919. One sheet accounted for about 82% of the summed gain. Compared with A14, A22 was ahead on three and behind on six.

A22 checked 14 ambiguous proposals, voted in favor of 11 and vetoed one of those on geometric grounds. The polygon tool executed five additions and seven removals, including unambiguous geometry. A separate frontage check made 14 adjustments. One operation can affect several checks.

## Fourteen regression sheets after selection

| Version | Inner F1 | IoU | Miss | Excess | Segments ≥90% | Severe | Links | Fixed hits | Supplemental hits | Calls | USD total | Mean s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A12 | 98.6952% | 96.1290% | 0.9692% | 1.5966% | 189/208 | 7 | 118/119 | 0/408 | 1/17 | 37 | 2.4450 | 111.42 |
| A14 | 98.9511% | 96.5836% | 1.0102% | 1.0518% | 193/208 | 8 | 118/119 | 3/408 | 16/17 | 30 | 2.6193 | 124.99 |
| A17 | 99.1798% | 97.0208% | 0.5721% | 1.0518% | 194/208 | 8 | 118/119 | 3/408 | 16/17 | 41 | 2.8617 | 135.30 |
| A19 | 98.6958% | 96.1280% | 0.9695% | 1.5952% | 189/208 | 7 | 118/119 | 0/408 | 1/17 | 37 | 2.4450 | 117.70 |
| A22 | 98.6960% | 96.1339% | 0.9692% | 1.5950% | 189/208 | 7 | 118/119 | 0/408 | 1/17 | 43 | 2.4837 | 119.25 |

Compared with A12, three masks changed and 11 were identical. Measured F1 moved by **+0.0008 percentage points**. The 95% paired interval runs from 0 to +0.0016 points. A22 used seven new review calls on this group, with no executed polygon addition, two removals and three frontage adjustments. The gain over A19 was +0.0002 points. The change has little practical value at this sample size.

Compared with A14, A22 improved F1 on six sheets, fell on seven and tied on one. The mean was −0.2550 points with a paired interval from −1.2663 to +0.6849. Three segments gained qualifying status while seven lost it. Severe misses improved twice and regressed once. A22 avoided three fixed building hits. Among the supplemental windows 16 hits cleared and one appeared. A12 already had this building advantage. A22's later review cannot take credit for it.

A strict interior check with a 5% counting margin leaves the conclusion intact. F1 was 98.8557% for A12, 99.1858% for A14 and 98.8566% for A22. Both methods use the same native distance match. The main score weights the margin continuously.

## External comparisons

| Reference type | Version | Inner F1 | Checked routes | Building hits | USD total | Mean s |
|---|---|---:|---:|---:|---:|---:|
| 2 older manual masks | A12 | 98.8209% | — | — | 0.2798 | 99.85 |
| 2 older manual masks | A14 | 99.4921% | — | — | 0.3182 | 104.93 |
| 2 older manual masks | A19 | 98.8209% | — | — | 0.2798 | 101.99 |
| 2 older manual masks | A22 | 98.8209% | — | — | 0.2846 | 107.38 |
| 5 previous probe sets | A12 | — | 43/45 | 0/158 | 0.7278 | 110.39 |
| 5 previous probe sets | A14 | — | 44/45 | 0/158 | 0.7852 | 98.37 |
| 5 previous probe sets | A19 | — | 43/45 | 0/158 | 0.7278 | 112.31 |
| 5 previous probe sets | A22 | — | 43/45 | 0/158 | 0.7278 | 112.86 |
| 3 fresh scans | A12 | — | 27/29 | 0/108 | 0.6153 | 142.04 |
| 3 fresh scans | A14 | — | 27/29 | 0/108 | 0.6205 | 149.53 |
| 3 fresh scans | A19 | — | 27/29 | 0/108 | 0.6153 | 144.54 |
| 3 fresh scans | A22 | — | 27/29 | 0/108 | 0.6100 | 146.84 |

On the two historical manual references A12 and A22 produced identical masks. On five previous probe sets, A22 changed one mask. A new strip beside a waterfront building falls outside the route checks and needs human review. A second proposed strip exceeded the area allowance. All 16 water windows stayed clear. One failed route endpoint crosses a drawn wall, another is near a fence. The frozen scores remain unchanged.

All three fresh A22 masks matched A12 exactly. A19 cut four small holes on one scan. A22 rejected those four removals, including letter-shaped marks. Two failed route probes traverse a single water crossing. The connection still failed with a fourfold wider search band and unchanged gates. The image does not settle whether a road deck crosses there. These checks cannot establish two independent omissions or full-image accuracy.

## Where the remaining errors originate

These post-hoc diagnostics use the frozen outputs. The agent never saw them.

- **Candidate coverage.** Intersect remaining tolerant omissions on each under-covered segment with the union of polygon additions proposed by the new step, including votes to keep the draft and rejected edits. Exclude earlier focus, frontage and passage checks. On development, 14 of 14 under-covered segments had zero weighted overlap. A14 already passed six of those segments. On regression, 16 of 19 had zero overlap and A14 passed seven of the 19. Only 3.73% of the remaining weighted omission area on regression lay inside a proposed addition. Another vote on the same candidates would leave most of the missing area out of reach.
- **Initial geometry.** The pre-render inventories matched between A12 and A22 on all 34 scans. Among native pixels painted and accepted in A14 but absent and counted as misses in A22, A12 already missed all 748,089 development pixels and all 996,708 regression pixels. Rasterizing the model polygons before snapping or exclusion already left out more than 99% of each set. Of the regression pixels absent from the A14 surface and counted as excess in A22, the initial A22 polygons contained 1,682,371 of 1,687,750. This diagnostic uses directly changed pixels before edge weighting. It excludes neighbors whose distance-match status changed while their mask value stayed the same.
- **Interpretation.** A12 and A14 use different evidence encodings and initial traces. This study cannot identify which prompt, crop or sampling decision caused a particular difference. A next test could compare alternative outlines bounded by the same street-facing walls at a junction. Hold model and review budget fixed. Track proposal coverage separately from vote quality before evaluating the final masks on new labels.

## Cost and latency

| Workflow | Mean USD per sheet | Mean s | Total calls | Estimated USD for 34 |
|---|---:|---:|---:|---:|
| A12 | 0.17148 | 112.68 | 91 | 5.830240 |
| A14 | 0.18202 | 122.96 | 71 | 6.188816 |
| A19 | 0.17148 | 118.27 | 91 | 5.830240 |
| A22 | 0.17335 | 118.65 | 99 | 5.894002 |

These are first-run estimates across the common 34 scans. Across 197 sheet and version records, 45 new requests added **USD 2.251392** to the experiment ledger. This includes new comparator calls. The remaining steps came from validated receipts or local geometry. A22 saved some early pigment-only checks but added a targeted vote on other sheets. No unresolved charge remains. A cache mismatch was caught before a request, and a missing offline cap stopped a comparator before job creation. The harness recovered both without a billed retry or a second successful draft.

In each group's **origin** records, **lost** and **spill** give the changed sets, **a12_same** counts agreement with A12 on the error and the **pre** and **cut** fields count painted pixels before and after subtracting unrefined exclusions. The **residual** field intersects A22 errors with signed proposals under the continuous weight. **vs_a22** stores A22 minus the named comparator. A flip up means a false flag changed to true, so upward building and severe flags are regressions.

## What the agent sees

The five checkpoints retain A12's compact atlas, input overlap trimming, source-based redraw and local street checks. After rasterization, A14's frontage and passage checks compare the mask with the printed map. Both the fitted exclusion outline and the surface before exclusion are available in memory. This lets the agent ask whether an apparent street break came from its own cut.

1. **Propose.** A short unfilled seam needs two agreeing ends and contact with the existing street. A narrow extension needs a nearby printed wall. An ambiguous crossing needs a supported street on both sides or a supported approach to an opening. A removal starts at a closed, tinted footprint that overlaps the road. Fitting an entire enclosure in A22 requires four observed sides.
2. **Inspect.** One optional `decide_polygons` call receives up to six candidate pairs, each with an original crop and a registered change preview. It returns a target ID, a verdict and a visible fact. The response cannot supply vertices. The checks consider open intersections, walls, text, street symbols and elevated decks. A missing ID, duplicate ID or mismatched operation cancels the vote batch. No candidates means no model vote.
3. **Apply.** Work on a copy of the native mask. Add first, then subtract. Enforce the area, exclusion, bridge and local connectivity checks. Only an approved crossing or approach can waive its own single blocking exclusion. The tool records a rejected operation without changing pixels. The cumulative bound of 10% of incoming foreground and 16 operations applies to this polygon step. Earlier tracing and frontage edits have separate logic. Final surface processing can still move pixels.
4. **Review.** Keep the proposed shape, verdict, outcome and changed pixel count separate. A human approves a specific exported revision. The new pass runs inside the initial compact route. The operator-triggered review remains a separate action.

See [agent orchestration](../streetops/agent.py), [proposal and vote logic](../streetops/adjudicate.py), [polygon operations](../streetops/stencil.py), [wall support](../streetops/frontage.py) and [settings and rollback](../docs/operations.md#切换-a18-至-a22). Geometry runs in OpenCV and NumPy. The same Pydantic tool contract, local ledger, job store and revision system cover inference and review.

## What changed after each result

| Step | Failure on the preceding version | Hypothesis and test | Development result |
|---|---|---|---|
| A18 | A12 left building and continuity errors. A14 used a different draft. | Put A14's post-render checks on the same A12 evidence. | Two fewer hits in the supplemental set. No new through link. |
| A19 | Long wall searches missed small footprints and short seams. | Use the two cap edges as join anchors and subtract enclosed cells in native coordinates. | One more link and three fewer supplemental hits. Printed digits and round symbols could become holes. |
| A20 | A colored outline could denote a street feature. | Ask the model to judge the exact local proposals with both views. | Polygon removals fell from 16 to 6. Link count stayed at 79. The visual check alone missed the proposed link target. |
| A21 | A narrow side connection could conceal a blocked core. A remote bridge could veto an unrelated frontage. | Check opposite sides of cuts, inspect the lateral mouth and separate local frontage from elevated spans. | Recovered three checks. One approach accounted for two of them. Some outlines still followed ink inside buildings. |
| A22 | Earlier pigment checks duplicated later visual work. Incomplete walls produced ragged corrections. | Defer pigment-only review, refit four-sided enclosures before voting and fill bounded omissions beside a supported bank. | Three fewer first-run model calls than A21. All 82 route checks held. Two severe street misses remained. |

## Evaluation contract

- The ten development sheets include a blank control. Each round records an issue, hypothesis, expected result, implementation hash and score, in that order. The following round starts after its predecessor is scored. One development selection is frozen before additional predictions. A12 is the matched baseline. A14 provides a historical alternative. A19 is the additional control with no extra model stage. A17 supplies context on previously processed scans.
- Development eligibility is measured against A12. No new fixed building hit, no increase in supplemental hits, severe misses or blank alarms, no decline in passing links or qualifying segments. Cost must stay within 115% and time within 120%. At least one of inner F1 and mean segment coverage must improve, and neither may drop by more than 0.001. Order eligible candidates by passing links, fewer severe misses, qualifying segments, mean segment coverage, F1, lower cost, time and earlier checkpoint. This rule selects within the five new versions. It never promotes a default.
- The 14 regression sheets and seven external historical sheets were used in earlier work. They are regression evidence. Three additional scans were drawn from two other archive collections with seed 1822, in the first compatible positions. Routes and building windows were marked from the raw scans before any prediction for them. The independent scans have sparse checks only. A separate 16-tile scan took the staged path using a mock provider, with no accuracy or billing claim.
- The model sees source images, its own source-derived evidence, tool instructions and proposed edits. There is no route from truth, test probes or score outputs to the model. The evaluator checks receipt, source and mask identities before opening scores. Release requires all specified predictions and zero unresolved charges. The inference code uses no sheet names or case-specific corrections.
- Match at native resolution with 15 px tolerance on the full image. For GT v1, waive only pre-recorded reference exits. Weight each pixel by the distance to the nearest page side normalized by 5% of that dimension, capped at 1. This keeps continuous support through the margin. Report equal-weight means across nonempty sheets. Omission uses reference area, excess uses predicted area, F1 uses their complementary rates, IoU uses the direct weighted intersection and union. Keep unweighted and fixed-margin sensitivity checks in the evidence. GT v1 is a user-accepted model-assisted reference and can contain errors. The two older human masks use a separate convention.
- Segment coverage uses exclusively owned reference pixels, keeping shared intersections in the area score. A segment passes at 90% or above. Below 10% is a severe miss. A checked route needs 90% core coverage and a connected path between both gates. A building or water window counts as a hit at 10% coverage. Supplemental building checks were mined from historical conflicts. They cannot estimate the population error rate.
- For uncertainty, resample whole paired sheets 20,000 times with seed 1822, reporting the 2.5th and 97.5th percentiles for groups of at least five paired observations. Related sheets can make intervals too narrow. Selection on development data makes those intervals descriptive. The study uses one accepted trajectory per arm and input. It does not estimate sampling variation from repeated generations.
- All new work uses the same Sol model and medium effort. Reuse requires the same source, operator, step and full input signature. A matching step contributes its original usage and measured time to the first-run estimate. Reused work incurs no new model charge. New visual votes are counted only when the inputs change. The three new A12 traces start from raw scans. A14 shares only their identical survey. The other new arms reuse verified shared steps and run their own geometry and review. Times are serial component estimates under variable machine and service load. Do not treat them as a controlled latency benchmark.

## Reproduce the checks

From `agent/` in the branch, use the locked environment.

```sh
uv sync --frozen --python 3.12
uv run --frozen python scripts/verify_versions.py
uv run --frozen python -m pytest -q tests/test_polygon_study.py tests/test_polygon_pipeline.py tests/test_score_interior.py tests/test_stencil.py tests/test_adjudicate.py
uv run --frozen python -m scripts.score_interior --help
```

[Anonymous paired evidence](reports/sol-a18-a22.json) stores a field list for each group. Zip those field names with the numeric array for each arm in the same case. The tests reconstruct rates, thresholds, matched deltas, percentile intervals, selection and charged totals. The version registry binds each checkpoint to its commit and workflow hash. Recomputing individual raster matches requires the private scans, predictions and reference layers. The private viewer and verification script stay outside this repository.
