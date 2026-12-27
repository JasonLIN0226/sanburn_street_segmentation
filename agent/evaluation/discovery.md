# Can the tool find an omitted street and draw the whole missing part?

**Keep all five experiments optional.** A27 improved proposal reach from 20.32% to 51.32% on development. On 14 historical regression sheets it reached 31.5350% compared with A17’s 31.5346%. The preselected A25 reached 39.07%. A17, A25 and A27 each passed 194 of 208 street segments and 118 of 119 routes. All three still almost entirely missed eight streets. Three additional scans produced identical masks across all five evaluated routes.

[Anonymous measurements](reports/sol-a23-a27.json) · [Geometric discovery](../streetops/discovery.py) · [Candidate scoring](../scripts/proposal_coverage.py) · [Protocol tests](../tests/test_discovery_study.py) · [Running the options](../docs/operations.md#切换-a23-至-a27)

## Where A17 earned its score

The earlier [A17](network-review.md) and [A22](polygon-review.md) take different paths to a first draft. On the 14 historical regression sheets the interior F1 gap was 0.484 percentage points. **0.255 points were already present between A14 and A22.** That contrast includes changes in drawing and context. A further **0.229 points came from A17 over A14**. Their survey and drawing request signatures matched within all 31 historical pairs with both runs.

A17 locates unexplained portions of the provisional plan. It shares one network preview and uses deduplicated original crops to check openings, far ends, bank lines and crossings. Eleven calls inspected 23 locations. The original 99.08% A17 result used the earlier reference score. Here A17 scores 99.18% when regraded with the same interior weighting as the later versions. Their windows touched 66.52% of A14's weighted misses. Two returned rings reached 31.53%. One was used. A visible frontage, a junction return and repeated width markings supported a continuation with the other bank partly outside the sheet. Coverage of that street rose from 79.45% to 99.27%. **Thirteen of 14 masks were identical.** Remove the largest gain and the mean improvement over A14 is zero. Excluding the outer 5% on every edge reduces that mean gain to 0.084 points.

That observation supports testing full-network context and local evidence together. It does not isolate a prompt, view or sampling effect. The A17 masks also inherited building overlap. A high area score can hide a dangerous local error.

## Five sequential tests

The first hypothesis came from the previous study. We recorded every subsequent change after the preceding development scores. We pinned one source snapshot per round. All five use the same Sol medium model, evidence memory, uncropped overlapping tiles, printed-edge policy, transport and surface pass. No inference policy branches on a map, city, reference, probe or test outcome.

| Version | Prior failure and change | Development result |
|---|---|---|
| A23 | Through streets with two known ends leave single-ended omissions. Extend fixed road ends and consider unused parallel banks. | 11 rings. Only 7.04% of proposed area directly hit a miss. Parallel parcel boundaries often look like road sides. Nothing passed the automatic gate. |
| A24 | Straight strips miss curves. Reuse A17 and follow unclaimed space next to the network between printed boundaries. | 59 rings. More regions touched, no additional weak street covered by half. All changes came from A17. |
| A25 | An open shape needs semantic context. Give the model one shared network view and up to four original windows after A14. Ask for whole polygons or abstention. | One nearly complete recovery and one more passing segment than A17. No building cuts. Cost and time both rose. |
| A26 | Tiny last vertices and a ray stopping at the first off-page bank truncate many roads. Look back along both approaches. Intersect the full strip with the actual page. Reuse A17. | Five weak streets covered by half, up from two. No extra automatic join. The final masks equal A17 on all ten. |
| A27 | Candidate generation and permission to apply are separate decisions. Add closed printed wall cells. Compare the source and the proposed pixel change by ID in one optional call. | Seven arbitration calls. Two additional extensions and six cuts. One less hit on difficult building windows. Neither added extension reached an additional miss inside the strict core. |

The [arbiter](../streetops/adjudicate.py) can accept or decline an existing footprint. It cannot move a vertex. The [write path](../streetops/stencil.py) checks geometry, area, attachment, exclusions, deck protection and connectivity. Unselected and rejected proposals remain in the event log. The private experiment viewer exposes them for inspection. The experiment did not implement an automatic per-proposal reviewer queue. Human approval is still required for release.

## Ten development sheets

| Draft | F1 | Miss | Extra | IoU | ≥90% | <10% | Routes | Buildings ↓ | Hard ↓ | USD/sheet | Mean s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A12 | 97.760% | 3.13% | 1.28% | 93.49% | 111/125 | 2 | 78/82 | 0/262 | 7/13 | 0.1762 | 109.3 |
| A14 | 98.297% | 2.43% | 0.94% | 94.93% | 112/125 | 3 | 82/82 | 0/262 | 2/13 | 0.1846 | 128.1 |
| A17 | 98.524% | 1.97% | 0.96% | 95.35% | 112/125 | 2 | 82/82 | 0/262 | 2/13 | 0.2096 | 142.9 |
| A22 | 98.021% | 2.72% | 1.19% | 94.03% | 111/125 | 2 | 82/82 | 0/262 | 2/13 | 0.1788 | 114.5 |
| A23 | 98.297% | 2.43% | 0.94% | 94.93% | 112/125 | 3 | 82/82 | 0/262 | 2/13 | 0.1846 | 128.7 |
| A24 | 98.524% | 1.97% | 0.96% | 95.35% | 112/125 | 2 | 82/82 | 0/262 | 2/13 | 0.2096 | 143.4 |
| A25 | 98.518% | 1.98% | 0.96% | 95.36% | 113/125 | 2 | 82/82 | 0/262 | 2/13 | 0.2242 | 160.4 |
| A26 | 98.524% | 1.97% | 0.96% | 95.35% | 112/125 | 2 | 82/82 | 0/262 | 2/13 | 0.2096 | 143.6 |
| A27 | 98.554% | 1.93% | 0.94% | 95.41% | 112/125 | 2 | 82/82 | 0/262 | 1/13 | 0.2156 | 148.2 |

| Draft | Used/submitted | Reach | Precision | Used reach | Half | Near-full | Core reach | Cuts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A17 | 3/3 | 20.32% | 79.39% | 20.32% | 2/13 | 0/13 | 15.43% | 0 |
| A23 | 0/11 | 2.72% | 7.04% | 0.00% | 0/13 | 0/13 | 2.63% | 0 |
| A24 | 3/59 | 23.05% | 7.24% | 20.32% | 2/13 | 0/13 | 16.48% | 0 |
| A25 | 4/7 | 20.18% | 62.37% | 20.18% | 1/13 | 1/13 | 11.86% | 0 |
| A26 | 3/12 | 51.32% | 76.43% | 20.32% | 5/13 | 2/13 | 45.91% | 0 |
| A27 | 5/12 | 51.32% | 76.43% | 22.46% | 5/13 | 2/13 | 45.91% | 6 |

The ten sheets include nine nonempty maps and one separately checked blank. A17 and A27 reached 15.43% and 45.91% of misses after excluding the outer 5%. **None of the extra 312,347 missed pixels reached by A27 in this core were inside its extra accepted additions.** The core F1 change was +0.011 points. Six of 13 original weak streets never intersected an A27 candidate. Two had near-full proposals. Neither passed the 90% final coverage check. In one declined option a long continuation follows the printed street but ends inside a wall. In that proposal 92.54% of the weighted new area hits an A14 miss and 3.21% sits beyond the reference tolerance. Rechecking the same nine geometric extensions reproduced every vertex. In this case the maximum three-section mean of the interior tint signal over the 296 sections before the stop was 6.67%. The stop condition requires more than 22%. A corner on one side can occupy little of the sampled width. A single yes/no vote loses the supported portion too. Four of seven declined extensions had no interior tint signal at all. Changing a color threshold alone cannot resolve the semantic ambiguity of those proposals. A possible next experiment is to propose a shorter alternative ending at the first verified obstruction, with a fixed proposal budget.

## Selection before validation

Against A14, require no newly affected fixed building, no net loss on difficult hits, connections, severe omissions or blanks, at most one fewer passing street, higher F1, cost ≤1.22× and time ≤1.30×. At least one ring must reach half the missed weight of a weak street. Rank eligible versions by fewer severe misses, more passing routes, more passing streets, F1, half-covered streets, proposal F1, lower cost, lower time, then earlier version.

**A25 was selected** with 113 passing streets versus 112 for A27. The extra passing street lies along a page boundary. On that sheet A25 and A17 have the same strict core F1. A25 also drew a printed alley missing from the reference. Another candidate follows a railway to a wharf. The model declined it where the reference includes street surface. These disagreements need independent adjudication. We kept the frozen rubric. A23 is the no-added-inference control. A secondary rule recorded before A25 scoring also keeps A27 in validation. We kept this ranking frozen. All 27 validation outputs per new arm were sealed before grading. The historical groups are regression data. Repeated work on them and possible overlap of locations across editions preclude an independent city-level generalization claim.

## Fourteen historical regression sheets

| Draft | F1 | Miss | Extra | IoU | ≥90% | <10% | Routes | Buildings ↓ | Hard ↓ | USD/sheet | Mean s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A12 | 98.695% | 0.97% | 1.60% | 96.13% | 189/208 | 7 | 118/119 | 0/408 | 1/17 | 0.1746 | 111.4 |
| A14 | 98.951% | 1.01% | 1.05% | 96.58% | 193/208 | 8 | 118/119 | 3/408 | 16/17 | 0.1871 | 125.0 |
| A17 | 99.180% | 0.57% | 1.05% | 97.02% | 194/208 | 8 | 118/119 | 3/408 | 16/17 | 0.2044 | 135.3 |
| A22 | 98.696% | 0.97% | 1.60% | 96.13% | 189/208 | 7 | 118/119 | 0/408 | 1/17 | 0.1774 | 119.2 |
| A25 | 99.184% | 0.56% | 1.06% | 97.03% | 194/208 | 8 | 118/119 | 2/408 | 13/17 | 0.2154 | 145.9 |
| A23 | 98.951% | 1.01% | 1.05% | 96.58% | 193/208 | 8 | 118/119 | 3/408 | 16/17 | 0.1871 | 125.7 |
| A27 | 99.180% | 0.57% | 1.05% | 97.02% | 194/208 | 8 | 118/119 | 3/408 | 16/17 | 0.2068 | 139.2 |

| Draft | Used/submitted | Reach | Precision | Used reach | Half | Near-full | Core reach | Cuts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A17 | 1/2 | 31.53% | 96.57% | 31.16% | 1/15 | 1/15 | 15.52% | 0 |
| A25 | 5/11 | 39.07% | 34.97% | 32.97% | 3/15 | 3/15 | 20.63% | 1 |
| A23 | 0/31 | 4.87% | 1.45% | 0.00% | 3/15 | 0/15 | 7.10% | 0 |
| A27 | 1/6 | 31.53% | 34.62% | 31.16% | 1/15 | 1/15 | 15.52% | 2 |

| vs A17 | Δ F1 points | Paired 95% interval | Higher / same / lower | Street pass | Route pass | New / cleared fixed hits | New / cleared hard hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| A25 | +0.0039 | [-0.0912, +0.0916] | 4 / 9 / 1 | +0 / −0 | +0 / −0 | +0 / −1 | +0 / −3 |
| A27 | +0.0003 | [+0.0000, +0.0010] | 2 / 12 / 0 | +0 / −0 | +0 / −0 | +0 / −0 | +0 / −0 |

**Where the extra proposals went.** A25 found two more near-full polygons than A17. They covered 94% and 97% of two missed lanes on the same sheet. The model withheld both because a stable entrance and a rear service opening were difficult to distinguish from public streets. Seven of the eight severe misses are on this sheet. The other severe omission is on a different sheet. A27 added four extensions to the two inherited A17 proposals and accepted none of the four. Two small cuts account for its entire F1 change. A connectivity check rejected another cut.

**Where A25 helped and hurt.** Removing street ink inside a triangular building coincided with one fewer fixed hit and three fewer hard hits. That sheet gained 0.426 F1 points. A short spur on another sheet had no overlap with the reference omissions. That sheet lost 0.452 points. A narrow opening and a width marking prompted the proposed spur. A human should adjudicate the disagreement before changing the policy. The fixed and difficult building windows may describe the same physical intrusion.

**Sensitivity and costs.** Removing the outer 5% reduces the A25 vs A17 F1 difference from +0.0039 to −0.0064 points. A25 reached 20.63% of core misses in proposals. Accepted polygons reached 14.96%, close to A17’s 14.97%. A27 matched A17 on both core reach and accepted core reach. The candidate advantage in development did not transfer. A25 cost 5.39% more per draft than A17 and took 7.87% longer. A27 cost 1.19% more and took 2.89% longer. There is no demonstrated advantage in cost per accepted delivery.

**Concentration.** Among 12 regression sheets with nonzero baseline miss weight, A25 proposed more useful area than A17 on three, less on one and the same amount on eight. Its pooled reach gain ranges from +2.00 to +11.96 points after leaving out any one sheet. Removing the strongest A27 gain reduces its regression reach advantage to zero. These checks are descriptive. They do not change which version was selected.

**Decision for a supervised pilot.** Keep A22 as a cost and building-safety comparator. It costs USD 0.1774 per sheet on this group, with zero fixed and one difficult building hit. It passes five fewer segments than A17 and its severe count is one lower. Under a fixed review budget, show A25’s withheld polygons to an independent reviewer in a shadow exercise. A27’s falling regression precision (96.57% to 34.62% versus A17) makes its unfiltered proposals a poor default work queue. Measure reviewer time on both edits and false alarms before changing any default.

## Checks outside the main reference set

| Cohort | Draft | F1 | Routes | Building hits | Nonstreet hits | USD/sheet | Mean s |
|---|---|---:|---:|---:|---:|---:|---:|
| Two older human masks | A12 | 98.821% | — | — | — | 0.1399 | 99.8 |
| Two older human masks | A14 | 99.492% | — | — | — | 0.1591 | 104.9 |
| Two older human masks | A17 | 99.492% | — | — | — | 0.1699 | 107.2 |
| Two older human masks | A22 | 98.821% | — | — | — | 0.1423 | 107.4 |
| Two older human masks | A25 | 99.492% | — | — | — | 0.1718 | 115.0 |
| Two older human masks | A23 | 99.492% | — | — | — | 0.1591 | 106.0 |
| Two older human masks | A27 | 99.492% | — | — | — | 0.1727 | 111.5 |
| Five prior sparse checks | A12 | — | 43/45 | 0/158 | 0/16 | 0.1456 | 110.4 |
| Five prior sparse checks | A14 | — | 44/45 | 0/158 | 0/16 | 0.1570 | 98.4 |
| Five prior sparse checks | A17 | — | 44/45 | 0/158 | 0/16 | 0.1740 | 106.3 |
| Five prior sparse checks | A22 | — | 43/45 | 0/158 | 0/16 | 0.1456 | 112.9 |
| Five prior sparse checks | A25 | — | 44/45 | 0/158 | 0/16 | 0.1832 | 118.6 |
| Five prior sparse checks | A23 | — | 44/45 | 0/158 | 0/16 | 0.1570 | 99.0 |
| Five prior sparse checks | A27 | — | 44/45 | 0/158 | 0/16 | 0.1740 | 107.8 |
| Three prior sparse checks | A12 | — | 27/29 | 0/108 | — | 0.2051 | 142.0 |
| Three prior sparse checks | A14 | — | 27/29 | 0/108 | — | 0.2068 | 149.5 |
| Three prior sparse checks | A17 | — | 27/29 | 0/108 | — | 0.2150 | 155.4 |
| Three prior sparse checks | A22 | — | 27/29 | 0/108 | — | 0.2033 | 146.8 |
| Three prior sparse checks | A25 | — | 27/29 | 0/108 | — | 0.2269 | 166.4 |
| Three prior sparse checks | A23 | — | 27/29 | 0/108 | — | 0.2068 | 150.2 |
| Three prior sparse checks | A27 | — | 27/29 | 0/108 | — | 0.2196 | 159.0 |
| Three newly sampled scans | A14 | — | 30/30 | 2/113 | — | 0.1702 | 126.1 |
| Three newly sampled scans | A17 | — | 30/30 | 2/113 | — | 0.1838 | 136.2 |
| Three newly sampled scans | A25 | — | 30/30 | 2/113 | — | 0.1901 | 140.4 |
| Three newly sampled scans | A23 | — | 30/30 | 2/113 | — | 0.1702 | 127.1 |
| Three newly sampled scans | A27 | — | 30/30 | 2/113 | — | 0.1838 | 137.5 |

Across these 13 sheets A14, A17, A23, A25 and A27 gave byte-identical masks within each sheet. The two older human masks have their own conventions. On the three new scans the frozen checks report 30/30 routes and 2/113 building windows painted for every version. A post-run visual audit of all 113 windows found one on uncolored open space and the other in a narrow colored frontage. Excluding only the clear annotation error yields 1/112 in an exploratory check. The published table retains the original counts. Window hits do not establish the number of affected buildings.

A separate reference audit is needed for rail corridors, public lanes versus service access, and what counts as a building projection. The next test should freeze those decisions before any predictions, use independent cities and measure human minutes per accepted map. This experiment cannot establish generalization or labor savings.

## How to read the numbers

- **Reach.** Freeze A14 per sheet. Count the union of valid submitted addition polygons intersecting its original, tolerance-adjusted, weighted missed pixels. Divide by total weighted misses across all sheets. Keep declined options in the candidate set. A window alone earns nothing. Malformed rings get no spatial credit. Used reach counts accepted additions only. Neither equals post-render recall.
- **Precision.** Divide the same hit mass by all proposed new ink outside A14, excluding waived areas and ignoring duplicates. Near-boundary ink that was already within tolerance still consumes proposal area. The report also gives the area outside reference tolerance, total proposal area divided by missing area, and final changes in missed and excess ink.
- **Completeness.** For streets below 90% coverage in A14, half and near-full count those with at least 50% or 90% of their missing area in **one** proposed ring. The denominator is the original missed portion. A near-full proposal can still be declined. The metric cannot certify a complete new street network.
- **Final mask.** At full resolution, match within 15 native pixels, apply the documented reference-only exit waivers, then ramp the weight from zero at the page edge to full weight at 5% of each dimension. F1, miss rate, excess rate and exact weighted IoU are per-map means over nonempty references. Blank false alarms are separate. Strict core sensitivity drops the outer 5% after matching. Segment coverage uses exclusive area. A severe miss is below 10%. Routes need 90% core coverage and gate-to-gate connectivity.
- **Buildings.** A hit covers at least 10% of an inspected window. Report difficult windows separately. These sparse checks cannot establish a sheet-wide building error rate. GT v1 is an approved model-assisted proxy. Older human masks have different conventions. Unlabelled scans support only local checks.
- **Uncertainty.** Intervals resample whole paired maps 20,000 times with seed 2327. No intervals below five pairs. They omit variation across fresh generations and reference uncertainty. They are descriptive for these cohorts.
- **Cost.** First-run estimates count original spend for identical shared steps, plus actual new work. Mean seconds combine measured parent stages and additional stages. Matching source, actor and full request signature allowed exact reuse. We generated new model outputs for changed requests without quality retries. The study added 57 metered generations, estimated at USD 1.759408. Hypothetical first-run costs of different arms must not be added to this ledger. Time excludes human sign-off and cannot serve as a production SLO.
- **Recovery.** A separate [offline drill](../docs/readiness.md) interrupted a disposable copy after the A27 vote. Four steps matched by request fingerprint were replayed at restart. Two attempts yielded one pending draft, five byte-identical files and zero new calls. It does not simulate an unacknowledged provider charge.

Public checks recompute the decision, cohort means, paired effects, coverage and spend from anonymous records. Geometry, source scans, raw replies and per-pixel verification remain in the private package.
