# StreetOps · Sanborn street segmentation

A visual agent turns a historical map scan into an editable street mask. It reads overlapping tiles, asks for close-ups when a junction is unclear and proposes street geometry. A local renderer fits the geometry to the printed edges. A reviewer checks the draft and signs off on the exact revision before export.

[Run the agent](agent/README.md) · [Version history](agent/CHANGELOG.md) · [Memory and cost](agent/evaluation/efficiency.md) · [Engineering choices](agent/docs/tech-stack.md) · [Original workflow on main](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/main)

![The offline review workspace with the Camden map and a junction flagged for inspection](agent/docs/workspace.png)

## Try it without an API key

This branch keeps StreetOps under [agent/](agent/). The original runner, UI and workflow remain in their original locations. Use Python 3.12 and uv.

```sh
git clone --branch agent/streetops https://github.com/JasonLIN0226/sanburn_street_segmentation.git
cd sanburn_street_segmentation/agent
uv sync --frozen --python 3.12
uv run --frozen python -m streetops.cli serve --demo
```

Open [the review workspace](http://127.0.0.1:18977). Choose **Camden, NJ · Sheet 16**, click **Locate**, then hold Space to see the original ink. **Reports → Street checks** shows A05. Archive keeps the earlier note comparison and the New York pilot. Live inference is off by default. On macOS, [Open StreetOps.command](agent/Open%20StreetOps.command) launches the offline demo.

## Handling interruptions and complex junctions

A28 shares a queue, provider cooldown and live capacity across workers on one machine. Tasks rotate across operators. Uncertain charges wait for reconciliation. Skipped optional reviews require acknowledgement. In a four-process drill with a simulated provider, 24 jobs produced 24 distinct drafts under a shared two-slot limit.

A29.4 can stop a proposed extension at a printed wall, protect narrow branches and check each junction entrance. A separate check trims overpaint only where continuous ink separates building color from street paper. A proposed end without independent evidence stays visible to the reviewer without entering the mask. This option is off by default. On three selected development scans, mean interior F1 moved from 98.020% to 98.868%. One recovered street drove the gain. Mean excess coverage also increased slightly. On 13 regression sheets with no skipped review, mean interior F1 moved from 99.184% to 99.197%. Difficult building windows with overlap dropped from 13 to 10 of 14. All three fixes came from two related scans already seen during development. Drafts with a skipped review are counted separately.

A29.4.1 keeps valid drafts when optional review is explicitly refused for insufficient quota. It handles a straight bank split into short segments as a single edge while preserving turns and marked exits. The patch reproduced all 37 archived A29.4 masks byte for byte. Open **Reports → Workspace** to check shared capacity, pending jobs and any skipped reviews.

[Enable local reconstruction](agent/docs/operations.md#启用局部重构) · [Fault drills and 37 archived scans](agent/evaluation/reliability.md) · [Aggregate results](agent/evaluation/reports/sol-a28-a29.json)

## Can the tool recover the full footprint of a missing street?

A17 checked the provisional street network against close-ups. One improved sheet explained the entire 0.229 percentage point interior F1 gain over A14 across 14 regression sheets. A25 lets the model trace closed footprints using both views. A27 keeps A17, follows each side of a road and asks the model to vote on proposed extensions and wall cuts by ID. Both routes check edits locally and require human sign-off.

| 14 regression sheets | Reach | Near-full | Interior F1 | Pass | Building hits | Hard hits | USD/sheet | s/sheet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A14 | — | — | 98.951% | 193/208 | 3/408 | 16/17 | 0.1871 | 125.0 |
| A17 | 31.53% | 1/15 | 99.180% | 194/208 | 3/408 | 16/17 | 0.2044 | 135.3 |
| A22 | — | — | 98.696% | 189/208 | 0/408 | 1/17 | 0.1774 | 119.2 |
| A23 | 4.87% | 0/15 | 98.951% | 193/208 | 3/408 | 16/17 | 0.1871 | 125.7 |
| A25 | 39.07% | 3/15 | 99.184% | 194/208 | 2/408 | 13/17 | 0.2154 | 145.9 |
| A27 | 31.53% | 1/15 | 99.180% | 194/208 | 3/408 | 16/17 | 0.2068 | 139.2 |

**Keep human review.** A27 increased development reach from 20.32% to 51.32% over A17. The improvement disappeared on regression. The preselected A25 found two more near-full candidates and declined both. One scan accounted for all of its improvements on sampled building overlap.

Reach counts the union of proposed additions over the same A14 missed area, including declined options. Near-full counts under-covered segments where one polygon covers at least 90% of the missing portion. Dashes indicate versions without reconstructed proposals. Building checks cover sampled windows only. Time and cost estimate a first draft from measured stages. All five versions remain opt-in.

[Five iterations and limitations](agent/evaluation/discovery.md) · [Anonymous measurements](agent/evaluation/reports/sol-a23-a27.json) · [Geometry tool](agent/streetops/discovery.py) · [Enable or roll back](agent/docs/operations.md#切换-a23-至-a27) · [Pilot readiness and recovery drill](agent/docs/readiness.md)

<details>
<summary>A18–A22 · Can the agent add missing streets and remove building overlap?</summary>

A22 pairs A12's compact atlas with A14's wall and passage checks. A local tool proposes native polygons. For ambiguous edits the model sees the original crop and the exact change preview, then votes on candidate IDs. The tool checks connectivity, elevated spans, exclusions and size before editing a copy of the mask.

| 14 regression scans | Interior F1 | Passing segments | Building hits | Estimated USD | Mean s |
|---|---:|---:|---:|---:|---:|
| A12 | 98.6952% | 189/208 | 0/408 | 2.4450 | 111.42 |
| A14 | 98.9511% | 193/208 | 3/408 | 2.6193 | 124.99 |
| A22 | 98.6960% | 189/208 | 0/408 | 2.4837 | 119.25 |

**A22 remains optional.** It recovered four development route checks over A12. The regression set showed no change in passing segments, routes or building probes. On 16 of 19 under-covered regression segments, no proposed addition reached the remaining missing area. Three new scans produced identical A12 and A22 masks. These scans have sparse checks only. Cost and latency are first-run estimates assembled from measured stages.

[Five decisions and error analysis](agent/evaluation/polygon-review.md) · [Anonymous paired evidence](agent/evaluation/reports/sol-a18-a22.json) · [Polygon tool](agent/streetops/stencil.py) · [Enable or roll back](agent/docs/operations.md#切换-a18-至-a22)

</details>

<details>
<summary>A13–A17 · Which street errors did the earlier iterations fix?</summary>

**For supervised batches using A08, try A14 first.** It narrows an overdrawn mask at a printed façade and can recover a through street with two verified openings. These checks add no model calls. A17 had the highest eligible development score. It used the draft road network to review unresolved locations.

| 14 previously evaluated sheets | F1 at 15 px | Missed | Extra | Segments ≥90% | USD for 14 | Mean time |
|---|---:|---:|---:|---:|---:|---:|
| A08 · Coordinate memory | 98.76% | 1.36% | 1.07% | 193/208 | 2.619 | 123.3 s |
| A14 · Local geometry | 98.78% | 1.36% | 1.04% | 193/208 | 2.619 | 125.0 s |
| A17 · Contextual review | 99.08% | 0.78% | 1.04% | 194/208 | 2.862 | 135.3 s |

One extension near a sheet boundary accounted for **95.5%** of A17’s mean F1 gain over A08. All three still missed eight segments almost entirely and covered the same three of 408 fixed building windows. On seven more scans outside the project reference set, A08 and A17 produced identical masks. Compared with the previous A12 candidate, A17 cost 17.04% more on the regression set and had three additional building hits. The default stays unchanged.

The first ten sheets served as development data. Costs and times above are first-run estimates, including reused stages. The reference consists of approved model-assisted masks. [Five hypotheses, measurements and failure analysis](agent/evaluation/network-review.md) · [Anonymous paired evidence](agent/evaluation/reports/sol-a13-a17.json) · [Settings and rollback](agent/docs/operations.md#切换-a13-至-a17)

</details>

<details>
<summary>A10–A12 · When does a second look pay off?</summary>

On 14 held-out maps, **A11 reduced estimated first-run cost by 8.85% and time by 11.83%** against A08. It also selected more non-street area. A12 reviewed five maps and changed none. Keep A08 as the quality baseline. A11 is an option for teams that can check the draft before export. The default workflow is unchanged.

| First draft | F1 at 15 px | Missed | Extra | Segments ≥90% | USD for 14 | Mean time |
|---|---:|---:|---:|---:|---:|---:|
| A08 · Coordinate memory | 98.76% | 1.36% | 1.07% | 193/208 | 2.619 | 123.3 s |
| A10 · Geometric checks | 98.76% | 1.36% | 1.07% | 193/208 | 2.819 | 135.4 s |
| A11 · Overview and compact drawing | 98.57% | 1.15% | 1.67% | 189/208 | 2.387 | 108.7 s |
| A12 · Targeted visual review | 98.57% | 1.15% | 1.67% | 189/208 | 2.445 | 111.4 s |

The original ten maps were used for development. The candidate and scoring rules were fixed before opening the holdout scores. All four workflows used the same per-map survey. Shared work is counted once per workflow. The reference is a project-approved set of model-assisted masks. One additional large map was used only to check routing.

[Study and limitations](agent/evaluation/targeted-review.md) · [Anonymous paired results](agent/evaluation/reports/sol-a10-a12.json) · [Run settings](agent/docs/operations.md#切换-a10a11a12)

</details>

<details>
<summary>A09 · Do short survey excerpts help?</summary>

The tracer receives locations with short observations such as a printed street name, width or nearby wall. A local filter drops tentative labels, questions and drawing instructions where it can. The tracer checks each clue against the scan. The excerpts can still contain judgments.

All ten new drawings used the same surveys, ordered views, model and tools as the earlier runs. Only the memory format and its reading instructions changed. We sealed all ten drafts before loading the reference masks, then scored the three versions with the same [exit-aware grader](agent/scripts/grade_exits.py).

| Survey passed to tracer | F1 at 15 px | Missed | Extra | Road segments ≥90% | First ten, USD | Mean time |
|---|---:|---:|---:|---:|---:|---:|
| A07.1 · Full notes | 97.06% | 4.33% | 1.45% | 100/125 | 1.737 | 108.9 s |
| A08 · Coordinates | 97.15% | 4.16% | 1.44% | 110/125 | 1.846 | 126.1 s |
| A09 · Coordinates and excerpts | 96.85% | 4.08% | 2.13% | 105/125 | 1.778 | 113.0 s |

A09 gained three qualifying segments and lost eight against A08. F1 rose on five of nine street sheets, but a severe polygon failure pulled down the mean. A09 cleared all 262 fixed building checks. A separate exploratory review found new spill inside buildings in two areas. The feature stays opt-in.

All three correctly left the empty control blank. Cost and time include it. A09 cost $1.564 with survey reuse. First-run estimates for A08 and A09 add the original survey cost and replace lookup time with measured survey time. Each version drew each sheet once.

[Method, diagnostics and limitations](agent/evaluation/survey-observations.md) · [Anonymous paired results](agent/evaluation/reports/sol-a09.json) · [Configuration](agent/docs/operations.md)

</details>

<details>
<summary>A08 · What should the tracer remember?</summary>

The survey now has an optional spatial handoff. Each location points to an existing high-resolution view. The tracer checks the printed lines without seeing the survey's street or obstacle verdict. The default stays unchanged.

**The initial F1 gain did not carry over.** We first inspected three sheets with known omissions, then ran all seven remaining sheets from the same random ten. Each pair shared a validated survey and identical drawing views. Every A08 drawing was a new live call. The grader used reference labels only after the drafts were sealed.

| A07.1 → A08 | Selected three | Remaining seven |
|---|---:|---:|
| Mean F1 within 15 px | 96.85% → 98.37% | 97.17% → 96.54% |
| Mean unbuffered IoU | 91.76% → 94.62% | 92.70% → 91.36% |
| Road polygons with at least 90% coverage | 32 → 37 of 40 | 68 → 73 of 85 |
| First drafts including survey, USD | 0.553 → 0.605 | 1.184 → 1.240 |
| Mean time including survey | 123.2 → 144.9 s | 102.8 → 118.0 s |

On the remaining seven, both agents correctly left one negative control empty. The other six all scored lower on F1. Seven of eight newly covered segments came from one sheet, where a wider polygon also crossed into buildings. Coverage alone can reward overdraw. We keep the spatial handoff opt-in.

The seven new drawings cost **$1.092** with survey reuse. The table estimates A08 first-run cost and time by replacing the lookup with the original survey. Quality averages exclude empty sheets and omit only documented terminal extensions. Cost and time include every sheet. One drawing per arm and several sheets from one city limit the conclusions.

[Evaluation and limitations](agent/evaluation/evidence-memory.md) · [Seven follow-up pairs](agent/evaluation/reports/sol-a08-complement.json) · [Initial three](agent/evaluation/reports/sol-a08.json) · [Reference-only exit grader](agent/scripts/grade_exits.py)

</details>

<details>
<summary>A07.1 · What can a second run skip?</summary>

The agent keeps validated survey receipts for reuse by the same operator on the same scan. A repeat run can read its landmarks and selected crop coordinates, then draw new street polygons from the source. Ground truth remains outside the worker.

| Three development sheets, mean per draft | Full run | Reuse + smaller overlaps |
|---|---:|---:|
| Cost from actual API usage | $0.16215 | $0.13845 |
| Time to review | 98.1 s | 81.2 s |
| Outgoing request JSON | 29.00 MB | 11.36 MB |
| Interior IoU | 99.349% | 99.345% |

The six drafts cost $0.9018. Repeat runs cost 14.62% less. Charging the original survey to each repeat gives an **estimated 0.49%** saving on new scans. The third survey needed a repair, which A07.1 can reuse after validation. The full run includes both charges. Both arms missed the same two alleys in Camden despite a mean tolerant F1 of 99.888%.

The [25-sheet reference](agent/evaluation/efficiency.md) uses Codex-assisted labels reviewed by the project owner. These are development checks. Scans, labels and model responses stay local. The overlap change is optional.

[Measured pairs](agent/evaluation/reports/sol-a07-live.json) · [Architecture](agent/docs/tech-stack.md) · [Offline measurement](agent/scripts/measure_views.py) · [Reference grader](agent/scripts/grade_reference.py)

</details>

<details>
<summary>A05 · Can past reviews help on another map?</summary>

The [offline fit](agent/scripts/learn_review.py) compares each historic review with the canvas the reviewer opened. It activates two developer-written checks when different cities supply complementary edits. A worker can use these checks without loading examples, historic text or a new service.

We excluded all three target cities from the 17 development pairs. Sol medium generated six new drafts. Each pair used identical tiles and close-ups, with no map notes in either arm. The test references stayed closed until all six drafts were frozen.

| Three other development sheets | No memory | Review rules |
|---|---:|---:|
| Missed area / reviewed street | 1.461% | 1.469% |
| Extra area / predicted street | 0.938% | 1.875% |
| Mean API estimate per draft | $0.1661 | $0.1679 |
| Mean time to draft | 103.0 s | 105.6 s |

The rules remain opt-in. On Nevada City, they reduced the repeated errors at old edit sites and introduced new overdraw at two shop fronts. The three sheets were previously used in development. Reference masks are approximate and the building checks are samples. The [paired evaluation](agent/evaluation/review-memory.md) separates these limits from the measured costs.

[Protocol](agent/evaluation/trials/sol-a05.json) · [Redacted receipts](agent/evaluation/reports/sol-a05.json) · [Run modes](agent/docs/operations.md)

</details>

<details>
<summary>A04 · Working notes and earlier results on three different sheets</summary>

### Street evidence on the current sheet

1. **Survey.** Sol medium reads the overview and records locations of streets, obstacles and up to four questions to resolve from the original scan.
2. **Trace.** A fresh request receives the working notes, every overlapping base tile and only the selected full-resolution close-ups. Printed lines guide the shape. Context bridges gaps at junctions.
3. **Review.** OpenCV fits outlines to ink and removes marked exclusions. A reviewer can edit the mask or request a separate paid [visual check](agent/evaluation/camden-self-review.md). Only the reviewed revision can be released.

The default Initial path takes two generations for up to 12 tiles when the tool arguments are valid. Larger sheets and MAX use staged processing. A completed tool result can be reused after a crash in the same job. New sheets do not inherit old predictions.

### What changed on three development scans?

| Sol medium | Previous initial draft | A04 |
|---|---:|---:|
| Mean API estimate per draft | $0.2452 | $0.1536 |
| Mean submission to reviewable draft | 121.0 s | 95.9 s |
| Model calls, three scans combined | 24 | 6 |

All four configurations passed the 60 original street checks. [A second evaluation against historical human reviews](agent/evaluation/interior-review.md) found a removed alley that all three newer drafts drew back in. With identical views, adding notes reduced missed area from 0.024% to 0.020% but increased excess area from 0.054% to 0.114%, mostly along one street. Both rates ignore the outer 10% of each side and differences within 15 source pixels.

The draft with notes avoided one more possible building projection. The references are reconstructed assisted reviews. Neither the three sheets nor the limited building samples establish a general quality gain from notes.

[Matched controls and limitations](agent/evaluation/sol-memory.md) · [Frozen trial](agent/evaluation/trials/sol-a04.json) · [Offline grader](agent/scripts/review_interior.py) · [Earlier pilots](agent/evaluation/README.md)

</details>

## Inside the agent

| Concern | Start here |
|---|---|
| Planning and tool permissions | [Agent loop](agent/streetops/agent.py) · [Typed contracts](agent/streetops/contracts.py) · [Policy](agent/streetops/policy/) |
| Visual self-review | [Model-selected inspection and repair](agent/streetops/self_review.py) · [Paired offline audit](agent/scripts/audit_self_review.py) |
| Cost and recovery | [Request gateway](agent/streetops/provider.py) · [WebSocket session](agent/streetops/continuation.py) · [Transactional ledger](agent/streetops/store.py) |
| Maps and approval | [Renderer](agent/streetops/render.py) · [Review UI](agent/streetops/web/) · [Versioned export](agent/streetops/artifacts.py) |
| Reproduction | [Trial protocols](agent/evaluation/trials/) · [Version index](agent/evaluation/versions.json) · [Tests](agent/tests/) · [Offline CI](.github/workflows/streetops.yml) |

[Operations](agent/docs/operations.md) · [Engineering references](agent/docs/industry.md) · [Contributing](.github/CONTRIBUTING.md) · [Original user guide](docs/usage.md) · [MIT license](LICENSE)
