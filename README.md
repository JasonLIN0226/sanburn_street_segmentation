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

## A07 · How much work can a second run skip?

The compact agent surveys a map, traces its streets, then hands an editable mask to a reviewer. SQLite holds validated tool receipts and spending limits. A short, input-bound survey can be reused for the same operator and scan. Street geometry is generated afresh. New scans start with their own evidence.

| Change | What was measured |
|---|---|
| Smaller counting requests | In an offline encoding check on 24 scans, matching-size blank images reduced the combined count and generation payload for fixed views from 618.75 MB to 309.58 MB. The generation images stayed identical. |
| Reuse one survey | In a fresh Camden baseline, the survey cost $0.0205 of a $0.1821 draft. A local check skipped that survey and reproduced the drawing request exactly. The repeat run's actual bill remains unmeasured. |
| Check the output | The Camden draft had 99.663% tolerant F1 against the project reference and still missed two alleys. The grader now returns native locations for the largest discrepancies. |

The [25-sheet development reference](agent/evaluation/efficiency.md) uses Codex-assisted labels accepted after visual review. The images, labels and model responses stay local. The opt-in counting estimator and overlap change have separate controls. No production throughput or accuracy gain is claimed.

[Controls and results](agent/evaluation/efficiency.md) · [Architecture](agent/docs/tech-stack.md) · [Offline measurement](agent/scripts/measure_views.py) · [Reference grader](agent/scripts/grade_reference.py)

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
