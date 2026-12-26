# StreetOps · Sanborn street segmentation

A visual agent turns a historical map scan into an editable street mask. It reads overlapping tiles, asks for close-ups when a junction is unclear and proposes street geometry. A local renderer fits the geometry to the printed edges. A reviewer checks the draft and signs off on the exact revision before export.

[Run the agent](agent/README.md) · [Version history](agent/CHANGELOG.md) · [Transport experiment](agent/evaluation/continuation.md) · [Evaluation matrix](agent/evaluation/matrix.csv) · [Original workflow on main](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/main)

![The offline review workspace with the Camden map and a junction flagged for inspection](agent/docs/workspace.png)

## Try it without an API key

This branch keeps StreetOps under [agent/](agent/). The original runner, UI and workflow remain in their original locations. Use Python 3.12 and uv.

```sh
git clone --branch agent/streetops https://github.com/JasonLIN0226/sanburn_street_segmentation.git
cd sanburn_street_segmentation/agent
uv sync --frozen --python 3.12
uv run --frozen python -m streetops.cli serve --demo
```

Open [the review workspace](http://127.0.0.1:18977). Choose **Camden, NJ · Sheet 16**, click **Locate**, then hold Space to see the original ink. **Reports** shows the New York development results. Live inference is off by default. On macOS, [Open StreetOps.command](agent/Open%20StreetOps.command) launches the offline demo.

## Current workflow · A03.9

**Optional visual self-review.** In a live workspace, open **Details → Check for missing streets** on an unedited Initial draft of up to 12 tiles. After payment confirmation, the agent compares the scan with its blue mask in a fresh context, selects close-ups and checks the rendered additions before creating a separate draft. The original is preserved. A reviewer still decides release.

On [Camden sheet 15](agent/evaluation/camden-self-review.md), this caught five diagonal gaps at street exits. Both proposed alleys disagreed with much of the historical review, and the five largest omissions remained. Street IoU against a reconstructed assisted review rose from **91.41% to 91.86%**. Five additional calls cost an estimated **$0.1831** and the review took **84.08 seconds**. This is one development case. The Boston-specific finishing pass is disabled. General OpenCV edge fitting remains active.

The agent reads four tiles at a time and can request up to five rounds of close-ups. It traces both printed banks independently. When a line vanishes, the agent checks for a facing intersection, a surviving frontage or a mapped exit. The large-sheet tool marks inferred spans separately. A reviewer can inspect them as dashed lines in the road inventory. A true dead end still closes at the measured tips.

[Stroke tracing](agent/streetops/banks.py) follows ink between supported corners. The [exit check](agent/streetops/exits.py) tests a proposed continuation against local width, heading, the paper edge and obstructions. A [terminal check](agent/streetops/terminals.py) protects unequal free ends. The renderer unions the streets and subtracts exclusions.

<details>
<summary>Earlier Boston experiments</summary>

On three [Boston development scans](agent/evaluation/context-links.md), A03.8 connected 6 of 7 selected junctions, up from 3 in A03.7.3. Five selected exits still fell short. Two street outlines on 13R lacked a return bank.

A03.8.1 added a [local geometry check](agent/streetops/context.py). It used the same scans and drafts to recover two missing street boundaries and suggest eight exits for review. All 14 selected connections and 7 open-space checks passed. Mean IoU against a reconstructed assisted review rose from 89.45% to 92.00%. The change required no new model calls. Some exits may extend too far. These development scans informed the rules and the reference can favor the earlier workflow.

[Paired evaluation](agent/evaluation/context-finish.md) · [Online drafts](agent/evaluation/reports/boston-a038.json) · [Local changes](agent/evaluation/reports/boston-a0381.json) · [Version history](agent/CHANGELOG.md)

</details>

## New York pilot · one map, four workflow versions

Each version produced one first draft of the same 47.8 MP New York sheet. Prices are estimates from recorded usage. Time runs from queue submission to the first reviewable draft. Select a version for its source or a cost for the measured report.

| Code | What changed | Calls | API estimate | Time | Street IoU | Boundary F1 at 15 px |
|---|---|---:|---:|---:|---:|---:|
| [A01](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/27d528b9b073765b3228ded36758fc4923f6eff3/agent) | Read in batches and plan globally | 5 | [$0.3534](agent/evaluation/reports/ny2-a01.json) | 161.39 s | 95.93% | 91.60% |
| [A02](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/aeeba31476af0f06d5cc98e9a8346376039ff171/agent) | Combine tiles and request detail crops | 3 | [$0.4238](agent/evaluation/reports/ny2-a02.json) | 182.33 s | 95.83% | 90.60% |
| [A03](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/1235dd309d434cf19e6c9be584c7410cdfbe4526/agent) | Reuse prompt prefixes and remove an unnecessary repair | 2 | [$0.1655](agent/evaluation/reports/ny2-a03.json) | 147.24 s | 95.97% | 91.90% |
| [A03.1](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/18826ade05b9f1f7d249c28110aaf38b85acc60e/agent) | Continue on one WebSocket and send only new crops | 2 | [$0.1545](agent/evaluation/reports/ny2-a03-ws.json) | 81.37 s | 96.11% | 92.86% |

**What changed on the wire?** Replaying the same four crop requests reduced the second generation payload from 32.67 MB to 1.99 MB. Including token counts, total outgoing JSON fell by 50.0%. The [offline replay](agent/evaluation/reports/a03-transport.json) reproduced the saved PNG exactly. The new live run independently requested two crops, so its time and cost differences include changes in model behavior.

**What still needs review?** The reference is a historical human mask. The 15 px setting helps inspect broader differences and the original [5 px evaluation](agent/evaluation/continuation.md) remains visible. A03.1 raised six review alerts, up from three. Independent accuracy, topology and reviewer time have yet to be measured. This is a single-workstation development pilot.

## Inside the agent

| Concern | Start here |
|---|---|
| Planning and tool permissions | [Agent loop](agent/streetops/agent.py) · [Typed contracts](agent/streetops/contracts.py) · [Policy](agent/streetops/policy/) |
| Visual self-review | [Model-selected inspection and repair](agent/streetops/self_review.py) · [Paired offline audit](agent/scripts/audit_self_review.py) |
| Cost and recovery | [Request gateway](agent/streetops/provider.py) · [WebSocket session](agent/streetops/continuation.py) · [Transactional ledger](agent/streetops/store.py) |
| Maps and approval | [Renderer](agent/streetops/render.py) · [Review UI](agent/streetops/web/) · [Versioned export](agent/streetops/artifacts.py) |
| Reproduction | [Trial protocols](agent/evaluation/trials/) · [Version index](agent/evaluation/versions.json) · [Tests](agent/tests/) · [Offline CI](.github/workflows/streetops.yml) |

[Operations](agent/docs/operations.md) · [Engineering references](agent/docs/industry.md) · [Contributing](.github/CONTRIBUTING.md) · [Original user guide](docs/usage.md) · [MIT license](LICENSE)
