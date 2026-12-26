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

## Current workflow · A03.7.3

The agent reads a large sheet four tiles at a time and can request up to five rounds of close-ups. It follows each printed street boundary to its own endpoint. At a confirmed street with only one side visible, a measured local width can constrain the opposite side. The missing edge is marked for review. A pair of lines pointing toward an empty margin no longer triggers an automatic extension.

[Stroke tracing](agent/streetops/banks.py) searches for continuous ink between supported corners. A [terminal check](agent/streetops/terminals.py) flags overruns and extra corners beyond unequal free ends. One fixed segment closes the polygon at the observed tips. It carries no claim that a cross-street line exists.

On three Boston development sheets, [A03.7.3](agent/evaluation/reports/boston-a0373.json) passed all 12 sampled street segments and 15 of 16 endpoint checks. The previous live A03.6.1 passed 8 segments and 6 endpoints. Mean street IoU against a reconstructed assisted review fell from 92.71% to 89.28%. Open junctions and margins still require review. These selected examples do not measure independent accuracy.

The [Boston investigation](agent/evaluation/printed-banks.md) compares tool calls, sampled line segments and agreement with a historical assisted review across three development scans. The [version history](agent/CHANGELOG.md) lists full runs, the stopped pilot and earlier replays separately.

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
| Cost and recovery | [Request gateway](agent/streetops/provider.py) · [WebSocket session](agent/streetops/continuation.py) · [Transactional ledger](agent/streetops/store.py) |
| Maps and approval | [Renderer](agent/streetops/render.py) · [Review UI](agent/streetops/web/) · [Versioned export](agent/streetops/artifacts.py) |
| Reproduction | [Trial protocols](agent/evaluation/trials/) · [Version index](agent/evaluation/versions.json) · [Tests](agent/tests/) · [Offline CI](.github/workflows/streetops.yml) |

[Operations](agent/docs/operations.md) · [Engineering references](agent/docs/industry.md) · [Contributing](.github/CONTRIBUTING.md) · [Original user guide](docs/usage.md) · [MIT license](LICENSE)
