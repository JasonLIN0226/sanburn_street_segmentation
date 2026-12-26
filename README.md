# StreetOps · Sanborn street segmentation

A visual agent turns a historical map scan into an editable street mask. It reads overlapping tiles, asks for close-ups when a junction is unclear and proposes street geometry. A local renderer fits the geometry to the printed edges. A reviewer checks the draft and signs off on the exact revision before export.

[Run the agent](agent/README.md) · [Version history](agent/CHANGELOG.md) · [Memory study](agent/evaluation/sol-memory.md) · [Engineering choices](agent/docs/tech-stack.md) · [Original workflow on main](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/main)

![The offline review workspace with the Camden map and a junction flagged for inspection](agent/docs/workspace.png)

## Try it without an API key

This branch keeps StreetOps under [agent/](agent/). The original runner, UI and workflow remain in their original locations. Use Python 3.12 and uv.

```sh
git clone --branch agent/streetops https://github.com/JasonLIN0226/sanburn_street_segmentation.git
cd sanburn_street_segmentation/agent
uv sync --frozen --python 3.12
uv run --frozen python -m streetops.cli serve --demo
```

Open [the review workspace](http://127.0.0.1:18977). Choose **Camden, NJ · Sheet 16**, click **Locate**, then hold Space to see the original ink. **Reports → Street checks** shows the interior audit. The New York pilot is under Archive. Live inference is off by default. On macOS, [Open StreetOps.command](agent/Open%20StreetOps.command) launches the offline demo.

## A04 · Street evidence on the current sheet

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

Both workflows passed all 60 sampled interior street links and avoided all 152 sampled building interiors and 36 off-street regions. The checks omit ambiguous lengths in the paper margin. These are assistant-selected development samples. They cannot establish map-wide accuracy. A cheaper single-call control also tied on these checks, with differences outside the samples.

[Matched controls and limitations](agent/evaluation/sol-memory.md) · [Frozen trial](agent/evaluation/trials/sol-a04.json) · [Offline checks](agent/scripts/check_interiors.py) · [Earlier pilots](agent/evaluation/README.md)

## Inside the agent

| Concern | Start here |
|---|---|
| Planning and tool permissions | [Agent loop](agent/streetops/agent.py) · [Typed contracts](agent/streetops/contracts.py) · [Policy](agent/streetops/policy/) |
| Visual self-review | [Model-selected inspection and repair](agent/streetops/self_review.py) · [Paired offline audit](agent/scripts/audit_self_review.py) |
| Cost and recovery | [Request gateway](agent/streetops/provider.py) · [WebSocket session](agent/streetops/continuation.py) · [Transactional ledger](agent/streetops/store.py) |
| Maps and approval | [Renderer](agent/streetops/render.py) · [Review UI](agent/streetops/web/) · [Versioned export](agent/streetops/artifacts.py) |
| Reproduction | [Trial protocols](agent/evaluation/trials/) · [Version index](agent/evaluation/versions.json) · [Tests](agent/tests/) · [Offline CI](.github/workflows/streetops.yml) |

[Operations](agent/docs/operations.md) · [Engineering references](agent/docs/industry.md) · [Contributing](.github/CONTRIBUTING.md) · [Original user guide](docs/usage.md) · [MIT license](LICENSE)
