# Contributing

## Report a segmentation error

Open an [issue](https://github.com/JasonLIN0226/sanburn_street_segmentation/issues) with the city, year, sheet number and workflow mode. Include matching crops of the source and overlay. Point to the street boundary, missing area or excess coverage and describe the map evidence. For a software issue, include the command, macOS and Python versions, and the relevant error message. Remove credentials and private paths from shared logs.

## Change the workflow

| Area | Entry points |
| --- | --- |
| Street definition and agent instructions | [Street policy](../workflow/street_policy.txt) · [Prompt](../workflow/prompt.txt) |
| Agent calls and local tools | [Runner](../runner.py) · [Tool interface](../workflow/initial_tools.py) |
| Boundary alignment and mask construction | [Renderer](../workflow/src/regions.py) |
| LabelMe export and editing | [Exporter](../export_labelme.py) · [Brush](../labelme_brush.py) |
| Local UI and job scheduling | [Server](../ui/server.py) · [Worker](../ui/worker.py) |

After [setting up the environment](../docs/usage.md#local-setup), run the offline tests from the repository root.

```sh
../.venv/bin/python -m unittest discover -s tests -v
```

These tests cover the tool protocol, local rendering, exports, retry handling and UI jobs without paid API requests. For a change to street classification or boundary fitting, explain the general rule in the pull request and show before-and-after overlays on representative sheets. Compare the same regions at the same scale.

Each prepared case keeps a copy of its workflow. Use a new case to evaluate changes to the prompt, renderer or tools.

## Work on StreetOps

The [StreetOps development branch](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/agent/streetops) keeps its package, locked dependencies, policies, reviewer UI and evaluation protocols together under `agent/`. Preserve the original runner and API when changing the new agent.

1. From `agent/`, run `uv sync --frozen --python 3.12` and `uv run --frozen python -m pytest -q`. Confirm that offline tests and browser demos need no API credentials.
2. Cover the success path, rejected tools, cost limits, interrupted calls and restart behavior. For UI changes, run `STREETOPS_BROWSER=1 uv run --frozen --group browser python -m pytest -m browser` with Chrome installed.
3. Prefer a saved proposal or a local simulator for a first comparison. Keep paid evaluations explicit and bounded. Register a source digest, model, policy, budget, measurement plan and stopping rule before inference. Report failures as well as successes. Separate matched replay evidence from independent samples.
4. Review the complete diff, including images and report fields. Keep private scans, human labels, raw conversations, runtime databases, personal paths, credentials and request identifiers outside Git. For private maps, use an aggregate report or a synthetic example in the issue.
5. Commit the runnable version before adding its full commit ID to [the ordered index](../agent/evaluation/versions.json). Preserve existing specifications and historical evidence. Run `uv run --frozen python scripts/verify_versions.py` in a clone with Git history and update the [changelog](../agent/CHANGELOG.md).

For transport work, check the [continuation protocol and recovery table](../agent/evaluation/continuation.md). The branch CI uses no model credentials.
