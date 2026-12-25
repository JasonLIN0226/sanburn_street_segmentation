# StreetOps history

All four checkpoints were recorded on 2026-12-25. Each links to a tree you can check out, the trial specification and the measured first draft. A01 through A03 were imported in order from the local development repository. Public reports use trial aliases in place of internal job IDs. Images of New York, manual labels and raw model responses remain private.

| Version | Source | Trial | Report | Change |
|---|---|---|---|---|
| A01 | [27d528b](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/27d528b9b073765b3228ded36758fc4923f6eff3/agent) | [Protocol](evaluation/trials/ny2-a01.json) | [NY2](evaluation/reports/ny2-a01.json) | Inspect four tiles at a time, merge observations into a plan, then render and review locally. |
| A02 | [aeeba31](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/aeeba31476af0f06d5cc98e9a8346376039ff171/agent) | [Protocol](evaluation/trials/ny2-a02.json) | [NY2](evaluation/reports/ny2-a02.json) | Use a single context for up to twelve tiles and allow one round of targeted crops. Repeated cache writes and a redundant repair increased cost. |
| A03 | [1235dd3](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/1235dd309d434cf19e6c9be584c7410cdfbe4526/agent) | [Protocol](evaluation/trials/ny2-a03.json) | [NY2](evaluation/reports/ny2-a03.json) | Preserve tool order, scope the next action, cache the shared source prefix and retain extra exclusions for review. Check topology before using the inner bank. |
| A03.1 | [18826ad](https://github.com/JasonLIN0226/sanburn_street_segmentation/tree/18826ade05b9f1f7d249c28110aaf38b85acc60e/agent) | [Protocol](evaluation/trials/ny2-a03-ws.json) | [NY2](evaluation/reports/ny2-a03-ws.json) | Return native detail images to the same Responses session and skip the second count upload. Measure transfers and hold ambiguous charges. |

## Compare safely

In a full clone, run these commands from the repository root. The second command opens a separate copy of A03 without changing the active branch.

```sh
python3.12 agent/scripts/verify_versions.py
git worktree add --detach ../streetops-a03 1235dd309d434cf19e6c9be584c7410cdfbe4526
cd ../streetops-a03/agent
uv sync --frozen --python 3.12
PYTHONPATH=. uv run --frozen python -m pytest -q
```

[The verifier](scripts/verify_versions.py) reads each Git tree, its package lock and policy text. It checks the [version order](evaluation/versions.json), recomputes the inference fingerprint, and compares the historical trial and report to their tracked copies. This check needs Git history. It never calls the model.

Each trial uses one map and one run. See [the original analysis](evaluation/results.md) and [A03.1 follow-up](evaluation/continuation.md) for measurement boundaries and remaining work.
