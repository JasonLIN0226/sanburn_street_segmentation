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
