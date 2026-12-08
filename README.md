# Street segmentation on Sanborn maps

Turn a scanned historical map into a street mask that a researcher can correct in LabelMe. A vision-language agent reads the sheet and traces street outlines. A local image-processing tool fits those outlines to the map and exports a mask at the scan’s original resolution.

[![Offline tests](https://github.com/JasonLIN0226/sanburn_street_segmentation/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/JasonLIN0226/sanburn_street_segmentation/actions/workflows/tests.yml) · [Example gallery](examples/README.md) · [User guide](docs/usage.md) · [Contributing](CONTRIBUTING.md)

![The same Camden map detail shown as an original scan, a binary street mask, and a blue mask overlay](docs/assets/camden-workflow.jpg)

*Camden, New Jersey, 1885 · Sheet 16. The narrow street across the lower block is Welsh Street. All three panels show the same area before human review.*

## Try the example

[Open the Camden sample](examples/README.md#edit-the-camden-sample) to inspect the original pixels, binary mask and overlay, or paint and erase directly in the included LabelMe annotation. The sample works offline without an API key. The gallery also includes complete sheets from Boston and Nevada City.

## How it works

1. **Read the sheet.** The agent inspects an overview and overlapping tiles. Street names, mapped widths, block frontages and connections help distinguish streets from independent paths.
2. **Trace and render.** The agent submits polygons, fixed edges and exclusions. The renderer fits movable edges to nearby map ink, joins street areas through intersections and removes features such as traffic islands.
3. **Review the mask.** **Initial Mask** exports the first successful build after all source tiles have been inspected. **MAX** adds a visual review and can revise the mask. In either mode, a human can correct the result in LabelMe.

## Run on your own maps

Use macOS, Python 3.11 or later, and an API key with access to the configured OpenAI model. Run these commands in a macOS terminal using zsh.

```sh
mkdir -p ~/sanborn-project && cd ~/sanborn-project
git clone https://github.com/JasonLIN0226/sanburn_street_segmentation.git
cd sanburn_street_segmentation
python3 -m venv ../.venv
../.venv/bin/python -m pip install -r requirements.txt
read -rs 'OPENAI_API_KEY?OpenAI API key: ' && export OPENAI_API_KEY
./openUI.command
```

Open <http://127.0.0.1:8765>, select the included Atlanta map and start **Initial Mask**. To use your own scan, place it under `maps/<city>/` and refresh the page. Starting a run sends map images to the API and incurs charges. The default is `gpt-6.2-sol` with medium reasoning effort.

## What a run produces

| File in `runs/<case>/` | What it contains |
| --- | --- |
| `source.png` | The source image in the coordinate system of the mask |
| `mask.png` | A full-resolution binary raster with streets in white |
| `overlay.jpg` | Streets shown in blue on the original map |
| `labelme.json` | An editable street-class mask (`st1`) referencing `source.png` |
| `summary.json` | The selected revision and any flagged review locations |

The agent can record street names while tracing. The exported annotation combines the streets into one class. Separate masks for individual named streets are a future direction.

## Observed cost

On **25 sheets from 9 cities**, Initial Mask had an estimated API cost of **$7.01 total**, or **$0.28 per sheet** (range **$0.15–$0.41**). These figures come from recorded requests and exclude human review time. [Per-sheet requests, tokens and costs](examples/run-costs.csv)

## Credits and license

Project team · Jason Lin, Sahil Parupudi and Tanya Thomas. The MIT license applies to this project’s code only. The historical scans and example data are outside its scope. [MIT license](LICENSE)
