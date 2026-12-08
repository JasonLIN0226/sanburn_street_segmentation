# Sanborn Street Masks

Turn a Sanborn map into a full-resolution street mask and overlay. A vision-language agent reads historical fire insurance sheets, distinguishes streets from lot boundaries and utility lines, and produces an annotation you can edit in LabelMe.

[Workflow](#workflow) · [Quick start](#quick-start) · [Results](#results)

<picture>
  <source media="(max-width: 640px) and (prefers-reduced-motion: reduce)" srcset="docs/assets/sanborn-mobile.jpg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/sanborn-cover.jpg">
  <source media="(max-width: 640px)" type="video/mp4" srcset="docs/assets/edge-fit-trace-00161979-mobile.mp4">
  <source type="video/mp4" srcset="docs/assets/edge-fit-trace-00161979.mp4">
  <source media="(max-width: 640px)" type="image/avif" srcset="docs/assets/edge-fit-trace-00161979-mobile.avif">
  <source type="image/avif" srcset="docs/assets/edge-fit-trace-00161979.avif">
  <source media="(max-width: 640px)" type="image/webp" srcset="docs/assets/edge-fit-trace-00161979-mobile.webp">
  <img src="docs/assets/edge-fit-trace-00161979.webp" alt="On the Boston scan, the agent draws an amber polygon around Pemberton Square. A magnified edge moves from the dashed proposal onto the printed street boundary. Blue then fills the roadway, leaving the central island clear." width="100%">
</picture>

*Pemberton Square, Boston, 1885. The agent calls `submit_roads` with a rough polygon. Here the tool searches up to 9 pixels on either side of each movable road edge, follows the printed boundary, and fills the street around the island.*

## Workflow

<picture>
  <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="docs/assets/street-workflow-dark-mobile.png">
  <source media="(max-width: 640px)" srcset="docs/assets/street-workflow-mobile.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/street-workflow-dark.png">
  <img src="docs/assets/street-workflow.png" alt="Source sheet and overlapping tiles → vision agent → mask tool → exported mask, overlay and LabelMe JSON → human review in LabelMe. MAX adds visual review before export." width="100%">
</picture>

The agent reads the whole sheet, then inspects overlapping tiles for street names, mapped widths and block frontages. It sends road polygons, fixed edges and exclusions to the mask tool. The tool aligns movable edges to the map ink, joins streets at intersections and cuts out obstacles.

**Initial Mask** exports the first successful mask after the agent inspects every source tile. **MAX** adds a visual review and can revise the result. In either mode, a reviewer can paint or erase street pixels in LabelMe.

## Quick start

**Try a mask offline.** Open the bundled Camden example to inspect and edit an existing mask without an API key. [LabelMe sample walkthrough](docs/usage.md#edit-the-camden-sample)

**Run your own scan.** Use macOS, zsh, Python 3.11+ installed outside your home directory, and an OpenAI API key with access to `gpt-6.2-sol`. Starting a run makes paid API requests.

```sh
mkdir -p ~/sanborn-project && cd ~/sanborn-project
git clone https://github.com/JasonLIN0226/sanburn_street_segmentation.git
cd sanburn_street_segmentation
python3 -m venv ../.venv
../.venv/bin/python -m pip install -r requirements.txt
read -rs 'OPENAI_API_KEY?OpenAI API key: ' && export OPENAI_API_KEY
./openUI.command
```

Open <http://127.0.0.1:8765> and select the included Atlanta sheet, or add a scan under `maps/<city>/` and refresh. Start **Initial Mask**. The default uses medium reasoning effort and saves `mask.png`, `overlay.jpg` and `labelme.json` in `runs/<case>/`. Keep `source.png` beside the JSON when opening it in LabelMe.

## Results

Blue marks the unedited Initial Mask. Each pair shows the same area of the scan, from the narrow Welsh Street connection in Camden to the streets around Boston’s courthouse and the diagonal streets in Nevada City.

<picture>
  <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="docs/assets/map-results-dark-mobile.jpg">
  <source media="(max-width: 640px)" srcset="docs/assets/map-results-mobile.jpg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/map-results-dark.jpg">
  <img src="docs/assets/map-results.jpg" alt="Matched source and overlay crops from Camden in 1885, Boston in 1885 and Nevada City in 1898. Blue marks street pixels before human review." width="100%">
</picture>

Full-sheet overlays · [Camden](docs/assets/camden-overlay.jpg) · [Boston](docs/assets/boston-overlay.jpg) · [Nevada City](docs/assets/nevada-overlay.jpg)

[User guide](docs/usage.md) · [MIT license for project code](LICENSE)
