# Example gallery

These are first-pass outputs from historical Sanborn sheets. Blue marks the pixels labeled as street by the agent. Open any preview for the full sheet.

| Camden, NJ · 1885 · 16 | Boston, MA · 1885 · 13R | Nevada City, CA · 1898 · 8 |
| --- | --- | --- |
| [![Camden street mask across two mapped panels](../docs/assets/camden-overlay.jpg)](../docs/assets/camden-overlay.jpg) | [![Boston street mask around Court Square and Pemberton Square](../docs/assets/boston-overlay.jpg)](../docs/assets/boston-overlay.jpg) | [![Nevada City street mask along branching and curving routes](../docs/assets/nevada-overlay.jpg)](../docs/assets/nevada-overlay.jpg) |

## Edit the Camden sample

The downloadable example is a **1,930 × 1,600 pixel crop** of sheet 16 at its original scale. It includes Broadway, Pine Street and Welsh Street. The crop starts at pixel (360, 580) measured from the top left of the full scan.

[Source image](camden-1885/source.png) · [Binary mask](camden-1885/mask.png) · [Overlay](camden-1885/overlay.jpg) · [LabelMe annotation](camden-1885/labelme.json)

From the repository root, install the optional brush once and open a working copy. This example makes no model calls.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install 'labelme==7.11.0'
mkdir -p runs/camden-review
cp -n examples/camden-1885/* runs/camden-review/
./openLabelMeBrush.command runs/camden-review/labelme.json
```

Use **画笔** (brush) or **橡皮** (eraser), then save. LabelMe writes your edits to the working copy’s JSON. The PNG alongside it is the original agent output.

![LabelMe showing the full Camden map with an editable red street mask and the st1 class selected](../docs/assets/labelme-review.jpg)

*The full Camden sheet open in the project’s LabelMe brush editor.*

## A recorded agent decision

On Camden sheet 16, the agent recorded two solid edges along Welsh Street connecting Pine Street to Division Street. In the same area it identified paired dashed lines inside Broadway and Pine as water pipes. This distinction lets the renderer follow the full width of the mapped street across the internal utility markings.

## Batch and provenance

The previews are reduced copies of complete Initial Mask overlays. The Camden example uses corresponding crops of the recorded source, mask and overlay. Its JSON was encoded from that binary crop using the repository’s [LabelMe exporter](../export_labelme.py).

The 25-sheet batch used `gpt-6.2-sol` with medium reasoning effort. The CSV contains one row per sheet with API request counts, recorded token counts and the project’s estimated API cost in USD. Input tokens include cached input. [Per-sheet usage](run-costs.csv) · [Cost calculation](../ui/usage.py)

The maps were published by the Sanborn Map Company. The Library of Congress Geography and Map Division catalogs the corresponding editions. [Camden, June 1885](https://www.loc.gov/item/sanborn05436_001/) · [Boston, 1885, volume 1](https://www.loc.gov/item/sanborn03693_002/) · [Nevada City, October 1898](https://www.loc.gov/item/sanborn00711_003/)

The project’s MIT code license excludes the historical scans and example data.
