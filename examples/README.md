# Try a street mask

## Edit the Camden sample

Open this 1,930 × 1,600 pixel crop in LabelMe. The sample runs offline and requires no API key.

[Source image](camden-1885/source.png) · [Binary mask](camden-1885/mask.png) · [Overlay](camden-1885/overlay.jpg) · [LabelMe annotation](camden-1885/labelme.json)

From the repository root, install the brush and open a working copy.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install 'labelme==7.11.0'
mkdir -p runs/camden-review
cp -n examples/camden-1885/* runs/camden-review/
./openLabelMeBrush.command runs/camden-review/labelme.json
```

Select **画笔** to paint or **橡皮** to erase. Save to update the working copy’s JSON.

![LabelMe showing the full Camden map with an editable red street mask and the st1 class selected](../docs/assets/labelme-review.jpg)

## Map overlays

Blue shows the first-pass street mask. Select a map to inspect the full sheet.

| Camden, NJ · 1885 · 16 | Boston, MA · 1885 · 13R | Nevada City, CA · 1898 · 8 |
| --- | --- | --- |
| [![Camden street mask across two mapped panels](../docs/assets/camden-overlay.jpg)](../docs/assets/camden-overlay.jpg) | [![Boston street mask around Court Square and Pemberton Square](../docs/assets/boston-overlay.jpg)](../docs/assets/boston-overlay.jpg) | [![Nevada City street mask along branching and curving routes](../docs/assets/nevada-overlay.jpg)](../docs/assets/nevada-overlay.jpg) |

Historical editions in the Library of Congress Sanborn Maps Collection · [Camden](https://www.loc.gov/item/sanborn05436_001/) · [Boston](https://www.loc.gov/item/sanborn03693_002/) · [Nevada City](https://www.loc.gov/item/sanborn00711_003/). The project’s MIT license covers code only.
