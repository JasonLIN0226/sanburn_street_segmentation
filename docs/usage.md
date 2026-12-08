# User guide

[Edit the sample](#edit-the-camden-sample) · [Run on your own map](#local-setup)

Clone once inside your home directory. Run the commands below from the repository root on macOS.

```sh
mkdir -p ~/sanborn-project && cd ~/sanborn-project
git clone https://github.com/JasonLIN0226/sanburn_street_segmentation.git
cd sanburn_street_segmentation
```

## Edit the Camden sample

Try the 1885 Camden street mask offline with Python 3.12 and LabelMe 7.11.0. Install the brush, then open a working copy.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install 'labelme==7.11.0'
mkdir -p runs/camden-review
cp -n docs/examples/camden-1885/* runs/camden-review/
./openLabelMeBrush.command runs/camden-review/labelme.json
```

Use **画笔** to paint missing pixels or **橡皮** to erase them. Save to update the working copy’s JSON. [Sample files](examples/camden-1885)

<details>
<summary>See the editor and three full-map overlays</summary>

![The editable Camden street mask in LabelMe](assets/labelme-review.jpg)

Blue marks the streets identified by the agent. Select a sheet to view the full overlay.

| Camden, NJ · 1885 · 16 | Boston, MA · 1885 · 13R | Nevada City, CA · 1898 · 8 |
| --- | --- | --- |
| [![Camden street mask across two mapped panels](assets/camden-overlay.jpg)](assets/camden-overlay.jpg) | [![Boston street mask around Court Square and Pemberton Square](assets/boston-overlay.jpg)](assets/boston-overlay.jpg) | [![Nevada City street mask along branching and curving routes](assets/nevada-overlay.jpg)](assets/nevada-overlay.jpg) |

Historical editions in the Library of Congress Sanborn Maps Collection · [Camden](https://www.loc.gov/item/sanborn05436_001/) · [Boston](https://www.loc.gov/item/sanborn03693_002/) · [Nevada City](https://www.loc.gov/item/sanborn00711_003/). The project’s MIT license covers code only.

</details>

## Local setup

Use Python 3.11+ installed outside your home directory, such as Homebrew Python. The macOS runner expects its environment at `../.venv`. In zsh, enter an OpenAI API key with access to `gpt-6.2-sol`.

```sh
python3 -m venv ../.venv
../.venv/bin/python -m pip install -r requirements.txt
read -rs 'OPENAI_API_KEY?OpenAI API key: ' && export OPENAI_API_KEY
./openUI.command
```

1. Open <http://127.0.0.1:8765>. Select the included Atlanta map, or put a TIFF, JPEG, PNG or JP2 scan in `maps/<city>/` and refresh.
2. Choose **Initial Mask** for the first mask after source inspection, or **MAX** for an additional visual review. The default uses medium reasoning effort. Starting a run sends images to the API and incurs charges.
3. Find the source, mask, overlay and `labelme.json` in `runs/<case>/`. To edit your result, use the brush installed above and open your case’s JSON. Keep it alongside `source.png`.

```sh
./openLabelMeBrush.command "runs/YOUR_CASE/labelme.json"
```

<details>
<summary>Terminal commands and run recovery</summary>

```sh
../.venv/bin/python runner.py setup --map ATLANTA_304 --source maps/atlanta/304.jpg --run-id first
../.venv/bin/python runner.py run --map ATLANTA_304 --run-id first
```

Setup is local. The second command starts API requests. Use a new map and run ID combination for each case. To start an independent MAX run, add `--mode max` to setup.

The runner also accepts a key in `secrets/openai_api_key.txt`. The environment variable takes precedence. The UI can queue maps and run jobs in parallel. Closing the browser leaves jobs running. **Hide** keeps case files, while **Delete files** removes an inactive case after confirmation.

Temporary rate limits trigger retries with backoff. Run `../.venv/bin/python runner.py resume --help` for eligible rate-limit failures.

</details>

<details>
<summary>Review flagged junctions and older exports</summary>

Compare the source and overlay in the UI. Initial Mask checks tile coverage and output dimensions. Possible junction gaps appear in `summary.json` under `review_locations`, with a crop for each finding. If you confirm a gap and have a second Initial Mask of the same scan, apply additions from that run at the first flagged location with this command.

```sh
../.venv/bin/python apply_junction_review.py BASE_CASE SECOND_CASE corrected.png --location 1
```

A LabelMe export stores all foreground pixels in one native mask named `st1`. An empty mask produces an empty shape list. To export an older run, use `../.venv/bin/python export_labelme.py "runs/YOUR_CASE"`. It creates a separate review under `labelme/` and protects existing files. To use an existing LabelMe 7.11.0 installation, set `LABELME_PYTHON` to its Python executable.

</details>
