# User guide

[Project overview](../README.md) · [Example gallery](../examples/README.md) · [Contributor guide](../CONTRIBUTING.md)

## Local setup

On macOS, use Python 3.11 or later and an API key with access to `gpt-6.2-sol`. Run these commands in zsh. The runner expects the workflow environment at `../.venv` and uses macOS `sandbox-exec`. Clone inside your home directory and use a Python installation outside it, such as Homebrew Python.

```sh
mkdir -p ~/sanborn-project && cd ~/sanborn-project
git clone https://github.com/JasonLIN0226/sanburn_street_segmentation.git
cd sanburn_street_segmentation
python3 -m venv ../.venv
../.venv/bin/python -m pip install -r requirements.txt
read -rs 'OPENAI_API_KEY?OpenAI API key: ' && export OPENAI_API_KEY
./openUI.command
```

Open <http://127.0.0.1:8765>, select the included Atlanta map and start **Initial Mask**. The default uses medium reasoning effort and exports the first successful mask after the agent inspects all source tiles. **MAX** adds a visual review and can revise that mask. Starting a run sends images to the API and incurs charges.

The runner uses `OPENAI_API_KEY` or reads a key from `secrets/openai_api_key.txt`. The environment variable takes precedence. Keep that file private. Git ignores the secrets directory, local runs and UI state.

The interface discovers TIFF, JPEG, PNG and JPEG 2000 scans recursively under `maps/`, subject to image format support on your system. The first directory under `maps/` names the region. Refresh the page after adding files. Only the Atlanta demonstration scan is tracked in that directory.

## Run from the terminal

Use a fresh map and run ID combination for each independent run. Setup prepares the local case. The second command starts API requests.

```sh
../.venv/bin/python runner.py setup --map ATLANTA_304 --source maps/atlanta/304.jpg --run-id first
../.venv/bin/python runner.py run --map ATLANTA_304 --run-id first
```

To enable MAX, add `--mode max` to **setup** with a new run ID. Both modes start by inspecting the source. A separately launched MAX case computes its own first mask. The UI can queue multiple maps and set concurrency. Closing the browser leaves launched jobs running.

## Inspect a case

Use the UI to compare the original, overlay and binary mask, then inspect the recorded model calls, tool results, elapsed time and estimated cost. Each case keeps its own instructions and tool copies. Initial Mask checks tile coverage and output dimensions before export. Its local junction check can flag possible gaps in `summary.json` under `review_locations`. Each flag links to a paired crop for human inspection.

If you confirm a flagged gap and already have an independent second Initial Mask of the same scan, you can apply additions from that run at the reviewed location. For the first flag, use the following command with your two case directory paths.

```sh
../.venv/bin/python apply_junction_review.py BASE_CASE SECOND_CASE corrected.png --location 1
```

Temporary rate limits trigger retries with backoff. Use `runner.py resume --help` for recorded rate-limit failures eligible for recovery. The UI’s **Hide** action keeps the case files. **Delete files** removes an inactive case after confirmation.

## Edit the result in LabelMe

Keep `labelme.json` and `source.png` together. In the UI, download the JSON and the Source image into the same folder. The export stores disconnected street areas and interior holes in one native mask named `st1`. An empty mask produces an empty shape list.

The optional brush requires LabelMe 7.11.0. Install it in a separate environment inside the checkout.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install 'labelme==7.11.0'
./openLabelMeBrush.command "runs/YOUR_CASE/labelme.json"
```

Replace `YOUR_CASE` with your case directory. Select **画笔** (brush) to add missing street pixels or **橡皮** (eraser) to remove excess pixels. Set the radius in pixels and save the annotation. For an existing LabelMe 7.11.0 installation, set `LABELME_PYTHON` to its Python executable.

To create a separate review copy for an older run, use `../.venv/bin/python export_labelme.py "runs/YOUR_CASE"`. The exporter writes to a `labelme/` subdirectory and protects existing review files.
