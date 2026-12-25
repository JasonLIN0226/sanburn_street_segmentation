# StreetOps · A01

This snapshot contains the inference code for [the registered trial](evaluation/trials/ny2-a01.json) and its [development result](evaluation/reports/ny2-a01.json). The result was recorded on one New York sheet with a reference from the same project. Review is required.

From this directory, run the offline tests with Python 3.12.

```sh
uv sync --frozen --python 3.12
PYTHONPATH=. uv run --frozen python -m pytest -q
```

Private source scans, labels, credentials and runtime records stay outside Git. The included Camden example uses the same public-domain sheet as the parent project.
