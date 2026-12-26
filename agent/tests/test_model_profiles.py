"""Archived A03.10 inputs and tariffs. All provider responses are synthetic."""

import base64
import json
from io import BytesIO

import pytest
from PIL import Image

from scripts.a03.agent import VisionAgent, policy
from scripts.compare_profiles import cost

ASTRA = "gpt-6.3-astra"


@pytest.mark.parametrize("input_tokens", [8000, 272000, 272001])
def test_buckets_reservations_and_reasoning(input_tokens):
    usage = dict(
        input_tokens=input_tokens,
        output_tokens=3500,
        input_tokens_details=dict(
            cached_tokens=900,
            cache_write_tokens=1500,
            cache_write_tokens_details=dict(ttl_30m_tokens=1100, ttl_12h_tokens=400),
        ),
        output_tokens_details=dict(reasoning_tokens=2800),
    )
    long = input_tokens > 272000
    expected = ((input_tokens - 2400) * 8000 + 900 * 400 + 1100 * 10000 + 400 * 20000) * (
        1 + long
    ) + 3500 * (60000 if long else 40000)
    assert cost(usage, ASTRA) == expected == 4 * cost(usage, "gpt-6.2-sol")
    with pytest.raises(ValueError):
        cost(usage, "unknown")


@pytest.mark.parametrize("strategy", ["joint", "concise", "preview"])
def test_12_windows_joint_and_bounded_detail(strategy):
    class Probe:
        def call(self, step, guide, content, tools, limit, *, allowed):
            assert guide == policy("compact" if strategy == "joint" else "concise")
            assert {tool["name"] for tool in tools} == {"view_source_details", "record_sheet"}
            if step == "sheet.0.0":
                assert allowed is None
                assert sum(t["type"] == "input_image" for t in content) == 13
                assert json.loads(content[2]["text"])["detail_rounds_remaining"] == 1
                box = json.loads(content[3]["text"])
                assert box["box"] == [0, 0, 2304, 2304]
                w = 832 if strategy == "preview" else 2304
                assert Image.open(
                    BytesIO(base64.b64decode(content[4]["image_url"].split(",")[1]))
                ).size == (w, w)
                return dict(
                    name="view_source_details",
                    arguments={"regions": [dict(question="Check bank", box=[0, 0, 1250, 1200])]},
                )
            assert step == "sheet.1.0" and allowed == ["record_sheet"]
            assert Image.open(
                BytesIO(base64.b64decode(content[-1]["image_url"].split(",")[1]))
            ).size == (1250, 1200)
            raise StopIteration

    image = Image.new("L", (6450, 7650), 255)
    agent = VisionAgent(image, Probe(), lambda *args: None, lambda: None, strategy=strategy)
    with pytest.raises(StopIteration):
        agent.compact()
