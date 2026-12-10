import pytest
from pydantic import ValidationError

from agent import SamArgs, TOOLS, ToolCall, run_agent


def test_schema_allows_only_the_two_tools():
    ToolCall.model_validate(
        {
            "name": "run_cellpose",
            "arguments": {
                "uncurated_dataset": "data/uncurated",
                "image_name": "nuclei_01.tif",
            },
        }
    )
    with pytest.raises(ValidationError):
        ToolCall.model_validate(
            {"name": "copy_to_curated_dataset", "arguments": {}}
        )
    with pytest.raises(ValidationError):
        SamArgs.model_validate(
            {"image_name": "nuclei_01.tif", "prompt_mode": "freehand"}
        )


def test_mocked_llm_routes_to_cellpose_only(monkeypatch):
    called = []

    def fake_cellpose(**kwargs):
        called.append(kwargs["image_name"])
        return {
            "mask_path": "in_progress/nuclei_01_seg.tiff",
            "status": "in_progress",
        }

    def fake_sam(**kwargs):
        raise AssertionError("run_sam must not run for a whole-image request")

    monkeypatch.setitem(TOOLS, "run_cellpose", fake_cellpose)
    monkeypatch.setitem(TOOLS, "run_sam", fake_sam)

    def fake_llm(messages):
        assert "nuclei_01.tif" in messages[-1]["content"]
        return {
            "type": "tool_call",
            "tool_call": {
                "name": "run_cellpose",
                "arguments": {
                    "uncurated_dataset": "data/uncurated",
                    "image_name": "nuclei_01.tif",
                },
            },
        }

    outcome = run_agent(
        [{"role": "user", "content": "Segment nuclei_01.tif"}],
        fake_llm,
    )
    assert called == ["nuclei_01.tif"]
    assert outcome["tools_ran"] == ["run_cellpose"]
    assert outcome["result"]["status"] == "in_progress"
    assert outcome["result"]["mask_path"].endswith("_seg.tiff")


def test_message_without_a_file_name_runs_no_tool():
    def fake_llm(messages):
        return {
            "type": "message",
            "content": "Which file in the Uncurated dataset should I segment?",
        }

    outcome = run_agent([{"role": "user", "content": "segment this"}], fake_llm)
    assert outcome["tools_ran"] == []
    assert "Uncurated dataset" in outcome["message"]
