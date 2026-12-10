"""Demo agent loop for BATS.

This is meant to show how the agent chooses a typed tool and checks it.
The tools do not run Cellpose, SAM, or the BATS server.
They return a fake result, and they never write the Curated dataset.
"""

from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict

Llm = Callable[[list[dict[str, str]]], dict[str, Any]]


class CellposeArgs(BaseModel):
    """Arguments for whole-image segmentation through SegmentationService."""

    model_config = ConfigDict(extra="forbid")

    uncurated_dataset: str
    image_name: str
    model_type: Literal["cyto"] = "cyto"


class SamArgs(BaseModel):
    """Arguments for a single-object preview on the sam-preview layer."""

    model_config = ConfigDict(extra="forbid")

    image_name: str
    prompt_mode: Literal["box", "points"]


class ToolCall(BaseModel):
    """The only structured reply that is allowed to start a tool."""

    model_config = ConfigDict(extra="forbid")

    name: Literal["run_cellpose", "run_sam"]
    arguments: dict[str, Any]


def run_cellpose(
    uncurated_dataset: str,
    image_name: str,
    model_type: str = "cyto",
) -> dict[str, str]:
    """Segment one image from the Uncurated dataset.

    In BATS this would send the image to the server, which runs Cellpose
    and returns a mask named ``<stem>_seg.tiff``. Here the function only
    pretends that happened and reports the mask as still in progress.

    Parameters
    ----------
    uncurated_dataset:
        Folder chosen as the Uncurated dataset (``uncur_data_path``).
    image_name:
        File name inside that folder, for example ``nuclei_01.tif``.
    model_type:
        ``model.segmentor.model_type`` from the BATS server config.
        The shipped config uses ``cyto``.

    Returns
    -------
    dict[str, str]
        ``mask_path``, ``service``, and ``status``. Status is
        ``in_progress``. This function does not copy the pair into the
        Curated dataset.
    """
    stem = image_name.rsplit(".", 1)[0]
    return {
        "mask_path": f"in_progress/{stem}_seg.tiff",
        "service": "SegmentationService",
        "model_type": model_type,
        "uncurated_dataset": uncurated_dataset,
        "status": "in_progress",
    }


def run_sam(image_name: str, prompt_mode: str) -> dict[str, str]:
    """Preview one missed object with SAM or MobileSAM.

    In BATS this preview is drawn in the Napari window, not by the
    Cellpose server. The researcher accepts or rejects it. This
    function only reports that the preview is waiting for that choice.

    Parameters
    ----------
    image_name:
        Image already opened from the Uncurated dataset.
    prompt_mode:
        ``box`` for the box-prompts layer, or ``points`` for the
        point-prompts layer.

    Returns
    -------
    dict[str, str]
        ``layer``, ``prompt_mode``, and ``status``. Status is
        ``awaiting_researcher``. The preview is not merged into the
        ``_seg`` labels until the researcher confirms.
    """
    return {
        "layer": "sam-preview",
        "image_name": image_name,
        "prompt_mode": prompt_mode,
        "status": "awaiting_researcher",
    }


TOOLS: dict[str, Callable[..., dict[str, str]]] = {
    "run_cellpose": run_cellpose,
    "run_sam": run_sam,
}


def dispatch(call: ToolCall) -> dict[str, str]:
    """Validate a tool call against its argument schema and run it."""
    schema = CellposeArgs if call.name == "run_cellpose" else SamArgs
    args = schema.model_validate(call.arguments)
    return TOOLS[call.name](**args.model_dump())


def run_agent(messages: list[dict[str, str]], llm: Llm) -> dict[str, Any]:
    """Run one pass of the agent loop.

   The LLM reads the chat and either asks the researcher something
    or requests one tool. A question runs nothing. A tool request runs
    only if its name and arguments match the schemas.
    """
    reply = llm(messages)
    if reply["type"] == "message":
        return {"tools_ran": [], "message": reply["content"]}
    call = ToolCall.model_validate(reply["tool_call"])
    return {"tools_ran": [call.name], "result": dispatch(call)}


def demo() -> None:
    """Print the two interview paths using a stand-in for the LLM."""

    def cellpose_reply(messages: list[dict[str, str]]) -> dict[str, Any]:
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

    def question_reply(messages: list[dict[str, str]]) -> dict[str, Any]:
        return {
            "type": "message",
            "content": "Which file in the Uncurated dataset should I segment?",
        }

    print(run_agent([{"role": "user", "content": "Segment nuclei_01.tif"}], cellpose_reply))
    print(run_agent([{"role": "user", "content": "segment this"}], question_reply))


if __name__ == "__main__":
    demo()
