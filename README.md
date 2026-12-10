# BATS agent prototype

A small demo of an agent loop for [BATS](https://github.com/HelmholtzAI-Consultants-Munich/BATS). It shows how the agent chooses a typed tool and checks it. The tools do not run Cellpose, SAM, or the BATS server. They return a fake result, and they never write the Curated dataset.

BATS keeps three folders:

- **Uncurated dataset**: images that still need masks.
- **In progress directory**: masks saved as `<stem>_seg.tiff` while the researcher is still checking them.
- **Curated dataset**: image and label pairs the researcher has confirmed.

Cellpose and SAM take different paths. Cellpose sends the image to the server and gets a mask back. SAM draws a preview in the Napari window, and the researcher accepts or rejects it.

## What the agent can do

The model can request only `run_cellpose` or `run_sam`.

- `run_cellpose` takes one file from the Uncurated dataset and reports the mask as still in progress.
- `run_sam` reports that a preview is waiting for the researcher.
- A normal reply, such as the answer to "segment this", runs neither tool. The agent asks for a file name instead of guessing one.
- Copying a mask into the Curated dataset is not a tool. The schema rejects that request.

## Run it

```bash
pip install -r requirements.txt
pytest
python agent.py
```

`pytest` runs the three checks used in CI:

1. A Cellpose call is accepted. A request to write the Curated dataset is rejected. `prompt_mode="freehand"` is rejected.
2. A whole-image request runs only `run_cellpose`, and the mask stays in progress.
3. "segment this" returns a question, and no tool runs.

`python agent.py` prints the last two cases with the same stand-in replies the tests use.
