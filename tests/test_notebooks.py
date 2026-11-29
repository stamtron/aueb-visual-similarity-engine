"""The notebooks in notebooks/ are committed without outputs.

Why a test: an executed notebook embeds every figure as a PNG, and these figures show dataset
photos. The repo is public, so a notebook saved after running it must fail here, not get
pushed. We also check that every code cell at least compiles; running them needs the real
images and model weights, which tests never touch.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).parents[1] / "notebooks").glob("*.ipynb"))


def test_there_are_notebooks():
    assert len(NOTEBOOKS) >= 2


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_has_no_outputs_and_compiles(path):
    nb = json.loads(path.read_text())
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code, "a notebook with no code"
    for i, cell in enumerate(code):
        assert cell.get("outputs") == [], f"cell {i} has outputs: clear them before committing"
        assert cell.get("execution_count") is None, f"cell {i} has an execution count"
        compile("".join(cell["source"]), f"{path.name}[{i}]", "exec")
