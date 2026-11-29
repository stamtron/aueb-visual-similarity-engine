"""The notebooks in notebooks/ are committed with their outputs, so they read well on GitHub.

Running them needs the real images and model weights, which tests never touch. So we check
what we can without them: every code cell compiles, and no saved output is an error, which
would mean someone committed a notebook that crashed halfway.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).parents[1] / "notebooks").glob("*.ipynb"))


def test_there_are_notebooks():
    assert len(NOTEBOOKS) >= 2


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_compiles_and_has_no_saved_errors(path):
    nb = json.loads(path.read_text())
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code, "a notebook with no code"
    for i, cell in enumerate(code):
        compile("".join(cell["source"]), f"{path.name}[{i}]", "exec")
        errors = [o for o in cell.get("outputs", []) if o.get("output_type") == "error"]
        assert not errors, f"cell {i} saved an error: {errors[0].get('ename')}"
