"""The notebook does not run in CI (it needs data), but it must at least not be broken or carry outputs."""
import ast
import json
from pathlib import Path

import pytest

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"
# NOTE: only the data notebooks (00_*).
NOTEBOOKS = sorted(NB_DIR.glob("00*.ipynb"))


# TEST: every code cell has valid syntax and imports only names that exist in the package.
@pytest.mark.parametrize("nb_path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_code_is_valid_and_imports_resolve(nb_path):
    import importlib

    nb = json.loads(nb_path.read_text())
    for cell in (c for c in nb["cells"] if c["cell_type"] == "code"):
        tree = ast.parse("".join(cell["source"]))  # SyntaxError if broken
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("football_active_rest"):
                mod = importlib.import_module(node.module)
                for alias in node.names:
                    # `from football_active_rest import eda` imports a SUBMODULE: it is only an attribute of the package once imported,
                    # so the result depended on the test order. It is also tried as a submodule.
                    if not hasattr(mod, alias.name):
                        importlib.import_module(f"{node.module}.{alias.name}")


# TEST: the committed notebook carries no outputs (nbstripout requirement).
@pytest.mark.parametrize("nb_path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_has_no_outputs(nb_path):
    nb = json.loads(nb_path.read_text())
    assert all(not c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code")
