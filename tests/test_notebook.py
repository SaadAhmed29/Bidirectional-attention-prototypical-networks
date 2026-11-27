import importlib.util
import os
import re

import pytest

nbformat = pytest.importorskip("nbformat")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _builder():
    spec = importlib.util.spec_from_file_location("build_notebook", os.path.join(ROOT, "scripts", "build_notebook.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_notebook_is_standalone_valid_and_up_to_date():
    builder = _builder()
    nb = builder.build()
    nbformat.validate(nb)
    code = [c.source for c in nb.cells if c.cell_type == "code"]
    joined = "\n".join(code)
    assert not re.search(r"^\s*(from|import)\s+biattn_protonet", joined, re.M)
    assert "git clone" not in joined and not re.search(r"pip install[^\n]*(-e|biattn)", joined)
    for src in code:
        compile(src, "<cell>", "exec")
    with open(os.path.join(ROOT, "train_colab.ipynb"), "r", encoding="utf-8") as f:
        assert f.read() == nbformat.writes(nb) + "\n", "run python scripts/build_notebook.py"


def test_strip_internal_imports_handles_multiline():
    builder = _builder()
    src = "import os\nfrom .a import (\n    x,\n    y,\n)\nfrom biattn_protonet.b import z\n\n\ndef f():\n    return 1\n"
    out = builder.strip_internal_imports(src, "<test>")
    assert "from ." not in out and "biattn_protonet" not in out and "import os" in out and "def f" in out
