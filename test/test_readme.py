"""Every Python block of README.md runs, in order, in one namespace."""
import re
from pathlib import Path

import matplotlib

README = Path(__file__).resolve().parent.parent / "README.md"


def test_readme_blocks_run(tmp_path, monkeypatch):
    matplotlib.use("Agg")
    monkeypatch.chdir(tmp_path)                 # the examples write files
    names = {}
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(), re.S)
    assert len(blocks) > 5
    for number, block in enumerate(blocks, 1):
        exec(compile(block, f"README.md block {number}", "exec"), names)

    assert names["result"].ok and names["hybrid"].ok and names["status"].ok
    assert all(names[k].ok for k in ("snm", "hot", "pns"))
    assert 2.40 < names["M_max"] < 2.45
    assert len(names["columns"]["P"]) == 100
