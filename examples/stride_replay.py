"""Reproduce a grouping error with real CPU metadata and synthetic GPU timings.

Run from the repository root after building the JS target. The trace stays in
a temporary directory. No profiler paths, device IDs or user data are copied
into the synthetic GPU fixtures. Timings illustrate a counterexample only.
"""
import json
import subprocess
import tempfile
from pathlib import Path

import torch


def trace_metadata(folder):
    matrix = torch.ones((64, 64))
    pair = (matrix, matrix.t())
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True,
    ) as p:
        for x in pair:
            x.cos()
    path = folder / "cpu.trace.json"
    p.export_chrome_trace(str(path))
    events = json.loads(path.read_text(encoding="utf8"))["traceEvents"]
    ops = [e["args"] for e in events
           if e.get("name") == "aten::cos" and e.get("cat") == "cpu_op"]
    assert len(ops) == 2
    keys = ("Input type", "Input Dims", "Input Strides")
    rows = [{k: e[k] for k in keys} for e in ops]
    for x, row in zip(pair, rows):
        assert row["Input Dims"] == [list(x.size())]
        assert row["Input Strides"] == [list(x.stride())]
    return rows


def fixture(rows, times):
    events = []
    for i, (meta, us) in enumerate(zip(rows, times)):
        for j in range(3):
            uid = 3*i + j + 1
            events.append({"cat": "cpu_op", "name": "aten::cos", "ph": "X",
                           "args": {**meta, "External id": uid}})
            events.append({"cat": "kernel", "ph": "X", "dur": us,
                           "args": {"External id": uid, "device": 0}})
    return {"deviceProperties": [{"id": 0, "name": "Synthetic"}],
            "traceEvents": events}


def main():
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        rows = trace_metadata(folder)
        paths = [folder / f"{k}.json" for k in ("before", "after")]
        for path, times in zip(paths, ((10, 20), (15, 15))):
            path.write_text(json.dumps(fixture(rows, times)), encoding="utf8")
        p = subprocess.run(["node", "cli.mjs", *paths, "--json", "--check"],
                           cwd=root, capture_output=True, text=True, encoding="utf8")
        if not p.stdout:
            raise RuntimeError(p.stderr)
        result = json.loads(p.stdout)
        pairs = [(r["key"]["shape"], r["status"], r["change_pct"])
                 for r in result["rows"]]
        print("CPU metadata + synthetic durations (microseconds):", pairs)
        assert p.returncode == 1 and result["matched"] == 2
        assert sorted((r[1], r[2]) for r in pairs) == [("faster", -25), ("slower", 50)]


if __name__ == "__main__":
    main()
