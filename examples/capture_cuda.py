"""Compare PyTorch's Mish with its decomposed form using CUDA events.

This optional example only uses generated inputs. No account or remote service.
"""
import csv
from pathlib import Path
import sys

import torch
from torch.nn import functional as F


def eager(x):
    return x * torch.tanh(F.softplus(x))


@torch.inference_mode()
def capture(output):
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for this optional example")
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    rows = [[], []]
    functions = (eager, F.mish)
    repeats = 20
    for height, width in [(64, 128), (512, 1024), (4096, 1024)]:
        x = torch.randn(height, width, device="cuda", dtype=torch.float32)
        torch.testing.assert_close(eager(x), F.mish(x), atol=2e-6, rtol=2e-5)
        for _ in range(30):
            for fn in functions:
                fn(x)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for trial in range(17):
            # Alternate order to reduce sensitivity to clock drift.
            for i in (trial % 2, 1 - trial % 2):
                fn = functions[i]
                start.record()
                for _ in range(repeats):
                    fn(x)
                end.record()
                end.synchronize()
                us = 1000 * start.elapsed_time(end) / repeats
                rows[i].append(["mish", f"{height}x{width}", "f32", "local-gpu", f"{us:.6f}", "us"])
    for name, values in zip(("decomposed", "fused"), rows):
        with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["op", "shape", "dtype", "device", "time", "unit"])
            writer.writerows(values)
        print(f"{name}: {len(values)} event samples")


if __name__ == "__main__":
    capture(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("private"))
