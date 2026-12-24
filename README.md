# Kernel Delta

A MoonBit library for investigating GPU operator latency regressions. 
The goal is to answer **which input shapes got slower** even when the mix of shapes in a run changes.

## Data contract

Compare two runs by operator, shape, dtype and device. One observation is one invocation.
For repeated observations, use medians. Keep missing cases visible and flag unstable samples.
Never substitute CPU dispatch durations for CUDA time.

Planned inputs include event timing CSV and PyTorch profiler Chrome JSON with external IDs.
The core should work without PyTorch, a GPU or network access. Only the optional capture example needs CUDA.

[Apache-2.0](LICENSE)
