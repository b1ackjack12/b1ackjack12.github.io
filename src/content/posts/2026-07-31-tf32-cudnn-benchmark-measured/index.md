---
title: "cudnn.benchmark bought 3%; the conv TF32 flag nobody sets bought 22%"
description: "cudnn.benchmark and TF32 timed on an RTX 4080 Super. TF32 matmul: 1.47x with 340x the numerical error. cudnn.benchmark: 1.03x on a ResNet18 step. The default-on cudnn.allow_tf32 did most of the work."
seoTitle: "cudnn.benchmark and TF32 Measured on an RTX 4080"
seoDescription: "The famous flag bought 3%, the flag nobody mentions was already on, and TF32's numerical error is 340x larger. Timed on an RTX 4080."
series: "pytorch-performance"
slug: "tf32-cudnn-benchmark-measured"
date: 2026-07-31
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "performance", "cuda", "gpu", "deep-learning"]
---

There's a pair of lines near the top of every PyTorch performance checklist:

```python
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")   # allow TF32
```

Free speed, supposedly. I've pasted these into scripts for years without checking what they were worth, so I timed them: PyTorch 2.6.0, RTX 4080 Super, median of 50 timed iterations after warmup, `torch.cuda.synchronize()` around everything. The timing helper is just:

```python
def time_op(fn, n_warm=10, n_runs=50):
    for _ in range(n_warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))
```

The results reordered my ranking of these flags almost completely.

## TF32 on matmul: real, but count the digits

TF32 is Ampere-and-later NVIDIA hardware running float32 matrix math through tensor cores with a truncated 10-bit mantissa: float32's range, roughly half its precision, in exchange for throughput. PyTorch keeps it off for matmul by default; `torch.set_float32_matmul_precision("high")` turns it on.

On an 8192×8192 matmul: 31.9 ms in true fp32, 21.7 ms with TF32, a 1.47x speedup. Real and repeatable, and a long way from the "up to 8x" tensor-core marketing, which describes dense tensor-core utilization against a weak baseline rather than a real workload against cuBLAS's already good fp32 kernels.

The cost side, which the checklists skip: I compared both modes against a float64 reference on a 2048×2048 matmul. Max absolute error was 2.1e-4 for fp32 and 7.1e-2 for TF32, 340x larger. Before that alarms you, scale it: the reference values averaged ~36 in magnitude, so TF32's worst case is roughly 0.2% relative error, which years of mixed-precision training practice says networks don't mind. But that's a statement about training loss, not about an iterative solver or unit tests with `atol=1e-5` that start failing after someone adds one line to the top of the script. I've [written before about proxy metrics lying in both directions](/posts/why-perplexity-is-a-vanity-metric-for-llm-evaluation/); a 340x error blowup that usually doesn't matter is that shape of fact. Know which case you're in.

## cudnn.benchmark: 3%

`cudnn.benchmark = True` tells cuDNN to time every available convolution algorithm for your exact shapes the first time it sees them, then use the winner. The checklist promise is a significant speedup for any conv net with fixed input sizes.

Measured on a ResNet18 training step (forward + backward + step, batch 32 at 224×224, TF32 fully off to isolate the flag): 21.40 ms without, 20.87 ms with. A 1.03x speedup. Three percent, on the most conv-heavy mainstream architecture there is. My guess is that cuDNN's default heuristics have become good at picking algorithms for common shapes on recent hardware, so exhaustive search has little left to find. The flag's reputation came from older cuDNN versions and stranger convolution configurations.

The trade for that 3% isn't free, and I measured it too. With `benchmark=True`, every new input shape triggers re-tuning. Feeding the same network five different image sizes, the first forward pass at each new size cost 103–137 ms against 5.2 ms steady-state. A 20-26x penalty per shape, once each. Harmless for a classifier trained at fixed resolution; bad for detection pipelines with dynamic resizing, audio models with variable-length windows, or [the kind of bucketed sensor batches I deal with](/posts/preparing-imu-sensor-data-for-deep-learning/). If your shapes vary a lot, this flag can make the pipeline slower.

![A bar chart contrast: a tiny 3 percent gain bar next to a towering per-shape retuning cost bar](./figure-1.jpg)

## The flag that was already on

This is the asymmetry that surprised me most. TF32 for matmul is off by default and on every checklist. TF32 for convolutions, `torch.backends.cudnn.allow_tf32`, is on by default and on no checklist I've seen.

Same ResNet18 training step: conv TF32 off, 21.40 ms; conv TF32 on, 17.61 ms, a 1.22x speedup. Seven times the benefit of the famous flag, from a setting most people never consciously enabled. Two consequences. If you've ever benchmarked "pure fp32" conv training on Ampere or newer hardware, you probably measured TF32 without knowing it. And if you're debugging a numerical discrepancy between GPU and CPU conv outputs, this default belongs on the suspect list.

Stacked together on this workload: all flags off, 21.40 ms; everything on, 17.61 ms. About 1.2x end to end, nearly all of it from the default-on flag, a rounding error from the famous one, and nothing from the matmul flag because ResNet18's time is in convolutions. Matmul TF32 pays off in transformer-shaped models, not conv-shaped ones. Which flag matters depends on the architecture, not the checklist.

## What goes at the top of my scripts now

`set_float32_matmul_precision("high")` goes in by default for training, and gets flipped to `"highest"` the moment I'm chasing a numerical discrepancy; it's one line, and [I've already been burned](/posts/quantizing-onnx-models-in-practice/) by assuming precision changes are free. `cudnn.benchmark` goes in only for fixed-shape training, without expectations, because on this hardware it's a 3% flag with a 130-millisecond-per-shape cost. And `cudnn.allow_tf32` I leave alone but now know about, which was the part that was missing.

A caveat: this is one GPU, one PyTorch build, one architecture. The checklists aren't wrong so much as out of date for this hardware. Checking took one afternoon.

## References

- [PyTorch documentation, CUDA semantics (TF32, cuDNN settings)](https://pytorch.org/docs/stable/notes/cuda.html)
- [He et al., Deep Residual Learning for Image Recognition (2015)](https://arxiv.org/abs/1512.03385)
- [PyTorch, Start Locally (install matrix for CUDA builds)](https://pytorch.org/get-started/locally/)
