---
title: "channels_last: 1.4x faster in bf16, 4x slower in fp16 on the same RTX 4080"
description: "The channels_last memory format timed on a ResNet18 training step. bf16 got 22 to 36% faster as documented; fp16 training went 3.7 to 4.1x slower on this stack while fp16 inference got faster."
seoTitle: "channels_last in PyTorch: Faster in bf16, 4x Slower in fp16"
seoDescription: "The memory-format one-liner worked as documented with bfloat16 and backfired with float16 on the same GPU. Timings, forward/backward split, gotchas."
series: "pytorch-performance"
slug: "channels-last-memory-format-measured"
date: 2026-08-04
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "performance", "gpu", "mixed-precision", "deep-learning"]
---

I've been working through the standard PyTorch performance checklist on my own machine, [cuDNN and TF32 flags](/posts/tf32-cudnn-benchmark-measured/) first, then [autocast](/posts/mixed-precision-autocast-in-practice/). One classic line was left:

```python
model = model.to(memory_format=torch.channels_last)
x = x.to(memory_format=torch.channels_last)
```

PyTorch stores image tensors as NCHW by default: all of channel 0's pixels, then channel 1's. Tensor cores prefer the interleaved NHWC layout, where each pixel's channels sit together, and `channels_last` gives you NHWC without changing the logical shape. Same indices, different bytes underneath. The docs promise meaningful speedups for convnets with mixed precision. Same ResNet18 training step as before, RTX 4080 Super, PyTorch 2.6.0, median of 50 iterations.

This turned out to be the strangest table of the series.

## The table with a hole in it

Training step (forward + backward + optimizer), with and without `channels_last`:

| batch | precision | NCHW | channels_last | verdict |
|---|---|---|---|---|
| 32 | fp32 | 17.2 ms | 50.8 ms | **3.0x slower** |
| 32 | bf16 | 11.1 ms | 9.1 ms | 1.22x faster |
| 32 | fp16 | 10.9 ms | 40.3 ms | **3.7x slower** |
| 128 | fp32 | 77.1 ms | 245.4 ms | **3.2x slower** |
| 128 | bf16 | 47.2 ms | 34.8 ms | 1.36x faster |
| 128 | fp16 | 42.5 ms | 172.5 ms | **4.1x slower** |

The bf16 rows are the documentation coming true: 22–36% faster from one line, on top of what the previous two posts already got. All together (TF32, autocast, channels_last, all in bf16) the batch-128 training step went from 75.8 ms to 34.8 ms, 2.2x total for four lines of code.

The fp32 rows going backwards is at least a known caveat: without tensor-core kernels to exploit the layout, you pay transposition costs for nothing. The docs quietly assume mixed precision, and ignoring that triples the step time.

The fp16 rows are the hole. fp16 with `channels_last` is the canonical combination, the pairing NVIDIA's tensor-core guides are written around, and on my stack it trains four times slower than plain NCHW fp16. Not noise: 42.5 ms to 172.5 ms.

## Localizing it

My first suspicion was the backward pass, since inference-only numbers looked healthy. So I timed forward and backward separately for fp16, batch 32:

| | forward | backward |
|---|---|---|
| NCHW | 3.9 ms | 7.1 ms |
| channels_last | 14.9 ms | 23.2 ms |

Both halves fall off the same cliff, but only when gradients are in play. Under `torch.inference_mode()`, the same model and input in fp16 + `channels_last` was faster than NCHW (2.46 vs. 3.00 ms at batch 32), as advertised. Same tensors, same layout, same GPU; the only difference is whether autograd is recording. That points at cuDNN picking a bad algorithm for NHWC fp16 convolutions in the training graph on this stack. `benchmark=True` was on and warmed up, so it isn't the autotuner being cold. I haven't dug further than that.

The scope is narrow: one GPU, one PyTorch build (2.6.0+cu126), one OS, one architecture. I'm not claiming fp16 + channels_last is broken in general. bf16 on the same machine behaves perfectly, which suggests a specific kernel-selection gap rather than anything fundamental. But that's the kind of gap that never shows up in documentation or tutorials, and here it inverts the standard advice: the canonical recipe would have quadrupled my training time, and the "second choice" dtype is the one that delivers.

![A fork in a glowing racetrack: one lane smooth and fast, the parallel lane of the same track full of hidden speed bumps](./figure-1.jpg)

## Two layout gotchas

While setting up the benchmark I also confirmed two behaviors that make `channels_last` a mild footgun even when it's fast. The probe is at the end of the script:

```python
x = torch.randn(8, 3, 32, 32, device="cuda").to(memory_format=torch.channels_last)
y = x * 2 + 1
z = torch.cat([x, x], dim=1)
print(f"x is channels_last: {x.is_contiguous(memory_format=torch.channels_last)}", flush=True)
print(f"x*2+1 stays channels_last: {y.is_contiguous(memory_format=torch.channels_last)}", flush=True)
print(f"cat result channels_last: {z.is_contiguous(memory_format=torch.channels_last)}", flush=True)
print(f".view on channels_last fails: ", end="", flush=True)
try:
    x.view(8, -1)
    print("no error", flush=True)
except RuntimeError as e:
    print(f"RuntimeError: {str(e)[:80]}", flush=True)
```

First, the format spreads by design: elementwise math, `cat` and most ops preserve channels-last-ness, so one converted input converts everything downstream. That's how it's meant to work, but a stray converted tensor from a cache or a preprocessing step can flip layouts deep in a pipeline with no visible change in shapes or values.

Second, `.view()` on a channels-last tensor can refuse outright: `RuntimeError: view size is not compatible with input tensor's size and stride`. Code that flattens feature maps with `x.view(n, -1)`, including some of mine, breaks the moment its input goes NHWC. `reshape()` or `flatten()` handle it, at the cost of a copy when needed.

## Where this leaves the checklist

For my own training runs: bf16 + channels_last is now the default. It stacked another 1.2–1.4x on top of autocast and it avoids both the fp16 scaler machinery and whatever kernel problem fp16 NHWC hits here. `channels_last` in fp32 stays off. And fp16 + channels_last, the combination every tensor-core guide leads with, goes in the same bin as `cudnn.benchmark` from the [earlier post](/posts/tf32-cudnn-benchmark-measured/): advice that was presumably true on the hardware it was written on, and that nobody re-checked. Four flags in, the pattern is consistent: the older and more canonical the performance advice, the more it needs timing on your actual stack first.

## References

- [PyTorch documentation, Automatic Mixed Precision (torch.amp)](https://pytorch.org/docs/stable/amp.html)
- [PyTorch tutorial, Channels Last Memory Format](https://pytorch.org/tutorials/intermediate/memory_format_tutorial.html)
- [PyTorch documentation, CUDA semantics (TF32, cuDNN settings)](https://pytorch.org/docs/stable/notes/cuda.html)
- [PyTorch, Start Locally (install matrix for CUDA builds)](https://pytorch.org/get-started/locally/)
