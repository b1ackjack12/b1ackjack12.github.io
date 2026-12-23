---
title: "fp16 autocast: 1.6x faster, 40% less memory, and 0.35% of gradients underflow"
description: "fp16 and bf16 autocast timed on a ResNet18 training step on an RTX 4080 Super, 1.5 to 1.7x faster and 38 to 42% less peak memory. On a real trained CNN, 0.35% of nonzero gradients sit below the fp16 floor."
seoTitle: "PyTorch Autocast Measured: 1.6x Faster, 40% Less Memory"
seoDescription: "fp16 and bf16 autocast timed on a ResNet18 training step, plus a count of how many real gradients underflow to zero: the reason GradScaler exists."
series: "pytorch-performance"
slug: "mixed-precision-autocast-in-practice"
date: 2026-08-03
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "mixed-precision", "performance", "gpu", "deep-learning"]
---

In [an earlier post](/posts/tf32-cudnn-benchmark-measured/) I timed the two "free speedup" flags and ended with a ResNet18 training step at 17.6 ms: TF32 convolutions, tuned cuDNN algorithms, everything the checklists promise. But TF32 is only half of the idea: the tensors are still float32 in memory, only the multiply runs with a shorter mantissa. The full version is `torch.autocast`, which stores activations in 16 bits and decides per op which precision to use. So that was the next thing to time.

Setup as before: PyTorch 2.6.0, RTX 4080 Super, ResNet18 training step (forward, backward, optimizer step) at 224×224, median of 50 iterations after warmup, peak memory from `torch.cuda.max_memory_allocated()`. The baseline already has the earlier flags on, so every gain below stacks on top of TF32.

## The table

| batch | fp32 (TF32 on) | bf16 autocast | fp16 autocast |
|---|---|---|---|
| 32 | 17.4 ms / 776 MB | 11.6 ms / 485 MB | 10.8 ms / 485 MB |
| 128 | 75.8 ms / 2831 MB | 47.5 ms / 1638 MB | 43.8 ms / 1640 MB |

Speed: 1.5–1.7x on top of the TF32 baseline, growing slightly with batch size, with fp16 a few percent ahead of bf16. Chained with the earlier numbers, the distance from "no flags" to "fp16 autocast" on this workload is almost exactly 2x, and unlike the 3% from `cudnn.benchmark`, this one is worth having.

Memory is arguably the bigger result: 38–42% less peak memory, because activations, which dominate training memory at these batch sizes, are now half the bytes. In practice that's the difference between batch 128 fitting comfortably and batch 256 being possible at all. I've often wanted mixed precision more for the headroom than for the milliseconds.

## The three lines everyone copies

Every AMP example carries the same extra lines, and I typed them for years without checking why:

```python
scaler = torch.amp.GradScaler("cuda")

with torch.autocast("cuda", dtype=torch.float16):
    loss = F.cross_entropy(model(x), y)
scaler.scale(loss).backward()
scaler.step(opt)
scaler.update()
```

The stated reason: small gradients underflow to zero in fp16, so the loss is multiplied by a large factor before backward (pushing gradients up into representable range) and unscaled before the optimizer step. Fine. But how many gradients actually underflow on a real model? I'd never seen that number, so I produced it.

I took the FashionMNIST CNN [from the quantization post](/posts/quantizing-onnx-models-in-practice/), ran a training batch through it, and checked every nonzero gradient against fp16's smallest representable magnitude:

```python
grads = torch.cat([p.grad.flatten() for p in model.parameters()])
nz = grads[grads != 0]
absg = nz.abs()
fp16_min_subnormal = 2.0 ** -24  # ~5.96e-8
under = (absg < fp16_min_subnormal).float().mean().item()
under_scaled = (absg * 65536 < fp16_min_subnormal).float().mean().item()
```

There were 267,787 nonzero gradient values; the floor is about 6e-8. The median gradient was 8.3e-4, comfortably safe. But the distribution has a long tail: 0.35% of the gradients were below the fp16 floor and would have silently become zero. One value in every ~300, on a healthy, converged, unremarkable model. With the scaler's default loss scale of 65536 applied, that fraction dropped to 0.0004%, one in 250,000.

Whether losing 0.35% of gradients actually hurts convergence depends on the model and on where those tiny gradients live. Early layers of deep networks are the classic casualty, and the failure is gradual degradation, not a crash. That's what makes it nasty: [I've written about noisy, hard-to-attribute accuracy differences before](/posts/batch-level-gpu-augmentation-accuracy/), and an unscaled fp16 run losing half a point would look exactly like bad luck. The boilerplate is cheap insurance against a bug you'd never trace.

![A river of gradient particles flowing through a narrow gate, the smallest particles falling through a grate below, while a magnifying lens labeled with a scale factor lifts them safely over](./figure-1.jpg)

## bf16: the same speedup without the scaler

bfloat16 spends its 16 bits differently. It keeps float32's full exponent range and gives up mantissa instead, so it can represent magnitudes down to ~1e-38 (and subnormals far below), gradient underflow is effectively impossible, and the scaler becomes unnecessary. The autocast line changes to `dtype=torch.bfloat16` and the other three lines go away.

What you pay: 8 bits of mantissa versus fp16's 11, so coarser precision per value, and in my timings about 7–8% less speed than fp16 on this GPU. What you get: no scaler state, no skipped steps when the scaler backs off, one less moving part when something diverges.

My default after this: bf16 for training on hardware that supports it well (Ampere and later), fp16 plus scaler when I need the last few percent or when a target platform prefers fp16. If you inherit code with fp16 and no scaler, now you know roughly what's leaking: about one gradient in three hundred.

## One small thing on the way out

The `GradScaler` line in my first draft used the spelling every old tutorial uses, `torch.cuda.amp.GradScaler()`, and PyTorch 2.6 answered with a deprecation warning pointing to `torch.amp.GradScaler("cuda")`. Trivial to fix. The numbers in this post will age the same way; the script is thirty lines and takes two minutes to rerun.

## References

- [PyTorch documentation, Automatic Mixed Precision (torch.amp)](https://pytorch.org/docs/stable/amp.html)
- [PyTorch documentation, CUDA semantics (TF32, cuDNN settings)](https://pytorch.org/docs/stable/notes/cuda.html)
- [He et al., Deep Residual Learning for Image Recognition (2015)](https://arxiv.org/abs/1512.03385)
- [PyTorch, Start Locally (install matrix for CUDA builds)](https://pytorch.org/get-started/locally/)
