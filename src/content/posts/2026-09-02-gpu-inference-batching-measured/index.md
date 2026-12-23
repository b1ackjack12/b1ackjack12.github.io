---
title: "Batch 1 used 8% of my GPU, and the biggest batch was rarely the fastest"
description: "Batch size swept from 1 to 256 over three model sizes, fp32 and fp16, on an RTX 4080 SUPER. The first eight images are free, fp16 is slower than fp32 until batch 16, and peak throughput for the ResNets sits at batch 16 to 64."
seoTitle: "GPU Inference Batching Curve: Batch 1 to 256, fp32 and fp16"
seoDescription: "Batch size swept 1 to 256 over three model sizes on an RTX 4080 SUPER. The first eight images are free and fp16 is slower until batch 16."
series: "deployment"
slug: "gpu-inference-batching-measured"
date: 2026-09-02
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["gpu", "deployment", "performance", "pytorch", "inference"]
---

In an [earlier post](/posts/cpu-inference-threading-measured/) I measured how CPU inference should divide its cores. This is the GPU-side version of the same question: when requests hit a GPU model server, how many should you group into a batch? Everyone knows the direction of the answer, batching amortizes overhead up to a point. What I wanted was the shape: where the free lunch ends, where the knee is, and what batch 1, the default of every "wrap the model in FastAPI" tutorial, costs. Three model sizes (my CIFAR-scale SmallResNet at 32×32, ResNet18 and ResNet50 at 224×224), batches 1 through 256, fp32 and fp16, with the H2D copy from pinned memory included because real requests arrive over the wire.

The timing loop is just:

```python
def bench(model, res, batch, half, n_warm=30, n_iter=200):
    model = model.half() if half else model.float()
    model.eval().cuda()
    x_host = torch.randn(batch, 3, res, res, pin_memory=True)
    if half:
        x_host = x_host.half()
    with torch.no_grad():
        for _ in range(n_warm):
            model(x_host.to(device, non_blocking=True))
        torch.cuda.synchronize()
        ts = []
        for _ in range(n_iter):
            t0 = time.perf_counter()
            model(x_host.to(device, non_blocking=True))
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
    med = float(np.median(ts)) * 1e3  # ms per batch
    return med, batch / (med / 1e3)  # ms, img/s
```

## The flat zone

Median wall time per batch, fp32:

| batch | SmallResNet | ResNet18 | ResNet50 |
|---|---|---|---|
| 1 | 0.67 ms | 2.13 ms | 4.98 ms |
| 4 | 0.67 ms | 1.89 ms | 5.06 ms |
| 8 | 0.66 ms | 1.91 ms | 4.58 ms |
| 16 | 0.72 ms | 2.95 ms | 8.07 ms |
| 32 | 0.67 ms | 5.53 ms | 18.04 ms |

For ResNet50, a batch of eight takes the same time as a batch of one, so the second through eighth images are free. SmallResNet's flat zone extends to batch 32; thirty-two CIFAR images cost what one costs. At these sizes the GPU is mostly waiting on kernel launches and memory latency, and extra images ride along in the gaps. A server running these models one request at a time is spending its wall-clock on overhead.

## The knee, and the decline after it

Push batch size past the flat zone and throughput climbs until the GPU saturates:

| model, precision | batch 1 | peak throughput | batch-1 utilization |
|---|---|---|---|
| SmallResNet fp32 | 1,499 img/s | 82,246 img/s (b128) | **1.8%** |
| SmallResNet fp16 | 1,117 img/s | 139,589 img/s (b256) | 0.8% |
| ResNet18 fp32 | 469 img/s | 5,782 img/s (b32) | **8.1%** |
| ResNet18 fp16 | 388 img/s | 9,895 img/s (b64) | 3.9% |
| ResNet50 fp32 | 201 img/s | 1,982 img/s (b16) | **10.1%** |
| ResNet50 fp16 | 158 img/s | 3,535 img/s (b32) | 4.5% |

The last column is the headline: batch-1 serving uses between 1% and 10% of what the same card delivers at its best batch. A 4080 SUPER serving ResNet18 one request at a time is, in effect, a twelfth of a GPU.

What I hadn't expected is that for the two 224×224 models peak throughput happens at moderate batches, 16 to 64, and then declines. ResNet50 fp32 drops from 1,982 img/s at batch 16 to 1,546 at batch 256, a 22% loss for going bigger; ResNet18 fp32 loses 17% between batch 32 and 256. My guess is cache thrashing once the GPU is saturated, though I haven't profiled it. "Crank the batch until OOM", my default for offline jobs, lands past the optimum. The biggest batch was the fastest only for SmallResNet in fp16.

![A cargo ship being loaded far past its efficient waterline while smaller, faster boats depart fully loaded](./figure-1.jpg)

## fp16 at small batches

At batch 1, fp16 was slower than fp32 for all three models: 21% slower for ResNet18 (2.58 vs 2.13 ms), 27% for ResNet50, 34% for SmallResNet. Below batch 16 there isn't enough arithmetic to feed the tensor cores, and the fp16 kernel plumbing costs more than the math saves, the same kernel-selection problem that made [fp16 lose to fp32 under channels_last](/posts/channels-last-memory-format-measured/) during training. The crossover sits around batch 16, and past it fp16 pays properly: 1.7x peak throughput on all three models, on top of halved memory.

So fp16 at batch 1 is a small loss and fp16 at batch 32 and up is the biggest single win in these tables. If you're latency-bound at tiny batches, stay in fp32 and spend the effort getting the batch up instead.

## What that means for serving

For ResNet18 fp16, batch 32 costs 3.37 ms of compute, so a dynamic batcher that waits a few milliseconds to fill a batch turns 388 img/s into 9,489, a 24x capacity gain, for single-digit added latency. That is the whole trick behind dynamic batching in inference servers, and you don't need their scale for it to pay: the gap between "one request, one forward pass" and "wait 5 ms, batch what arrived" is the difference between twenty GPUs and one.

All of this is from one machine (RTX 4080 SUPER, torch 2.6, cudnn.benchmark on, medians of 200 runs), and the knees will sit elsewhere on other hardware. The shape should carry, and the sweep takes three minutes: batch until per-batch latency stops being flat, check whether you've crossed the fp16 crossover, and stop before the decline.

## References

- [PyTorch tutorial, Channels Last Memory Format](https://pytorch.org/tutorials/intermediate/memory_format_tutorial.html)
- [He et al., Deep Residual Learning for Image Recognition (2015)](https://arxiv.org/abs/1512.03385)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
- [PyTorch, Start Locally (install matrix for CUDA builds)](https://pytorch.org/get-started/locally/)
