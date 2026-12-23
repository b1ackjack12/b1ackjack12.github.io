---
title: "At batch 1 my tiny IMU model runs 11.7x faster on CPU than on the GPU"
description: "Four model sizes served on ONNX Runtime CPU and PyTorch fp16 GPU at batch 1, 16 and 128. The GPU has a 0.8 ms overhead floor; small models at batch 1 sit under it, and one batch dimension later the GPU wins by up to 62x."
seoTitle: "CPU vs GPU Serving Latency: Where the Crossover Is"
seoDescription: "Four model sizes on ONNX Runtime CPU vs PyTorch fp16 GPU. At batch 1 the tiny IMU model is 11.7x faster on CPU; one batch later, GPU wins 62x."
series: "deployment"
slug: "cpu-vs-gpu-serving-crossover"
date: 2026-09-23
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["deployment", "gpu", "cpu inference", "onnx", "latency"]
---

I've measured [CPU serving](/posts/cpu-inference-threading-measured/) and [GPU batching](/posts/gpu-inference-batching-measured/) in separate posts, which let me avoid the question that decides a deployment: for this specific model, do I need a GPU at all? The usual answer is "GPU is faster, CPU is cheaper", which treats speed as a property of the hardware. It's a property of the pairing. So, the head-to-head: four models (the 0.1M-parameter HAR CNN, the 1.15M SmallResNet, ResNet18, ResNet50), each served both ways at batch sizes 1, 16 and 128. CPU is ONNX Runtime at default settings. GPU is PyTorch fp16 including the host-to-device copy from pinned memory, because production inputs don't start on the GPU.

The GPU timing loop is just:

```python
def bench_gpu(model, shape, batch, n_warm=30, n_runs=300):
    model = model.half().eval().cuda()
    x_host = torch.randn(batch, *shape, pin_memory=True).half()
    with torch.no_grad():
        for _ in range(n_warm):
            model(x_host.to("cuda", non_blocking=True))
        torch.cuda.synchronize()
        ts = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            model(x_host.to("cuda", non_blocking=True))
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(ts))
```

## Who wins at each batch size

| model | batch 1 | batch 16 | batch 128 |
|---|---|---|---|
| HAR CNN (0.1M) | **CPU wins 11.7x** (0.066 vs 0.77 ms) | GPU 1.3x | GPU 8.8x |
| SmallResNet (1.15M) | **CPU wins 1.6x** (0.57 vs 0.91 ms) | GPU 8.9x | GPU 61.8x |
| ResNet18 (11M) | GPU 2.5x | GPU 39.5x | GPU 51.5x |
| ResNet50 (24M) | GPU 2.4x | GPU 39.3x | GPU 38.8x |

Look at the batch-1 GPU column for the two small models: 0.77 ms and 0.91 ms, nearly the same number for models that differ 10x in size. At this scale the GPU isn't computing, it's doing overhead (kernel launches, the H2D copy, synchronization), and on my machine that has a floor around 0.8 ms no matter how little work follows. The HAR model's whole forward pass costs 0.066 ms on a CPU, so the GPU loses by an order of magnitude before its first kernel finishes queuing. [Quantize the model to int8](/posts/ort-graph-optimization-levels/) and CPU's margin stretches to nearly 30x. The rule is mechanical: if your model's CPU batch-1 latency is under the GPU's overhead floor, the GPU cannot win that workload. A better card doesn't help; it accelerates the part that was never the bottleneck.

![A tiny package being loaded onto a massive cargo freighter whose loading crane takes longer than a bicycle courier who has already delivered it](./figure-1.jpg)

## One batch dimension flips every row

The same HAR model that beat the GPU at batch 1 loses at batch 16 and loses 8.8x at batch 128. Notice how the GPU wins: its latency barely moves (0.77 → 0.54 → 0.61 ms) while CPU time grows linearly with work. The overhead floor doesn't shrink, it amortizes: 128 inputs divide the fixed cost by 128 and the compute finally dominates. SmallResNet makes the same point louder: a 62x GPU win at batch 128, from a model that CPU served faster at batch 1. "Faster on GPU" only means anything with a batch size attached.

So the deployment question is about your traffic, not your model. Online serving of single sensor windows, one prediction per device per moment, is a batch-1 workload, and for my HAR model the right hardware is the CPU it's already on: faster, simpler, no CUDA driver in the container, no GPU on the bill. Offline scoring, backfills, anything where requests can pool for a few milliseconds, is a batched workload, and there the GPU is worth 9–62x even for tiny models. The [threading post's](/posts/cpu-inference-threading-measured/) results compose with this: single-threaded CPU sessions for batch 1, dynamic batching onto a GPU for throughput. The worst configuration is a big model on CPU (ResNet50 at batch 128: 1.7 seconds per batch) or a tiny model on GPU, each paying for the other's hardware.

Caveats: one desktop CPU, one consumer GPU, PyTorch eager fp16 rather than TensorRT. A serving-optimized runtime would lower the GPU floor somewhat, but not remove it, and my smallest model sits well under it.

## References

- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
- [ONNX Runtime documentation, Thread management](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)
- [He et al., Deep Residual Learning for Image Recognition (2015)](https://arxiv.org/abs/1512.03385)
- [PyTorch, Start Locally (install matrix for CUDA builds)](https://pytorch.org/get-started/locally/)
