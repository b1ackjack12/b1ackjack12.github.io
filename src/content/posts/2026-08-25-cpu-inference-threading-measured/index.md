---
title: "Eight single-threaded onnxruntime sessions beat the all-cores default by 1.7x"
description: "Latency against intra_op_num_threads for a 103 KB, a 374 KB and a 43 MB model, then one default session against eight single-threaded ones: 1.7x the throughput from the same CPU."
seoTitle: "ONNX Runtime CPU Inference Threading, Measured"
seoDescription: "Latency vs thread count for a 103 KB and a 43 MB model, then eight single-threaded sessions against one default session: 1.7x the throughput."
series: "deployment"
slug: "cpu-inference-threading-measured"
date: 2026-08-25
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["onnx", "deployment", "performance", "cpu", "edge computing"]
---

When I [quantized the HAR model](/posts/har-model-to-int8-onnx/) and reported 0.033 ms per inference, I skipped one detail: onnxruntime's default is to parallelize each single inference across every core in the machine. My desktop has 8 physical cores (16 logical), so that 0.033 ms was sixteen threads' worth of coordination for a 103 KB model. An inference server's thread configuration decides how many requests a box actually serves, and an edge device sharing its CPU with the rest of the firmware cares even more. So I measured latency against `intra_op_num_threads` for a small, a smaller and a big model, plus one serving experiment that changed how I'd configure this in production.

The timing function is this:

```python
def bench(path, shape, threads, n_warm=50, n_runs=500):
    so = ort.SessionOptions()
    if threads is not None:
        so.intra_op_num_threads = threads
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    x = np.random.randn(*shape).astype(np.float32)
    for _ in range(n_warm):
        sess.run(None, {"input": x})
    ts = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(None, {"input": x})
        ts.append((time.perf_counter() - t0) * 1e3)
    ts = np.array(ts)
    return float(np.median(ts)), float(np.percentile(ts, 99))
```

## Latency against thread count

Batch 1, medians over 500 runs, p99 in parentheses:

| threads | HAR fp32 (374 KB) | HAR int8 (103 KB) | ResNet18 fp32 (43 MB) |
|---|---|---|---|
| 1 | 0.103 (0.157) | 0.038 (0.080) | 28.61 (29.49) |
| 2 | 0.067 (0.106) | 0.032 (0.059) | 14.81 (23.26) |
| 4 | 0.061 (0.165) | **0.027** (0.046) | 11.67 (13.05) |
| 8 | **0.056** (0.137) | 0.034 (0.082) | **6.51** (13.21) |
| 16 | 0.066 (**0.270**) | 0.034 (**0.108**) | 6.40 (**17.23**) |
| default | 0.061 (0.112) | 0.031 (0.043) | 6.45 (7.14) |

Three findings, in increasing order of how much they changed my mind.

First, the big model scales the way the textbook says: ResNet18 gains 4.4x from eight threads, real but half of the ideal 8x, because convolution kernels don't partition for free. Going from 8 threads to 16 buys nothing at the median. My 16 "CPUs" are 8 physical cores with hyperthreading, and two hyperthreads sharing one core's execution units don't help math-dense kernels. I've pasted logical core counts into thread configs myself.

Second, the tiny models do benefit from threading. I expected pure overhead and measured a real 1.4–1.8x from a few threads. But the winning count is small (4 for the int8 model) and past it the p99 gets worse. At 16 threads the int8 model's tail latency is 2.3x its 4-thread tail; the fp32 model's p99 more than doubles versus 2 threads. For a 0.03-ms model, sixteen threads is a synchronization lottery run 30,000 times a second.

Third, the default configuration is a reasonable single-stream choice for every model here. If you run one inference at a time and want it fast, the default is within noise of the best fixed setting. The cost shows up when requests arrive concurrently.

## One big session against eight small ones

A serving box runs as many inferences as arrive. So: HAR int8 model, three seconds of saturated load, one default session against eight sessions pinned to one thread each.

| configuration | throughput |
|---|---|
| 1 session, default threading | 30,376 inf/s |
| 1 session, 1 thread | 20,320 inf/s |
| 8 sessions × 1 thread | **51,361 inf/s** |
| 16 sessions × 1 thread | 51,949 inf/s |

Same silicon, 1.7x the throughput, from turning intra-op parallelism off and letting concurrency live at the request level instead. The mechanism is the overhead visible in the first table: splitting one 0.03-ms inference across cores means fork/join synchronization per layer per request, pure loss when independent requests could have used the cores with no coordination. Sixteen single-threaded sessions add nothing over eight; physical cores are the wall again.

![Eight small independent bakery ovens each baking one loaf, out-producing one giant oven where eight bakers coordinate elaborately over a single loaf](./figure-1.jpg)

For edge work the single-threaded configuration also has the smallest and most predictable footprint: no thread pool waking up all cores for every 0.038-ms inference, which on battery is energy, and no p99 penalty. One thread was never the fastest single-stream option in the table above. It's still what I'd flash onto a device.

## What I wrote down

For a single interactive stream on a big model: threads = physical cores, and stop there. Logical cores bought 0.1 ms of median and 4 ms of p99 here. For small models: 2–4 threads, and the tail gets worse past that. For anything serving concurrent requests: one thread per session, one session per physical core, and take the 1.7x. Intra-op parallelism is a latency tool, not a throughput tool.

A few caveats: one CPU (8-core Zen 4), onnxruntime 1.20, batch 1, models from earlier posts. The ratios will move on your hardware. But "default = all cores" was chosen for a benchmark that isn't your workload. The sweep takes fifteen minutes, and mine paid off seventy percent.

## References

- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
- [ONNX Runtime documentation, Thread management](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)
- [ONNX Runtime documentation](https://onnxruntime.ai/docs/)
- [He et al., Deep Residual Learning for Image Recognition (2015)](https://arxiv.org/abs/1512.03385)
