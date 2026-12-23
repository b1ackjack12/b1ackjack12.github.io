---
title: "ONNX Runtime's optimization levels: int8 needs fusion, ResNet18 needs layout"
description: "Four ORT graph optimization levels on three CPU models, batch-1 latency over 500 runs. The int8 model is slower than fp32 until the extended pass fuses it; ResNet18 gets 35% from layout and about 1% from fusion."
seoTitle: "ONNX Runtime Graph Optimization Levels, Measured"
seoDescription: "Across three models: int8 is a 3.4x win that collapses if optimization is off, ResNet18 gets 35% from layout and almost nothing from fusion."
series: "deployment"
slug: "ort-graph-optimization-levels"
date: 2026-09-22
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["onnx", "onnxruntime", "deployment", "cpu inference", "optimization"]
---

ONNX Runtime has a `graph_optimization_level` knob with four settings (disable, basic, extended, all) and it defaults to all, which is why nobody looks at it. I wanted to look anyway, for the same reason as [the threading post](/posts/cpu-inference-threading-measured/): the models I deploy are nothing like the models in vendor benchmarks. So: my three standing CPU models, the tiny HAR fp32 network (374 KB), [its static-int8 sibling](/posts/har-model-to-int8-onnx/) (103 KB), and ResNet18 (43 MB), at every level, with batch-1 latency over 500 runs, node counts of the optimized graph, and session startup cost.

The measurement per level is:

```python
def bench(path, shape, level, tag, n_warm=50, n_runs=500):
    so = ort.SessionOptions()
    so.graph_optimization_level = level
    opt_path = os.path.join(OPT_DIR, f"{tag}.onnx")
    so.optimized_model_filepath = opt_path
    t0 = time.perf_counter()
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    init_s = time.perf_counter() - t0
    n_nodes = len(onnx.load(opt_path).graph.node)
    x = np.random.randn(*shape).astype(np.float32)
    for _ in range(n_warm):
        sess.run(None, {"input": x})
    ts = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(None, {"input": x})
        ts.append((time.perf_counter() - t0) * 1e3)
    return init_s, n_nodes, float(np.median(ts)), float(np.percentile(ts, 99))
```

## Three models, three different stories

| level | HAR int8 (34 nodes) | ResNet18 fp32 (65 nodes) | HAR fp32 (11 nodes) |
|---|---|---|---|
| disable | 0.089 ms (34 nodes) | 9.95 ms (65 nodes) | 0.066 ms (11) |
| basic | 0.089 ms (34) | 9.93 ms (49) | 0.063 ms (11) |
| extended | 0.042 ms (10) | 9.84 ms (40) | 0.047 ms (8) |
| all | **0.026 ms (12)** | **6.37 ms (25)** | 0.058 ms (8) |

The int8 column is the dramatic one, and its top row is the finding I'd lead with: an int8 model with graph optimization disabled runs slower than the fp32 model it was quantized from, 0.089 ms against 0.066. Quantized graphs are full of QLinear operators and quantize/dequantize pairs that only pay off once the extended pass fuses them into integer kernels (34 nodes collapse to 10 and latency halves). Before that pass, quantization is a pessimization. If a wrapper lowers the optimization level "for compatibility", and some do, you silently get int8 accuracy loss at worse-than-fp32 speed.

ResNet18 tells the opposite story. The basic and extended passes remove twenty-five nodes' worth of Conv+BN foldings and activation fusions, the optimizations everyone can name, and buy a combined one percent. The jump to all, which on CPU triggers the NCHWc layout transformation (rewriting the graph into a cache-friendly blocked memory format), buys 35% in one step. Node count drops from 65 to 25 across the levels, but nodes removed and milliseconds saved barely correlate: sixteen nodes for 0.2%, then fifteen nodes for 3.5 ms. Graph size is bookkeeping. Memory layout is where the time goes.

![Three different machines on a workbench responding to the same tuning dial in completely different ways: one transforms dramatically, one barely reacts until the final click, one just flickers](./figure-1.jpg)

## The regression that wasn't

The HAR fp32 column initially handed me a better headline: all measured 23% slower than extended (0.058 vs 0.047), meaning the default would be wrong for tiny models, with the layout transformation's overhead exceeding its benefit at this scale. Plausible mechanism, satisfying contrarian shape, and [I'd been burned by exactly that combination before](/posts/imu-rotation-angle-sweep/), so I re-ran the comparison three times. It evaporated. Across trials, extended landed at 0.056–0.064 ms and all at 0.054–0.061, fully overlapping. At the 0.05-millisecond scale, drift between whole benchmark invocations is larger than the effect I was about to publish; the 500-run median protects against in-run jitter but not against the machine being in a different state five minutes later. The honest reading of that column is "extended and all are the same, both modestly better than nothing".

Two practical footnotes. Optimization runs at session creation and isn't free: ResNet18's startup went from 73 ms to 129 ms at level all, which only matters if you cold-start sessions per request (don't). And you can pay it offline via `optimized_model_filepath`, but ORT itself warns that graphs serialized above extended contain hardware-specific transforms, so an NCHWc-optimized model saved on my desktop shouldn't ship to a different CPU family. The takeaway is deliberately boring: the default is correct, and this knob is not a tuning opportunity, just something that hurts if a wrapper lowers it. But knowing which pass feeds your model is worth ten minutes. Mine told me the int8 deployment lives or dies on operator fusion, while the big fp32 model's speed is all memory layout, and node-counting would have shown neither.

## References

- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
- [ONNX Runtime documentation, Quantize ONNX models](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
- [ONNX Runtime documentation, Graph optimizations](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html)
- [He et al., Deep Residual Learning for Image Recognition (2015)](https://arxiv.org/abs/1512.03385)
