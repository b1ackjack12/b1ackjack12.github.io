---
title: "PyTorch to ONNX in production: export, int8 quantization and serving, with measurements"
description: "A reference page that collects my measurements for each step of an ONNX deployment: export errors, dynamic vs static int8, preprocessing bugs, ONNX Runtime settings, and CPU against GPU serving."
seoTitle: "PyTorch to ONNX Deployment Guide: Export, int8, Serving"
seoDescription: "Export errors, static vs dynamic int8, preprocessing bugs, ONNX Runtime optimization level and threading, CPU vs GPU serving, each with measured numbers."
slug: "pytorch-onnx-deployment-guide"
date: 2026-12-23
author: "B1ack"
series: "deployment"
tags: ["guide", "onnx", "onnxruntime", "quantization", "deployment"]
draft: false
---

Export with a dynamic batch axis and compare the ONNX output against PyTorch, use static int8 quantization for conv nets and avoid dynamic, and put a golden-sample test around preprocessing, because that is where the biggest accuracy losses in my measurements came from. For serving, leave ONNX Runtime's graph optimization at its default, run one single-threaded session per physical core on CPU, and move to a GPU only if you can batch requests.

This page collects numbers from nine posts I wrote between July and September. Each section links to the post with the full tables.

| step | what went wrong or what it cost here | source post |
|---|---|---|
| Export and parity check | A fixed batch size rejected a batch of 8; a Python `if` was baked into the graph with no error; parity after the fixes was 3.0e-08 on a small CNN | [Four ONNX export failures](/posts/what-actually-breaks-exporting-pytorch-to-onnx/) |
| Quantization | Dynamic int8 ran 2.6 to 3.8x slower than fp32 on a FashionMNIST CNN and 4.2x slower on a 1D sensor CNN; static int8 was 3.9x and 3.6x smaller and lost at most 0.13 points | [ONNX quantization measured](/posts/quantizing-onnx-models-in-practice/), [the HAR CNN as int8](/posts/har-model-to-int8-onnx/) |
| Preprocessing | A missing /255 cost 72.1 points on CIFAR-10, BGR order 12.7, wrong mean/std 0.5 | [Nine preprocessing bugs ranked](/posts/image-preprocessing-bugs-ranked/), [golden-sample test tolerance](/posts/golden-sample-test-measured/) |
| Graph optimization level | The HAR int8 model with optimization disabled took 0.089 ms, slower than fp32 at 0.066 ms; at the default it took 0.026 ms | [ORT optimization levels](/posts/ort-graph-optimization-levels/) |
| CPU threading | Eight single-threaded sessions served 51,361 inf/s against 30,376 for one default session | [CPU threading measured](/posts/cpu-inference-threading-measured/) |
| GPU batching | ResNet18 fp32 at batch 1 reached 8.1% of the card's peak throughput | [GPU batching curve](/posts/gpu-inference-batching-measured/) |
| CPU or GPU | The HAR CNN at batch 1 was 11.7x faster on CPU; at batch 128 the GPU was 8.8x faster | [CPU vs GPU crossover](/posts/cpu-vs-gpu-serving-crossover/) |

## 1. Export, then check parity

These come from [the export post](/posts/what-actually-breaks-exporting-pytorch-to-onnx/), run on PyTorch 2.6.0 and onnxruntime 1.20 on Windows.

If you export with a batch-1 example and nothing else, the batch size is fixed. A batch of 8 then fails in ONNX Runtime with `INVALID_ARGUMENT : Got invalid dimensions for input`, `Got: 8 Expected: 1`. Name every dimension that varies:

```python
torch.onnx.export(
    model, torch.randn(1, 3, 32, 32), "model.onnx", opset_version=17,
    input_names=["input"], output_names=["logits"],
    dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
)
```

The failure with no error message is a Python `if` on tensor values. The tracer keeps whichever branch the example input took. In my test PyTorch returned -101 for a negative input and the exported model returned -2. The only sign is a `TracerWarning` in the log, and `dynamo=True` baked in the same branch. Rewrite the branch with `torch.where`.

If the legacy exporter raises `UnsupportedOperatorError` (I got it for `aten::fft_rfft` at opset 17 and 13), try `dynamo=True` once before rewriting anything. It exported the same module and matched PyTorch to within 2.9e-06. It needs the `onnxscript` package, and on a Korean-locale Windows console I had to set `PYTHONUTF8=1`.

Then run the parity check on every export:

```python
import numpy as np
import onnxruntime as ort

x = np.random.randn(8, 3, 32, 32).astype(np.float32)
with torch.no_grad():
    ref = model(torch.from_numpy(x)).numpy()

sess = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
out = sess.run(None, {"input": x})[0]
print("max abs diff:", np.abs(ref - out).max())
```

I got 3.0e-08 on a small CNN, 7.6e-06 on the FashionMNIST CNN from the quantization post, and 4.3e-06 across all 2,947 test windows of the HAR model. Those are small conv nets with ordinary layers, so they are not tolerances to copy: the FFT model's 2.9e-06 is roughly a hundred times the small CNN's figure, because the operator goes through a decomposition. And `randn` input can take one branch where real data takes another, so compare on real preprocessed samples too.

## 2. Quantization: use static for conv nets

The FashionMNIST numbers are from [the quantization post](/posts/quantizing-onnx-models-in-practice/) and the sensor-model numbers from [the HAR int8 post](/posts/har-model-to-int8-onnx/). HAR here is a three-layer 1D CNN for human activity recognition.

Dynamic quantization has two traps, and I hit both on both models. First, `quantize_dynamic` with `weight_type=QuantType.QInt8` writes a file that will not load: `NOT_IMPLEMENTED : Could not find an implementation for ConvInteger(10)`. `QuantType.QUInt8` loads. Second, the version that loads is slow. On the FashionMNIST CNN it took 0.190 ms against 0.072 ms for fp32 at batch 1 and 3.38 ms against 0.89 ms at batch 32. On the HAR CNN it took 0.262 ms against 0.062 ms.

Static quantization needs a preprocessing pass (`quant_pre_process("model_fp32.onnx", "model_pre.onnx")`) and a calibration reader:

```python
from onnxruntime.quantization import CalibrationDataReader, quantize_static, QuantType

class MyCalibReader(CalibrationDataReader):
    def __init__(self, dataset, n_samples=200, batch=20):
        idx = np.random.RandomState(0).choice(len(dataset), n_samples, replace=False)
        xs = torch.stack([dataset[i][0] for i in idx])
        self.batches = [xs[i:i+batch].numpy() for i in range(0, n_samples, batch)]
        self.it = iter(self.batches)

    def get_next(self):
        b = next(self.it, None)
        return None if b is None else {"input": b}

quantize_static("model_pre.onnx", "model_static_int8.onnx",
                MyCalibReader(train_ds), weight_type=QuantType.QInt8)
```

The reader has to feed tensors normalized the same way as at inference. Two hundred samples were enough for both models.

| model | fp32 size | static int8 size | fp32 accuracy | static int8 accuracy | fp32 batch-1 | static int8 batch-1 |
|---|---|---|---|---|---|---|
| FashionMNIST CNN | 1527 KB | 392 KB | 88.14% | 88.40% | 0.072 ms | 0.042 ms |
| HAR 1D CNN | 374 KB | 103 KB | 93.99% | 93.86% | 0.062 ms | 0.033 ms |
| ResNet18 | 42.6 MB | 10.7 MB | n/a | n/a | 6.31 ms | 6.43 ms |

The size reduction held on all three. The speedup did not: ResNet18 got none on my desktop CPU, and I did not measure its accuracy. The FashionMNIST gain is 26 test images, which is noise, and the HAR loss of 0.13 points is four windows out of 2,947.

The static int8 FashionMNIST model's worst-case logit difference from fp32 was 2.34, which looked broken until I checked that argmax agreement was 99.49%. Across a precision change, compare decisions and task metrics, not logits.

What would not carry over: every latency here is from a desktop Zen 4 CPU. I did not measure dynamic quantization on transformers or RNNs, which is what the ONNX Runtime docs recommend it for, or anything on an NPU or a microcontroller.

## 3. Preprocessing parity and the golden-sample test

In [the preprocessing post](/posts/image-preprocessing-bugs-ranked/) I fed a frozen CIFAR-10 CNN (89.51% with the correct pipeline) through broken pipelines. ImageNet mean/std instead of CIFAR's gave 89.06%. BGR channel order gave 76.81%. A 32 to 24 to 32 resize round trip gave 73.28% with bilinear and 57.40% with nearest-neighbor. Skipping normalization gave 46.36%, and forgetting /255 gave 17.40%. None of them raises an exception.

The test that catches them is in [the golden-sample post](/posts/golden-sample-test-measured/). Save ten raw uint8 images and the training pipeline's logits for them, then make the serving code reproduce the logits:

```python
import numpy as np
import torch

def test_golden_samples():
    inputs = np.load("golden_inputs.npy")     # (10,32,32,3) uint8, raw RGB
    expected = np.load("golden_logits.npy")   # (10,10) float32
    model = load_model().eval()
    x = preprocess(inputs)                    # the pipeline under test
    with torch.no_grad():
        logits = model(x).cpu().numpy()
    np.testing.assert_allclose(logits, expected, atol=0.1)
```

The `atol=0.1` comes from two measurements. Legitimate changes (batch of 1 instead of 10, CPU instead of GPU, channels_last, autocast fp16) moved the logits by at most 6.1e-03. The weakest of the seven bugs I replayed, the ImageNet stats, moved them by 1.15, and forgetting /255 moved them by 483. Two of the seven bugs (wrong stats and a model left in `train()` mode) left all ten predicted classes unchanged, so the test has to compare logits, not predictions.

What would not carry over: that noise floor was measured on the PyTorch model, not on an ONNX file. I have not measured it for an int8 model, and the 2.34 logit difference in section 2 suggests an fp32 golden file with `atol=0.1` would fail against an int8 artifact. I would record separate golden logits for the int8 model and measure its floor again.

## 4. ONNX Runtime graph optimization level

From [the optimization-level post](/posts/ort-graph-optimization-levels/), batch-1 latency on the CPU provider:

| level | HAR int8 | ResNet18 fp32 | HAR fp32 |
|---|---|---|---|
| disable | 0.089 ms | 9.95 ms | 0.066 ms |
| basic | 0.089 ms | 9.93 ms | 0.063 ms |
| extended | 0.042 ms | 9.84 ms | 0.047 ms |
| all | 0.026 ms | 6.37 ms | 0.058 ms |

The setting to use is the default, which is all. Check that no wrapper in your stack lowers it through these two lines:

```python
    so = ort.SessionOptions()
    so.graph_optimization_level = level
```

With optimization disabled the int8 model is slower than the fp32 model it came from (0.089 ms against 0.066 ms). ResNet18 gets about 1% from basic and extended together and 35% from all. The HAR fp32 column shows all slower than extended, but when I reran it three times the two overlapped (0.056 to 0.064 ms for extended, 0.054 to 0.061 ms for all), so I treat them as equal. A graph saved through `optimized_model_filepath` above extended contains hardware-specific transforms and should not move to a different CPU family. I only measured the CPU provider and these three models.

## 5. CPU threading

From [the threading post](/posts/cpu-inference-threading-measured/), on a CPU with 8 physical cores and 16 logical. For a single stream the default was fine: ResNet18 took 28.61 ms on 1 thread, 6.51 ms on 8, 6.40 ms on 16 and 6.45 ms at the default. The HAR int8 model was fastest at 4 threads (0.027 ms), and at 16 threads its p99 was 0.108 ms against 0.046 ms at 4.

Under concurrent load the answer changes. The HAR int8 model under three seconds of saturated load:

| configuration | throughput |
|---|---|
| 1 session, default threading | 30,376 inf/s |
| 1 session, 1 thread | 20,320 inf/s |
| 8 sessions × 1 thread | 51,361 inf/s |
| 16 sessions × 1 thread | 51,949 inf/s |

That is about 1.7x from the same CPU. The setting is `intra_op_num_threads`, as it appears in the timing function:

```python
    so = ort.SessionOptions()
    if threads is not None:
        so.intra_op_num_threads = threads
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
```

I only ran the throughput comparison on the 103 KB model at batch 1. ResNet18 gained 4.4x from eight intra-op threads on a single stream, and I did not test whether many single-threaded sessions beat that for a model of its size.

## 6. GPU batching

From [the batching post](/posts/gpu-inference-batching-measured/). These are PyTorch numbers on an RTX 4080 SUPER, not ONNX Runtime on GPU, which I have not measured. The host-to-device copy is included.

ResNet50 fp32 took 4.98 ms for a batch of 1 and 4.58 ms for a batch of 8. ResNet18 fp32 served 469 img/s at batch 1 and peaked at 5,782 img/s at batch 32, so batch 1 used 8.1% of the card. ResNet50 fp32 peaked at 1,982 img/s at batch 16 and fell to 1,546 at batch 256.

fp16 was slower than fp32 at batch 1 for all three models (2.58 ms against 2.13 ms for ResNet18). The crossover sat around batch 16, and above it fp16 gave 1.7x the peak throughput. For ResNet18 fp16, batch 32 took 3.37 ms, which turns 388 img/s at batch 1 into 9,489.

The inner loop of the timing function synchronizes before it reads the clock:

```python
        for _ in range(n_iter):
            t0 = time.perf_counter()
            model(x_host.to(device, non_blocking=True))
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
```

The batch sizes where each curve bends belong to this card and these three ResNets, so sweep batch size on your own hardware.

## 7. Choosing CPU or GPU

From [the crossover post](/posts/cpu-vs-gpu-serving-crossover/): CPU is ONNX Runtime at default settings, GPU is PyTorch fp16 with the copy included.

| model | batch 1 | batch 16 | batch 128 |
|---|---|---|---|
| HAR CNN (0.1M) | CPU wins 11.7x (0.066 vs 0.77 ms) | GPU 1.3x | GPU 8.8x |
| SmallResNet (1.15M) | CPU wins 1.6x (0.57 vs 0.91 ms) | GPU 8.9x | GPU 61.8x |
| ResNet18 (11M) | GPU 2.5x | GPU 39.5x | GPU 51.5x |
| ResNet50 (24M) | GPU 2.4x | GPU 39.3x | GPU 38.8x |

For the two small models the GPU had a floor of around 0.8 ms per call on my machine. If your model's batch-1 CPU latency is under that floor and your traffic is single requests, stay on CPU. If requests can wait a few milliseconds to be batched, the GPU wins even for the smallest model.

Two of my posts pull in different directions here. This table used fp16 on the GPU at every batch size, and the batching post found fp16 slower than fp32 at batch 1, by 34% for SmallResNet, whose fp32 batch-1 time there was 0.67 ms. That is still above the CPU's 0.57 ms, so the direction holds, but the 1.6x is probably overstated against an fp32 GPU. I did not rerun it, and I have not measured a serving runtime such as TensorRT, which the post expects to lower the floor somewhat.

## Checklist, in order

1. Export with every varying dimension in `dynamic_axes`, and read the log for `TracerWarning`.
2. Measure max abs diff against PyTorch on real samples at more than one batch size.
3. For a conv net, run `quant_pre_process`, then `quantize_static` with normalized calibration inputs.
4. Build an `InferenceSession` on the quantized file straight away, then compare accuracy and argmax agreement with fp32.
5. Run the golden-sample test in CI and at serving startup.
6. Confirm nothing lowers `graph_optimization_level`.
7. On CPU with concurrent requests, run one single-threaded session per physical core.
8. On GPU, sweep batch size and use fp16 only above the crossover.
9. Measure latency on the target hardware.

A few caveats. Everything here comes from one Windows workstation with an 8-core Zen 4 CPU and an RTX 4080 SUPER. The largest model is ResNet50 and the smallest is a 95,878-parameter HAR CNN. The export and quantization posts state PyTorch 2.6.0 and onnxruntime 1.20, the threading post onnxruntime 1.20, and the batching post torch 2.6. The HAR post says its ONNX Runtime was one minor version later than the quantization post's without naming it, which doesn't match the 1.20 in the later threading post, so I can't tell you which version it was. The same model's batch-1 latency also differs between posts: HAR fp32 shows up as 0.062, 0.061, 0.058 and 0.066 ms, and HAR int8 as 0.033, 0.031 and 0.026 ms. Those are separate benchmark runs, so trust the ratios within one table more than comparisons across tables.

## References

- [PyTorch documentation, torch.onnx](https://pytorch.org/docs/stable/onnx.html)
- [ONNX Runtime documentation, Quantize ONNX models](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
- [ONNX Runtime documentation, Graph optimizations](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html)
- [ONNX Runtime documentation, Thread management](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)
