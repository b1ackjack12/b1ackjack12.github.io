---
title: "A golden-sample test's tolerance: noise floor 0.006, weakest bug 1.15"
description: "I built the golden-sample test I kept recommending and measured where the tolerance should go. Legitimate variation moved the logits by at most 0.006; the weakest injected bug moved them by 1.15."
seoTitle: "Golden-Sample Tests for ML Models: Choosing the Tolerance"
seoDescription: "Legitimate variation moved logits by at most 0.006; the weakest injected bug moved them 1.15. That 190x gap is where the golden-sample test lives."
series: "deployment"
slug: "golden-sample-test-measured"
date: 2026-09-01
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["testing", "deployment", "pytorch", "debugging", "ci"]
---

In two earlier posts, [the preprocessing damage table](/posts/image-preprocessing-bugs-ranked/) and [the model.eval() autopsy](/posts/forgotten-model-eval-measured/), I recommended a golden-sample test and called it "twenty lines" without writing the twenty lines. That is the kind of unverified claim [I'd recently learned to distrust](/posts/batch-512-textbook-fixes-measured/), so I built it against the same model and the same injected bugs from the damage-table post, and measured the one design question the twenty lines don't answer: how tight should the tolerance be?

Too loose and bugs slip under it. Too tight and every harmless environment difference (new GPU, CPU fallback, a batching change) pages someone at 3 a.m. for nothing. So the answer is two measurements: how much legitimate variation moves the outputs, and how much actual bugs move them. If there's a gap, the tolerance goes in it.

## The test

Ten raw test images, one per CIFAR-10 class, saved as uint8 before any preprocessing, because preprocessing is the main thing under test. Alongside them, the training pipeline's logits for those ten images. The test re-runs the raw bytes through whatever the current code does and compares:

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

Twelve lines, give or take a loader. The interesting number is the `atol=0.1`, which I did not guess. In the benchmark script the comparison is written out by hand:

```python
    def diff(logits):
        d = (logits.cpu() - golden_logits).abs().max().item()
        same_top1 = (logits.cpu().argmax(1) == golden_logits.argmax(1)).all().item()
        return d, same_top1
```

## The noise floor

First, everything that is allowed to change, and what it did to the logits (max absolute difference across all ten images and classes; logit values span roughly −9 to +21):

| legitimate variation | max &#124;Δlogit&#124; | top-1 |
|---|---|---|
| same GPU, rerun | 0.0 exactly | same |
| checkpoint reload, fresh process | 0.0 exactly | same |
| batch of 1 instead of batch of 10 | 2.2e-03 | same |
| CPU instead of GPU | 1.6e-03 | same |
| channels_last memory format | 2.2e-03 | same |
| autocast fp16 | 6.1e-03 | same |

One thing I hadn't expected: eval-mode inference on my GPU is bit-exact across reruns and checkpoint reloads, even with `cudnn.benchmark` on. The [non-determinism that made training irreproducible](/posts/pytorch-same-seed-different-model/) comes almost entirely from backward-pass atomics. Drift only shows up when the kernels themselves change (a different batch size selects different convolution algorithms, CPU uses different math, fp16 rounds), and all of it stays at or under 6e-3. That's the floor.

## The bug signals

Then the same bugs from the damage-table post, replayed against the golden set:

| injected bug | max &#124;Δlogit&#124; | top-1 on 10 goldens | accuracy cost (8/20 post) |
|---|---|---|---|
| ImageNet mean/std instead of CIFAR's | **1.15** | **same** | −0.5%p |
| model left in train() mode | 5.0 | **same** | batch-dependent |
| JPEG q=80 re-encode | 5.3 | changed | −6.9%p |
| BGR channel order | 5.7 | changed | −12.7%p |
| resize 32→24→32 round-trip | 6.9 | changed | −16.2%p |
| normalization skipped | 16.5 | changed | −43.2%p |
| forgot /255 | 483 | changed | −72.1%p |

The weakest signal is 1.15, from the ImageNet-stats bug, the one that costs only half a point of accuracy and that I called nearly harmless in August. Even that sits 190x above the noise floor. So the gap spans two orders of magnitude: `atol=0.1` is 16x above the worst legitimate drift and 11x below the weakest bug. Every row in the first table passes, every row in the second fails, with margin on both sides. There's nothing clever about the threshold. The gap is just that wide.

The top-1 column matters too. Two of the seven bugs, wrong normalization stats and forgotten `eval()`, leave all ten predicted classes unchanged, so a spot check of the predictions passes them. The logit comparison flags both at hundreds of times the noise floor, from ten images, in milliseconds. That is why the test compares raw outputs instead of decisions.

![A row of identical tuning forks being struck, with one fork ringing visibly off-pitch and a meter catching the deviation](./figure-1.jpg)

## Notes from wiring it up

Store the golden inputs as raw uint8, never as preprocessed tensors; a saved tensor carries the old pipeline into the test and hides exactly the bugs it exists to catch. Recompute the golden logits only when the model is retrained, as part of the training run. And run the test both in CI and at serving startup: a C++ serving stack can read the same two `.npy` files.

A few caveats. One small model, one dataset, one machine. A deeper network or a heavier input pipeline will have a different noise floor (fp16 drift compounds with depth), so the two tables aren't portable constants. The procedure is: measure your legitimate variation, measure a couple of injected bugs, put the tolerance in the gap. Mine took an afternoon, less than I once spent finding a BGR swap by reading serving code.

## References

- [PyTorch documentation, Reproducibility](https://pytorch.org/docs/stable/notes/randomness.html)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
