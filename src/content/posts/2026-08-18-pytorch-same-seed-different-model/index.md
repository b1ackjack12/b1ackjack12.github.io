---
title: "Same seed, two runs, different model: GPU nondeterminism and its 16% fix"
description: "Two ResNet18 runs with identical seeds diverge at step 1 and end 0.237 apart in weights. Deterministic mode makes them bit-exact and costs 16%, not the 2x I'd been told."
seoTitle: "Same Seed, Different Model: PyTorch GPU Nondeterminism"
seoDescription: "torch.manual_seed is not reproducibility. How fast two identically seeded GPU runs diverge, why, and what bit-exact determinism costs: 16%."
series: "training-knobs"
slug: "pytorch-same-seed-different-model"
date: 2026-08-18
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "reproducibility", "gpu", "deep-learning", "debugging"]
---

There's a ritual at the top of every training script, mine included: `torch.manual_seed(0)`, `np.random.seed(0)`, and the belief that the run is now reproducible. Last week, while chasing a one-point accuracy difference I couldn't explain, I finally tested that belief: same seed, same data order, same model init, same machine, train ResNet18 for 200 steps, twice, and compare.

The two loss curves matched at step 0 and diverged at step 1, and after 200 steps the largest difference between corresponding weights was 0.237. For parameters that mostly live between −0.1 and 0.1, that's a different model. Both runs were seeded. Neither was reproducible.

The comparison is just this, from the benchmark script:

```python
def compare(tag, det, benchmark):
    v1, l1 = train_run(0, deterministic=det, benchmark=benchmark)
    v2, l2 = train_run(0, deterministic=det, benchmark=benchmark)
    wdiff = (v1 - v2).abs().max().item()
    first_div = next((i for i, (a, b) in enumerate(zip(l1, l2)) if a != b), None)
    ldiff = abs(l1[-1] - l2[-1])
    print(f"{tag}: max|w1-w2| {wdiff:.3g}, first loss mismatch at step {first_div}, "
          f"final loss diff {ldiff:.3g}", flush=True)
```

## Where the randomness comes from

The seeds did their job: initialization, data order and every explicit random draw were identical, which is why step 0 agreed. The divergence enters in the backward pass, and it isn't randomness in the usual sense. It's floating-point arithmetic meeting parallel hardware.

Floating-point addition is not associative: `(a + b) + c` and `a + (b + c)` can differ in the last bit. GPU kernels sum gradient contributions across thousands of threads, many using atomic operations whose completion order depends on which threads won the race on this particular run. Same numbers, different addition order, last-bit differences in the gradients. Then SGD amplifies them: a 1e-8 disagreement in a gradient becomes a slightly different weight, then a different activation, and the gap compounds every step until it reaches 0.237.

None of this is a PyTorch bug; it's documented behavior. `cudnn.benchmark`, which I [measured earlier](/posts/tf32-cudnn-benchmark-measured/) and left enabled, adds a second layer by autotuning to potentially different conv algorithms per run.

![Two identical glowing racing lines leaving one starting gate and slowly fanning apart into visibly different paths across a dark circuit board landscape](./figure-1.jpg)

## Whether 0.237 matters

For final accuracy, this behaves like one more seed you didn't choose. My [augmentation experiment](/posts/batch-level-gpu-augmentation-accuracy/) put ordinary seed-to-seed spread at ±0.3–0.5 points on a small CIFAR setup, and same-seed GPU noise lands in the same bucket.

It bites on the small questions, which are most of debugging. "Did my refactor change the numerics?" You can't diff against the pre-refactor run, because nothing diffs clean. "Is this 0.4-point improvement my new loss term or luck?" I know because the one-point mystery that started this post turned out to be two runs of the same code.

## The fix and what it costs

PyTorch ships the switch; it just isn't the seed:

```python
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
# and, for CUDA >= 10.2, before the process starts:
# CUBLAS_WORKSPACE_CONFIG=:4096:8
```

With those set, my two 200-step runs matched bit-for-bit: max weight difference exactly 0, every loss value identical to the last digit. Two notes. The `CUBLAS_WORKSPACE_CONFIG` environment variable is mandatory (you get a clear RuntimeError without it), and `use_deterministic_algorithms` refuses to run ops with no deterministic GPU implementation. ResNet18 went through fine; if your model contains one of the holdouts, the flag fails loudly and you fall back to CPU or live without determinism for that op.

The price I'd always heard for this is "2–3x slower", usually offered as a reason not to bother. Measured on the ResNet18 training step:

| precision | default | deterministic | cost |
|---|---|---|---|
| fp32 | 17.94 ms | 20.90 ms | +16.5% |
| bf16 autocast | 12.42 ms | 14.37 ms | +15.6% |

Sixteen percent. Some of that isn't even determinism proper, since it includes giving up `cudnn.benchmark`, which [I measured at ~3%](/posts/tf32-cudnn-benchmark-measured/) on this model. The 2–3x stories presumably come from specific unlucky ops or older stacks, and maybe your model contains one; that's what the two-minute measurement is for.

## When I turn it on

My default stays fast and nondeterministic, because 16% of training throughput is real and ordinary training doesn't need bit-exactness. The flag goes on for any debugging session that compares two runs, for numerics-sensitive refactors where I want certainty that outputs didn't change, and for small-effect experiments where the noise floor would otherwise eat the result. In those cases 16% is cheap, and unlike the seed ritual it actually buys what it claims to.

## References

- [PyTorch documentation, CUDA semantics (TF32, cuDNN settings)](https://pytorch.org/docs/stable/notes/cuda.html)
- [PyTorch documentation, Reproducibility](https://pytorch.org/docs/stable/notes/randomness.html)
- [He et al., Deep Residual Learning for Image Recognition (2015)](https://arxiv.org/abs/1512.03385)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
- [PyTorch, Start Locally (install matrix for CUDA builds)](https://pytorch.org/get-started/locally/)
