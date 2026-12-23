---
title: "Forget model.eval() and accuracy depends on batch size: 10% at batch 1"
description: "A CIFAR-10 model served in train mode scores exactly chance on single requests and 89.09% at batch 256, so load tests miss it. no_grad changes memory (479 MB vs 2,224 MB), not speed."
seoTitle: "Forgetting model.eval() in PyTorch: The Measured Cost"
seoDescription: "Train-mode batch norm scores chance on single requests and looks fine at batch 256, which is why load tests miss it. Plus what no_grad really buys."
series: "deployment"
slug: "forgotten-model-eval-measured"
date: 2026-08-24
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "deployment", "debugging", "batchnorm", "deep-learning"]
---

[An earlier post](/posts/image-preprocessing-bugs-ranked/) ranked the damage from preprocessing bugs, the glue code in front of the model. This one is about the classic mistake inside the serving code itself: forgetting `model.eval()`, and its sibling, forgetting `torch.no_grad()`. Every PyTorch tutorial recites these two lines; almost none show what happens when you omit them. I still had the trained CIFAR-10 model from that post (89.51% in correct eval mode), so I measured it.

The main result up front: the damage depends on your serving batch size, and that dependence runs backwards from how software gets tested.

## What train mode changes

`model.train()` and `model.eval()` toggle two behaviors. Batch norm layers switch between normalizing with the current batch's statistics (train) and the running statistics accumulated during training (eval). Dropout switches between randomly zeroing activations (train) and passing everything through (eval). A model left in train mode at inference doesn't crash, warn or log. Every output is a well-formed probability distribution, computed with the wrong math.

## Accuracy against batch size

I evaluated the frozen model in train mode at different batch sizes, resetting it between sizes because train-mode batch norm modifies the running stats as it goes (more on that below):

```python
sd = {k: v.clone() for k, v in model.state_dict().items()}
for b in [1, 2, 4, 16, 64, 256]:
    model.load_state_dict(sd)  # reset running stats contaminated by previous run
    acc = accuracy(model, b, train_mode=True, shuffle_seed=0)
    print(f"batch {b:>3}: {acc*100:5.2f}%", flush=True)
```

| serving batch size | accuracy |
|---|---|
| 1 | **10.00%** |
| 2 | 60.00% |
| 4 | 74.51% |
| 16 | 85.73% |
| 64 | 88.15% |
| 256 | 89.09% |
| *(correct eval mode)* | *89.51%* |

At batch 1 the model scores exactly chance: batch norm with a single sample normalizes each feature map by its own statistics, which wipes out the scale and shift the network learned to rely on. At batch 2 it gets back to 60%. By batch 256, train-mode inference sits 0.42 points below correct, which you wouldn't notice unless you were looking.

Offline evaluation scripts and load tests process big batches, 256 or 512, where this bug costs a third of a point and passes every check. Production traffic, especially early, arrives as single requests, where the same code is a random number generator. The better your throughput-oriented testing, the better this bug hides.

![A security checkpoint waving through a big orderly group while stopping and searching every single lone traveler at the same gate](./figure-1.jpg)

Two quieter consequences come with it. First, in train mode the output for a given image depends on the other images in the batch, so identical requests return different answers depending on their neighbors. Second, train-mode batch norm keeps updating its running statistics while serving. I ran one pass of train-mode "serving" over the test set, then switched back to proper eval mode: accuracy had drifted from 89.51% to 89.12%. Same-distribution traffic cost 0.4 points of permanent damage; traffic that drifts from the training distribution would push the statistics further. This bug corrupts state, not just outputs.

For completeness I also trained a variant with dropout (p=0.3) and served it in train mode at large batch: 89.26% became 88.30%, with repeated shuffled evaluations wandering across a ~0.2-point band from the random masks. Dropout left on is survivable, a point and some jitter. The catastrophic part of forgotten `eval()` is batch norm meeting small batches.

## no_grad is about memory, not speed

The usual claim for `torch.no_grad()` is "faster inference". Measured on batch-512 forward passes: 7.82 ms with, 7.86 ms without. The forward math is identical either way. What changed is memory: 479 MB peak with `no_grad`, 2,224 MB without. Autograd, preparing for a backward pass that will never come, keeps every intermediate activation. At batch 512 that's 4.6x the footprint. So the failure mode is an inference server that OOMs under a traffic spike, or leaks steadily if outputs (each dragging its graph behind it) get accumulated into a list. `torch.inference_mode()` is the stricter modern spelling of the same idea, and what I use in new code.

## Two asserts

Both are preventable with checks that cost nothing: `assert not model.training` at the top of the serving entrypoint, and outputs computed under `inference_mode`. The [golden-sample test](/posts/image-preprocessing-bugs-ranked/) from the preprocessing post catches this class too, with one amendment: include a batch-size-1 golden sample. A batch-256 golden check would have signed off on the 89.09% impostor. The single-image check fails it immediately, at 10% accuracy.

Forgotten `eval()` at batch 1 is the most destructive mistake in the deployment series so far: seventy-nine points below baseline, from one absent line that every tutorial warns about and every codebase eventually omits anyway. The warnings clearly aren't enough; a test is what catches it.

## References

- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
