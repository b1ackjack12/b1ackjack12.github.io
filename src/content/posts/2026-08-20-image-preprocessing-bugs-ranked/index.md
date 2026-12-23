---
title: "Nine image preprocessing bugs ranked by what they cost: 0.5 to 72 points"
description: "I injected classic preprocessing mistakes (BGR order, missing normalization, wrong stats, JPEG artifacts, resize errors) into a frozen CIFAR-10 model one at a time. The most-reviewed bug cost 0.5 points; a missing /255 cost 72."
seoTitle: "Image Preprocessing Bugs Ranked by Accuracy Cost"
seoDescription: "BGR order, missing normalization, wrong stats, JPEG artifacts and resize errors injected one at a time. The costliest bug took 72 points."
series: "deployment"
slug: "image-preprocessing-bugs-ranked"
date: 2026-08-20
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["image-processing", "deployment", "opencv", "deep-learning", "debugging"]
---

The deployment posts so far have checked the model: [export parity to 4.3e-06](/posts/har-model-to-int8-onnx/), [quantization loss measured at 0.13 points](/posts/har-model-to-int8-onnx/). But between the verified artifact and the camera sits a stage nobody parity-checks: preprocessing, usually rewritten from Python and PIL into C++ and OpenCV for serving. Every image engineer I know, myself included, has shipped at least one bug across that rewrite. What I'd never seen is a table of what each classic mistake costs, so I built one.

The setup: a small CNN trained on CIFAR-10 to 89.51% test accuracy (15 epochs, 36 seconds) with an ordinary pipeline: RGB, divide by 255, normalize with the dataset's mean and std. Then I evaluated the same frozen model through nine broken variants of that pipeline, each a bug I have written or debugged in real code. No retraining, no exceptions. Every variant produces valid tensors; only the numbers change.

The reference pipeline:

```python
def base_norm(u8, mean=CIFAR_MEAN, std=CIFAR_STD, scale=255.0, bgr=False, normalize=True):
    x = u8.astype(np.float32)
    if bgr:
        x = x[..., ::-1]
    x = x / scale
    if normalize:
        x = (x - mean) / std
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))
```

## The table

| pipeline | accuracy | damage |
|---|---|---|
| correct | 89.51% | — |
| ImageNet mean/std instead of CIFAR's | 89.06% | −0.5 |
| JPEG re-encode, quality 80 | 82.58% | −6.9 |
| BGR channel order (OpenCV's default) | 76.81% | −12.7 |
| JPEG quality 50 | 76.07% | −13.4 |
| resize 32→24→32, bilinear | 73.28% | −16.2 |
| JPEG quality 20 | 61.69% | −27.8 |
| resize round-trip, nearest-neighbor | 57.40% | −32.1 |
| normalization skipped (inputs in [0,1]) | 46.36% | −43.2 |
| forgot /255 (0–255 floats into normalize) | 17.40% | −72.1 |

Chance on CIFAR-10 is 10%. The bottom row is a model one step from guessing, produced by one missing line, throwing zero exceptions.

## The bug everyone reviews for barely matters

Using ImageNet's mean/std on CIFAR data, the canonical copy-paste error, the one that gets flagged in every code review, cost half a point. The two normalizations are similar affine maps, and the network's first batch-norm layer re-standardizes activations anyway, absorbing most of the shift. It's still wrong, and it will bite harder on models without early normalization layers. But the most-policed preprocessing mistake was the cheapest one on the table by an order of magnitude.

The rows that hurt split into two groups.

## Distribution shifts, which scale with severity

JPEG artifacts and resize errors degrade smoothly with severity: quality 80 costs 7 points, quality 50 costs 13, aggressive nearest-neighbor resizing costs 32. What makes them dangerous is that the result looks plausible: 76% accuracy doesn't look broken in a demo, it looks like a slightly disappointing model. The same resize done with `INTER_NEAREST` instead of `INTER_LINEAR`, a one-constant difference, doubled the damage from 16 to 32 points.

BGR belongs in this group too, and it's the one I'd call most dangerous per unit of visibility. OpenCV loads images blue-first; nearly everything else assumes red-first. The swap costs 12.7 points, and the model still scores 77%. It passes a smoke test, demos fine on easy inputs, and ships. A bug that looks like a mediocre model is far more likely to reach production than one that breaks everything.

![An assembly line where a paint robot has quietly swapped red and blue paint on a row of products, and the inspector further along squints slightly but stamps them approved](./figure-1.jpg)

## Scale bugs, which are fatal

The last two rows aren't degradation, they're destruction. Skip normalization and accuracy falls to 46%. Feed 0–255 floats into a normalizer expecting 0–1 and you get 17%: the network receives inputs a hundred standard deviations from anything it saw in training, and the learned features don't fire. What makes these bugs common is interfaces, not carelessness. `PIL.Image` gives you 0–255 uint8, `ToTensor()` silently rescales to 0–1, OpenCV gives you 0–255 again, and somewhere in a C++ port someone divides by 255 twice or not at all. The dtype is float32 either way. Nothing complains.

## A test that catches every row

No unit test on the model catches any of this, and no type system does either, because every broken pipeline emits float32 tensors of the right shape. The ONNX parity checks I keep [recommending](/posts/what-actually-breaks-exporting-pytorch-to-onnx/) verify the model in isolation. The pipeline needs its own test.

The cheap version has been standard practice in signal processing labs forever: golden samples. Freeze a handful of raw input images at training time, record the training pipeline's final logits for them, and make the serving stack, whatever language it's in, reproduce those logits within tolerance as a startup or CI check. Ten images and an `allclose` catch every row of the table, including the half-point one, because the check compares pipelines end to end. It's twenty lines, and it would have saved me from every preprocessing bug I've shipped.

So far in the deployment series: the export can be verified to 1e-6, the quantizer costs a tenth of a point, and the resize-and-normalize glue code around them can cost anything from half a point to the whole model. That's where I'd spend the testing effort.

## References

- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
