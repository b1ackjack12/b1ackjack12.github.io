---
title: "The hole, not the soft label: matched Cutout costs 4.40 where CutMix cost 3.08"
description: "Cutout with CutMix's exact box sampler, zero fill and one-hot labels, five paired seeds at 10 epochs. Occlusion alone costs 4.40 against CutMix's 3.08, so the soft label was buying back 1.31 points."
seoTitle: "Cutout vs CutMix: Is It the Hole or the Soft Label?"
seoDescription: "Same box sampler, zero-filled hole, one-hot label: occlusion alone costs 4.40 points at 10 epochs, so CutMix's soft label was paying damage back."
series: "cutmix-tax"
slug: "cutout-cutmix-decomposition"
date: 2026-11-05
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "cutout", "augmentation", "calibration", "statistics"]
---

The [CutMix post](/posts/cutmix-measured/) measured a −3.08 at my 10-epoch budget and left an attribution question open. CutMix does two things at once: it occludes a rectangular patch with foreign pixels, and it softens the label in proportion to the stolen area. Coming off [the mixup results](/posts/mixup-measured/), where soft targets had just been caught deflating confidence and wrecking ECE, the label side looked like the obvious suspect. I assumed the occlusion was honest augmentation and the label arithmetic was the liability.

That's testable; the two ingredients separate cleanly. Cutout is CutMix with the label left alone: cut the same box, fill it with zeros instead of another image's pixels, and keep the original one-hot target. I ran it two ways on the [usual recipe](/posts/sgd-vs-adam-fixed-budget/), five paired seeds each. The arm that matters, cutout matched, uses the exact same box sampler as the CutMix arm: `lam ~ Beta(1,1)`, same border clipping, logged erased area averaging 30% per step, identical to CutMix's swapped area. The second arm is the classic fixed 16×16 Cutout patch (19% of a CIFAR image on average, after clipping). Baseline and CutMix comparisons are the same-seed runs from the last two posts.

The training step, with a zero fill where CutMix had the paste:

```python
H, W = x.size(2), x.size(3)
if mode == "beta":
    lam = float(np.random.beta(1.0, 1.0))
    x1, y1, x2, y2 = rand_bbox(H, W, lam)
else:
    x1, y1, x2, y2 = fixed_bbox(H, W, 16)
x[:, :, y1:y2, x1:x2] = 0.0
area_sum += (x2 - x1) * (y2 - y1) / (H * W)
steps += 1
loss = crit(model(x), y)
```

## The table

| arm | area touched | label | accuracy | Δ vs baseline (t) | conf | conf − acc | ECE | NLL |
|---|---|---|---|---|---|---|---|---|
| baseline | — | one-hot | 89.74 ±0.20 | — | 92.5 | +2.8 | 2.85 | 0.315 |
| cutmix p=1.0 | ~30% swapped | soft | 86.65 ±0.26 | −3.08 (t = −23.9) | 76.2 | −10.4 | 10.49 | 0.473 |
| **cutout matched** | ~30% zeroed | one-hot | 85.34 ±0.42 | **−4.40 (t = −18.7), 0/5** | 88.3 | **+3.0** | 3.09 | 0.436 |
| cutout 16×16 | ~19% zeroed | one-hot | 87.84 ±0.16 | −1.90 (t = −16.2), 0/5 | 90.8 | **+3.0** | 3.00 | 0.367 |

The matched arm against CutMix is the comparison. Same box distribution, same erased area, and the arm that kept its labels one-hot scored 1.31 points worse (t = −9.07, zero wins in five) than the arm that told the loss about the occlusion. So the suspect was innocent; the soft label was actually compensating for the hole's damage, buying back a point and a third. Occlusion alone at this dose costs −4.40, CutMix costs −3.08, and the difference is what the area-proportional label is worth.

The mechanism is straightforward in hindsight. When a `Beta(1,1)` box erases, say, 60% of a frog and the label still demands 100% confidence in frog, the loss is asking the model to extract certainty from pixels that no longer contain it, sometimes from an image that is mostly black rectangle. That isn't regularization; often it's [label noise](/posts/image-preprocessing-bugs-ranked/) manufactured on the fly. CutMix's area-proportional label corrects that: supervision scaled to the surviving evidence. One caveat: the matched pair differs in fill content too (zeros vs another image's pixels), so the +1.31 is the joint value of honest labels plus informative fill, and these arms can't split them. What the pair does settle is the sign: the damage lives in the hole, not the label.

![A detective at an evidence board examining a quilt with a square hole, the cut-out patch pinned separately](./figure-1.jpg)

## Calibration, predicted from the other direction

The [confidence-follows-the-targets result](/posts/mixup-measured/) has so far predicted deflated confidence from soft targets. Cutout is the mirror image: one-hot targets, requested confidence 100%, so these models should look like the baseline, overconfident by the usual ~3 points, no matter how much of the image is missing. They do. Both Cutout arms sit at a +3.0 confidence gap and ECE ≈ 3.0, indistinguishable from the baseline's +2.8 and 2.85, while their raw confidences (88.3, 90.8) dropped only in step with their accuracies. Train on hard labels and the calibration profile comes through unchanged; train on soft ones and [confidence snaps to the target average](/posts/cutmix-measured/). Five arms across three techniques now, no exceptions.

There's also a small dose-response in the two Cutout arms: 19% erased costs −1.90, 30% erased costs −4.40, a steepening curve like the ones the [EMA decay sweep](/posts/ema-decay-dose-response/) and the [subject-count curve](/posts/har-subjects-vs-hours/) showed on their own axes.

## Where the occlusion family stands at ten epochs

Across the three posts, every occlusion-or-blend augmentation I've measured loses or ties at this budget. Mixup α=0.2 was [the lone null](/posts/mixup-measured/), and it deletes nothing; CutMix p=0.5 (−0.92), standard Cutout (−1.90), CutMix p=1.0 (−3.08) and matched Cutout (−4.40) line up by how much image they destroy per step. The ImageNet-leaderboard ordering, CutMix over mixup over Cutout, is a long-schedule ranking of benefits; at a tenth of the schedule it reorders into a ranking of harms by erased pixels.

Caveats: one dataset, one small model, one budget, and none of this contradicts what these techniques do at 200 epochs. What I'd expect to hold at any schedule: if you cut holes in your training images, the soft label is the part of CutMix that gives accuracy back, not the part that takes it. I had that backwards until the zero-filled control arm.

## References

- [Yun et al., CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features (2019)](https://arxiv.org/abs/1905.04899)
- [Zhang et al., mixup: Beyond Empirical Risk Minimization (2017)](https://arxiv.org/abs/1710.09412)
- [DeVries and Taylor, Improved Regularization of Convolutional Neural Networks with Cutout (2017)](https://arxiv.org/abs/1708.04552)
- [Guo et al., On Calibration of Modern Neural Networks (2017)](https://arxiv.org/abs/1706.04599)
- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
