---
title: "A +0.3 point improvement is probably seed noise: 15 identical runs spanned 4.6 points"
description: "Fifteen ResNet18 runs differing only in seed spanned 4.58 points of test accuracy. A real +0.35 point improvement, compared one seed against one seed, was picked correctly 59% of the time."
seoTitle: "Seed Noise vs Real Improvements: Is +0.3% a Coin Flip?"
seoDescription: "15 runs with only the seed changed spanned 4.6 points. A single-seed comparison picked a real +0.35 improvement 59% of the time."
series: "training-knobs"
slug: "seed-noise-vs-real-improvements"
date: 2026-08-27
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "reproducibility", "statistics", "deep learning", "evaluation"]
---

In an [earlier post](/posts/pytorch-same-seed-different-model/) I showed that the same seed doesn't even give you the same model on a GPU. This question is one level up: when you compare two training configurations, baseline against your new trick, how much of the difference is the trick and how much is which seeds you happened to draw? I've written ablation comparisons for years on one run per side. This post is me checking, thirty training runs later, whether any of them meant anything.

## Fifteen identical models

Setup: ResNet18 on CIFAR-10, 10 epochs, SGD with cosine schedule, the kind of short-schedule experiment people use to make decisions. Fifteen runs where nothing changes except the seed, 98 seconds each thanks to the [persistent_workers fix](/posts/dataloader-num-workers-windows/), which made a 30-run experiment affordable.

The fifteen final test accuracies: mean 87.86%, standard deviation 1.17%p, and a full range of 4.58 percentage points. The luckiest seed landed 89.43%, the unluckiest 84.85%. If those two runs had appeared in a table as "baseline" and "ours", the fake improvement would have been larger than most claimed contributions I've read.

I also paired up the fifteen runs every possible way and asked how often two identical configurations, one seed each, differ by the margins papers and internal reports like to claim:

| claimed margin | identical configs differ by at least this |
|---|---|
| ≥ 0.1%p | 96% of pairings |
| ≥ 0.2%p | 90% |
| ≥ 0.3%p | 85% |
| ≥ 0.5%p | 74% |

A +0.3%p "win" is the expected outcome of comparing a config against itself. Three out of four pairings clear half a point. You don't need a better method to produce these numbers; you need two seeds.

![A slot machine dispensing different prizes to a line of identical model figurines, each pulling the same lever](./figure-1.jpg)

## Trying to detect a real improvement

The other half: add an improvement that is actually real and see whether normal practice detects it. I added label smoothing 0.1 and trained fifteen more seeds.

It helped: mean 88.21% versus 87.86%, a true gap of +0.35%p, right in the range that gets claimed in ablation tables. Comparing one label-smoothing seed against one baseline seed picks the correct winner in 59% of the 225 possible pairings. A coin flip scores 50. The workflow I have used for years is nine points better than guessing.

The pairing arithmetic is a few lines at the end of the script:

```python
diffs = [abs(a - b) for a, b in itertools.combinations(base, 2)]
diffs = np.array(diffs)
for margin in [0.1, 0.2, 0.3, 0.5]:
    frac = (diffs >= margin).mean() * 100
    print(f"identical configs, 1 seed each: |diff| >= {margin:.1f}%p in {frac:.0f}% of pairings", flush=True)
print(f"max |diff| between identical configs: {diffs.max():.2f}%p", flush=True)

# can 1 seed distinguish baseline vs label smoothing?
ls = results["labelsmooth"]
wins = sum(1 for a in ls for b in base if a > b)
print(f"labelsmooth beats baseline in {wins}/{len(ls)*len(base)} single-seed pairings "
      f"({100*wins/(len(ls)*len(base)):.0f}%)", flush=True)
```

Even with all fifteen seeds per arm, the gap isn't statistically significant. The per-seed noise is about 1.05%p, which puts the standard error of the 15-vs-15 comparison at 0.38%p, a t-statistic around 0.9. Fifty minutes of GPU time, thirty trained models, and I still can't formally distinguish a real improvement from nothing. Detecting a 0.35%p effect through 1.05%p noise at conventional thresholds would take roughly 140 seeds per arm. Nobody runs that. So every short-schedule ablation of this effect size is decided substantially by luck.

## Caveats, and what I changed

Variance shrinks as schedules lengthen; converged 200-epoch CIFAR runs are commonly reported near 0.1–0.2%p std, an order of magnitude tighter than my 10-epoch runs. But short schedules are exactly where hyperparameter choices and "quick checks" get decided in practice. And per the [determinism post](/posts/pytorch-same-seed-different-model/), all of this sits on top of same-seed GPU non-determinism.

What I've changed: three seeds minimum for anything I'll act on, five if the gap looks smaller than a point, always reported as mean ± std, and a gap has to beat twice its standard error before I'm allowed an opinion. Effects too small to detect this way get treated as undetected, not as small wins. That costs 3–5x the compute, which is the real reason nobody does it, and why I spent a day making each run cost 98 seconds instead of four minutes.

## References

- [Müller et al., When Does Label Smoothing Help? (2019)](https://arxiv.org/abs/1906.02629)
- [PyTorch documentation, torch.utils.data (DataLoader, num_workers, persistent_workers)](https://pytorch.org/docs/stable/data.html)
- [PyTorch documentation, Reproducibility](https://pytorch.org/docs/stable/notes/randomness.html)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
