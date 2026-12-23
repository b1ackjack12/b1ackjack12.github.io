---
title: "Linear LR scaling and warmup made batch 512 worse, not better, at 10 epochs"
description: "Batch 512 on a 10-epoch ResNet18 schedule, three seeds each: linear LR scaling lost 28 points, warmup alone lost 6.6. The only thing that helped was lr 0.05, and batch 512 still trails batch 128."
seoTitle: "Batch 512 Textbook Fixes Measured: All Made It Worse"
seoDescription: "Linear LR scaling lost 28 points, warmup alone lost 6.6. What helped was refusing the rule, for a reason printed in the paper's fine print."
series: "training-knobs"
slug: "batch-512-textbook-fixes-measured"
date: 2026-08-31
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "batch size", "learning rate", "hyperparameters", "training"]
---

The [knob-ranking post](/posts/training-knob-effect-sizes/) had a throwaway line in its caveats: batch 512's −4.5%p "becomes fixable with properly scaled LR and warmup". I wrote that from memory of the literature, not from measurement. So I applied the textbook fixes to that configuration, three seeds each. Every one of them made it worse.

## The fixes

Reference points from earlier posts: batch 128 with lr 0.1 scores 87.86% (±1.17 over 15 seeds); switching to batch 512 with lr untouched drops to 83.32. The textbook, specifically the linear scaling rule from Goyal et al.'s ImageNet-in-an-hour paper, says to multiply LR by the batch-size ratio (4x → lr 0.4) and add warmup to survive the early instability. Some people prefer square-root scaling (2x → lr 0.2). The warmup in the harness is one epoch of LinearLR in front of the cosine:

```python
    if warmup:
        sched = torch.optim.lr_scheduler.SequentialLR(
            opt,
            [torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=1),
             torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS - 1)],
            milestones=[1])
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
```

What those prescriptions measured, batch 512, 10 epochs, three seeds each:

| configuration | accuracy | vs. batch-128 baseline |
|---|---|---|
| lr 0.1, untouched (earlier post) | 83.32 (±1.96) | −4.5%p |
| lr 0.4, linear scaling | 59.95 (±4.07) | **−27.9%p** |
| lr 0.4, linear scaling + warmup | 56.96 (±2.44) | −30.9%p |
| lr 0.2, sqrt scaling + warmup | 67.20 (±3.28) | −20.7%p |
| lr 0.1 + warmup only | 76.70 (±1.36) | −11.2%p |
| **lr 0.05, no warmup** | **85.12 (±0.14)** | **−2.7%p** |

The prescribed fix, linear scaling with warmup, landed at 56.96%, thirty points below baseline and twenty-six below the "disaster" it was supposed to repair. The gentler sqrt rule lost twenty. And adding warmup to the unchanged learning rate cost 6.6 points on its own, which made me double-check my scheduler. I printed the LR trajectory step by step (warmup epoch at 0.01, jump to 0.1, clean cosine decay), then re-ran the earlier batch-512 configuration from scratch. It reproduced to within 0.05%p.

## Why the textbook backfired

The rule wasn't derived for my situation, and the paper says so. Goyal et al. worked with 90-epoch ImageNet schedules, and even there they note the rule breaks down early in training, which is why their warmup exists. My schedule is 10 epochs, and that changes two things.

First, warmup's cost scales with schedule length. A one-epoch warmup on a 90-epoch schedule spends ~1% of the budget at reduced learning rate; the same warmup at 10 epochs spends 10%, and squeezes the cosine decay into the remaining nine. At batch 512 there are only 97 optimizer steps per epoch, 970 total, and giving away 97 of them buys stability this workload didn't need. Advice that is nearly free in its native regime costs 6.6 points in mine.

Second, the scaling rule compensates for fewer steps with bigger ones, which works when training runs long enough to absorb the turbulence bigger steps cause. In 970 steps there's no absorbing anything: lr 0.4 damaged the model early and the schedule ended before recovery. The earlier data agrees: at batch 128, doubling lr to 0.2 cost only 1.8 points; at batch 512, lr 0.2 cost twenty. Large batches at short schedules are more fragile to high LR, not more tolerant.

![A pit crew bolting racing parts onto a small commuter bicycle, which is now worse at being a bicycle](./figure-1.jpg)

## What did work

The best batch-512 configuration came from ignoring batch size and reusing the other finding from the knob post: this 10-epoch schedule likes lr 0.05 regardless. At batch 512 it scored 85.12%, with a seed spread of ±0.14 versus ±1.96 at lr 0.1, so the lower learning rate recovered 1.8 points and removed the run-to-run instability. (Also tested: lr 0.025 under-trains, 82.11. The optimum is around 0.05 for both batch sizes.)

The real result, though, is that at this training budget batch 512 has no upside. Its best configuration still sits 2.7 points below the batch-128 baseline and 3.8 below batch-128's own best. It isn't even faster: 8.2 seconds per epoch versus 7.4, because this small model saturates my GPU well before batch 128.

Caveats: everything here is 10-epoch, one model, one dataset. At 90-plus epochs with gradual multi-epoch warmup, the regime the rule was written for, I'd expect the textbook to do much better, but I haven't run that. The lesson I'd keep is that hyperparameter advice ships with an invisible schedule attached, not just an invisible OS ([as the DataLoader post showed](/posts/dataloader-num-workers-windows/)). Retracting this claim cost twelve training runs, which is cheap.

## References

- [Goyal et al., Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour (2017)](https://arxiv.org/abs/1706.02677)
- [Loshchilov and Hutter, SGDR: Stochastic Gradient Descent with Warm Restarts (2016)](https://arxiv.org/abs/1608.03983)
- [PyTorch documentation, torch.utils.data (DataLoader, num_workers, persistent_workers)](https://pytorch.org/docs/stable/data.html)
