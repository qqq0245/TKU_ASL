# Phase 6 Eval Report

- Device: cuda
- Fusion checkpoint: `checkpoints\final29\fusion\best.pt`

## skeleton_only
- train: top1=0.0000, macro_f1=0.0000, n=32
- val: top1=0.0312, macro_f1=0.0256, n=32
- test: top1=0.0312, macro_f1=0.0256, n=32
- test_self: top1=0.2632, macro_f1=0.2396, n=19

## rgb_only
- train: top1=0.5625, macro_f1=0.2832, n=32
- val: top1=0.2500, macro_f1=0.2417, n=32
- test: top1=0.1875, macro_f1=0.1372, n=32
- test_self: top1=0.6842, macro_f1=0.8077, n=19

## fusion
- train: top1=0.7812, macro_f1=0.5031, n=32
- val: top1=0.4375, macro_f1=0.3453, n=32
- test: top1=0.3438, macro_f1=0.2630, n=32
- test_self: top1=0.6316, macro_f1=0.7048, n=19

