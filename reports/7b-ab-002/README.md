# 7B A/B 002 — healthy GPU, rejected first formal batch

Instance: `gpu-instance-1ca20d11`. Deployed source:
`d171bcfd912c3ec0d5a264368e8ab5e946a1b580`.

CUDA health, pinned weight identity, isolation and task preflight passed.
The first 24-episode formal A batch was rejected before any update because
cached/teacher-force logprob max error was `0.13054466247558594 > 0.1`.
All 24 terminal training rewards were zero. Initial dev evaluation completed;
B, later rounds and independent tests did not run.

Original samples, old probabilities and rewards remain unchanged. Diagnostic
teacher-force values are never replacement history probabilities. Private
credentials and SSH configuration are excluded from this directory and archive.
