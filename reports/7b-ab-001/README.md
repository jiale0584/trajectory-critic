# 7B A/B 001 — deployment blocked before sampling

Target: `gpu-instance-654f1120`, source `0b31e91e9f40b5d7e264867677aa89a12b6b3eee`.

The locked CUDA 12.4/PyTorch 2.6 runtime and the original CUDA 13.2/PyTorch
2.13 image both fail CUDA initialization. This is deployment evidence, not a
learning experiment or a negative algorithm result. No pretrained model was
loaded, no Actor decisions sampled and no optimizer step executed.

Private console records, passwords, SSH configuration and keys are excluded.
