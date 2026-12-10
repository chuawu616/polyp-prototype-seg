import os

import torch

# GPU when available, otherwise CPU (evaluation and analysis run on CPU, just slower).
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Optional hard cap on this process's GPU memory (fraction of the card), e.g. PROTOSEG_GPU_MEM_FRACTION=0.75.
# An allocation beyond it raises a clean CUDA out-of-memory error. Without it, oversubscribing the GPU under WSL makes
# the driver page GPU memory and hang, which froze the whole machine on 2026-11-11 (the GPU also drives the desktop).
_frac = os.environ.get('PROTOSEG_GPU_MEM_FRACTION')
if _frac and DEVICE == 'cuda':
    torch.cuda.set_per_process_memory_fraction(float(_frac))
