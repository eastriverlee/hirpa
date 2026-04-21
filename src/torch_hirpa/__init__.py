"""PyTorch reference implementation of HIRPA for training.

The Mojo/MAX implementation under `src/model/` handles inference; this
package carries the training-side twin because MAX does not currently
ship autograd. Both implementations follow `architecture.md` as the
single source of truth — when the spec changes, both update.

The boundary between them is a safetensors-format weight file: train
in PyTorch on Colab/GPU, export weights, load into the Mojo runtime
for inference. `convert.py` (future) ships the format contract.
"""

from src.torch_hirpa.config import HIRPAConfig
from src.torch_hirpa.model import HIRPA, BaseHIRPA, sleep_step

__all__ = ["BaseHIRPA", "HIRPA", "HIRPAConfig", "sleep_step"]
