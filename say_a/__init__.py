"""Say-A — Universal Low-VRAM & Cross-GPU/CPU TTS Inference Studio (CC BY-NC-SA 4.0)."""

import os as _os
import sys as _sys

# WSL2 DXG lacks Linux `/sys/class/kfd/kfd/topology/nodes`, which causes ROCm 7.x `rocprofiler-sdk`
# to abort on torch import unless disabled. Capability-checked (zero vendor/GPU hardcoding).
if (
    _sys.platform.startswith("linux")
    and _os.path.exists("/dev/dxg")
    and not _os.path.exists("/sys/class/kfd/kfd/topology/nodes")
):
    _os.environ.setdefault("ROCPROFILER_REGISTER_ENABLED", "0")

# Avoid MIOpen's 90s exhaustive per-shape Conv1d Find() stalls & 672 MiB workspace spikes on ROCm
# (standard MIOpen runtime knob; no-op on NVIDIA/Intel/CPU, never overrides explicit user env).
_os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

__app_name__ = "Say-A"
__version__ = "1.0.0"
__license__ = "CC-BY-NC-SA-4.0"
