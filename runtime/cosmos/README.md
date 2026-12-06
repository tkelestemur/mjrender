# Cosmos 3 runtime

Cosmos runs only on the configured Linux multi-GPU host. Its runtime is
recorded in `manifest.toml` rather than a checked-in `uv.lock` because the
environment combines CUDA-specific PyTorch resolution, vLLM, a Git-pinned
vLLM-Omni checkout, and gated model artifacts. A lock generated on macOS or
without the intended CUDA package index would not faithfully describe that
environment.

The installation sequence used on the remote host is:

```bash
uv venv --python 3.12 --managed-python --seed .venv
uv pip install --python .venv/bin/python --torch-backend=cu130 \
  'vllm==0.34.0' \
  'vllm-omni @ git+https://github.com/vllm-project/vllm-omni.git@06a28821a7f72bdb436c3df656b10f67fded0846'
```

This is the vLLM-Omni 0.34.0 release commit. Its supported vLLM release line is
0.34.x. Both packages are resolved in
one transaction to prevent the second installation from replacing the first
package's dependencies with an incompatible set. Existing services must be stopped
before `cosmos setup --force` recreates their environment. Setup checks the installed
vLLM version and Omni Git commit instead of accepting any existing `vllm` executable.

The model must be loaded from the exact Hugging Face revision recorded in the
manifest:

```text
nvidia/Cosmos3-Super@e0262be9d8f7586bc24c069a2aed2b665bdff266
```

Model weights, Hugging Face credentials, caches, and generated environments
must remain outside Git. The service binds to loopback and reads its API key
from private remote state managed by the application.
