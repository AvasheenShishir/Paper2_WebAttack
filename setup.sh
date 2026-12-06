#!/usr/bin/env bash
# One-time setup: creates a Python virtual environment in .venv and installs the libraries.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
echo "Using $($PY --version)"
$PY -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python - <<'PYEOF'
import torch, transformers, sklearn
print("torch", torch.__version__, "| transformers", transformers.__version__, "| scikit-learn", sklearn.__version__)
mps = getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
print("Apple GPU (MPS) available:", bool(mps))
if not mps:
    print("  -> No Apple GPU found: the BERT models will run on CPU and be very slow. Consider the Colab notebook in colab/.")
PYEOF
echo "Setup done. Next: ./run_experiments.sh test"
