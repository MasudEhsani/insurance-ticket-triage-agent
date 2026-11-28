#!/usr/bin/env bash
# One-time setup: creates the virtual environment, installs packages, checks Ollama and data.
set -e                                   # stop at the first error

VENV=".Agent_assignement"
MODEL="qwen2.5:7b"
DATA="data/aa_dataset-tickets-multi-lang-5-2-50-version.csv"

echo "1/4 Creating virtual environment ($VENV)"
python3 -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip -q

echo "2/4 Installing packages"
if command -v nvidia-smi &> /dev/null; then
    echo "    NVIDIA GPU found -> GPU PyTorch"
else
    echo "    No NVIDIA GPU -> small CPU-only PyTorch"
    pip install -q torch --index-url https://download.pytorch.org/whl/cpu
fi
pip install -q -r requirements.txt

echo "3/4 Checking Ollama"
if ! command -v ollama &> /dev/null; then
    echo "    Ollama not found. Install it from https://ollama.com, then run: ollama pull $MODEL"
else
    ollama pull "$MODEL"
fi

echo "4/4 Checking dataset"
mkdir -p data                            # Git does not keep empty folders
if [ -f "$DATA" ]; then
    echo "    Dataset found"
else
    echo "    Missing $DATA - download it from Kaggle and put it into data/ (see README)"
fi

echo "Done. Next: source $VENV/bin/activate && python main.py --n 20"
