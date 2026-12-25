# Nexora-GPT

**Intelligence Without Limits.**

Nexora-GPT is an independent language-model project. The model architecture and training pipeline live in this repository. It does not call OpenAI, Anthropic, Google, or another hosted model API, and it does not download pretrained model weights.

## Status

This repository is the first engineering foundation, not a finished or trained assistant. A randomly initialized neural network cannot answer usefully until trained. The first milestone is a small decoder-only transformer, a byte-level tokenizer, a training pipeline, and a local inference API.

## Principles

- Model weights begin with random initialization; no third-party pretrained checkpoints.
- No external AI inference APIs.
- Training data must be lawfully obtained and documented.
- Capability claims will be based on evaluations, not branding.
- The web interface is a client for the locally hosted Nexora model.

## Run locally

Python 3.11+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create `data/train.txt` with UTF-8 text you have the right to use, then train:

```bash
python train.py --data data/train.txt --steps 1000
```

Start the local API:

```bash
uvicorn server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`.

## Important

The starter configuration is for experimentation, not frontier-level performance. Training quality depends on high-quality data, compute, evaluation, and iteration. Do not expose an unauthenticated development server to the public internet.
