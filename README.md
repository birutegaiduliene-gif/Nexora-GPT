# Nexora-GPT

**Intelligence Without Limits.**

Nexora-GPT is an independent language-model project. Its model architecture and training pipeline are in this repository. It does not call third-party AI inference APIs or download pretrained model weights.

## Current foundation

- Small decoder-only transformer initialized from random weights.
- Local inference API and starter chat mode.
- Google Programmable Search research adapter (requires credentials).
- Public HTML/text page extraction with private-network URL blocking.
- Python static code inspection (does not execute submitted code).
- Original procedural cube mesh generator and mesh validator.
- Opt-in SQLite research-candidate store. Saved material remains unreviewed and is NOT automatically fed into model training.

## Google browsing setup

Create/configure a Google Programmable Search Engine and obtain an API key with Custom Search JSON API access. Set these environment variables on the API host:

- `GOOGLE_CSE_API_KEY`
- `GOOGLE_CSE_ID`

Google API access and quotas depend on Google's current account and product eligibility. If the credentials are absent, `POST /api/browse` returns HTTP 503 with setup instructions. Search results and page extracts are evidence for a response, not automatically verified facts.

## API endpoints

- `GET /api/status` — model and module status.
- `POST /api/browse` — Google search and optional reading of up to three public pages.
- `POST /api/code/inspect` — inspect Python syntax, functions and imports without running code.
- `POST /api/mesh/cube` — generate a procedural Wavefront OBJ cube.
- `POST /api/mesh/validate` — validate user-provided mesh vertices/faces.
- `POST /api/knowledge/candidate` — save a public research candidate only with explicit consent.

Example browse request:

```json
{"query":"procedural 3D mesh topology","read_pages":true,"limit":5}
```

Example mesh request:

```json
{"size":2.0}
```

## Run locally

Python 3.11+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn server:app --host 127.0.0.1 --port 8000
```

## Learning safety and limitations

Research candidates require opt-in and remain unreviewed until a human validates their accuracy, rights, provenance and quality. They are not automatically used to update model weights. Do not upload private conversations by default. Code inspection is static only; never run untrusted code on the API server.

The mesh module is an initial procedural geometry engine, not yet a learned 3D generative model. The language model remains a small experimental model and does not become broadly knowledgeable merely because browsing is enabled.
