# LLM Query Router (AMD Hackathon submission)

Fine-tuned DistilBERT classifies each prompt `easy`/`hard` locally (zero tokens),
then routes to a cheap or expensive Fireworks model. Container entrypoint
`agent.py` reads `/input/tasks.json` → writes `/output/results.json`.

## Files

| Path | Purpose |
|---|---|
| `agent.py` | Container entrypoint: `[{task_id, prompt}]` → `[{task_id, answer}]` |
| `fireworks_client.py` | Fireworks chat completions wrapper |
| `router/infer_router.py` | Loads `routing_model/`, predicts easy/hard (local, zero tokens) |
| `router/train_router.py` | Fine-tunes DistilBERT on `data/labeled_dataset.json` |
| `baseline_router.py` | `ROUTER_MODE=baseline`: prompt-based classification instead of the fine-tuned model |
| `routing_model/` | Trained DistilBERT checkpoint goes here (gitignored) |

`ROUTER_MODE` env var (default `finetuned`): `finetuned`, `baseline`, `always-cheap`, `always-expensive`.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build, avoids pulling in CUDA packages
pip install -r requirements.txt
cp .env.example .env   # fill in FIREWORKS_API_KEY, and MODEL_CHEAP/MODEL_EXPENSIVE
                        # from the hackathon's ALLOWED_MODELS list
```

## Get a router model into `routing_model/`

Either train locally:

```bash
python3 router/train_router.py   # saves to routing_model/
```

Or drop in a checkpoint trained elsewhere (e.g. Colab) — copy its contents
(`config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`,
`vocab.txt`, `special_tokens_map.json`) directly into `routing_model/`.

Verify: `python3 router/infer_router.py "What is 12 + 7?"` → prints `easy` or `hard`.

## Build & test the container

```bash
docker build -t router-agent .

mkdir -p /tmp/output
docker run --rm \
  -v "$(pwd)/sample_input.json:/input/tasks.json:ro" \
  -v /tmp/output:/output \
  -e FIREWORKS_API_KEY="$FIREWORKS_API_KEY" \
  -e FIREWORKS_BASE_URL="$FIREWORKS_BASE_URL" \
  -e MODEL_CHEAP="$MODEL_CHEAP" \
  -e MODEL_EXPENSIVE="$MODEL_EXPENSIVE" \
  router-agent

cat /tmp/output/results.json
```

## Note on the data

`data/labeled_dataset.json` (83 real, empirically-labeled queries: 80 easy / 3 hard)
is what `train_router.py` trains on. That skew is a real measured finding for this
model pair, not a bug — see the tutorial linked in the original repo if you want the
full dataset-generation/labeling scripts (not included here to keep this barebone).

## License

MIT
