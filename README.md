# domain-slm-ops

**Domain fine-tuned SLM (QLoRA) + serving & cost-optimisation pipeline** - built entirely on free tiers.

Fine-tune an open-weight small model on a domain task (default: **financial news sentiment**), ship it as a 4-bit GGUF,
serve it through a production-style gateway with **semantic caching** and **cost-aware cascade routing**, and prove the
value with an automated **Base vs Fine-tuned vs Frontier** benchmark (accuracy, latency, cost, statistical significance).

| Layer | Tech (all free tier) |
|---|---|
| Fine-tuning | Unsloth + PEFT/TRL, QLoRA 4-bit, free T4 on Kaggle/Colab, loss on answer tokens only |
| Versioning | Hugging Face Hub: dataset commit sha + git tags `vX.Y.Z`, auto-generated model cards, lineage JSON |
| Quantisation / runtime | GGUF `q4_k_m` -> Ollama / llama.cpp |
| Gateway | FastAPI: auth, rate-limit, request-ids, Prometheus `/metrics`, graceful degradation |
| Cache | Redis Stack: exact + **semantic** (HNSW vector index, brute-force fallback) with a lexical safety guard |
| Router | fine-tuned SLM first -> escalate to frontier on invalid output / low confidence |
| Benchmark & UI | async benchmark runner (resume, warm-up, Wilson CI, McNemar) + Streamlit dashboard |

```mermaid
flowchart LR
  subgraph Train["Colab / Kaggle (free T4)"]
    D[prepare.py<br/>clean, dedupe, split] -->|push + tag| HFD[(HF dataset<br/>revision sha)]
    HFD --> T[train.py<br/>Unsloth QLoRA]
    T --> E[export.py<br/>merge -> GGUF q4_k_m]
    E -->|push + tag| HFM[(HF model repos<br/>adapter + GGUF)]
  end
  HFM -->|pack_ollama.py<br/>matching TEMPLATE| O[Ollama<br/>base + fin-slm]
  subgraph Serve["Docker compose / local"]
    C[Client] --> G[FastAPI gateway]
    G --> R[(Redis Stack<br/>exact + semantic cache<br/>stats, rate-limit)]
    G --> RT{Router}
    RT -->|confident| O
    RT -->|invalid / low conf| F[Frontier API<br/>Gemini free tier]
  end
  B[benchmark.py] --> O & F
  B --> UI[Streamlit dashboard]
  G --> UI
```

## What is verified (and what is not)

Verified in CI-style tests (72 tests, `make test`): config + env expansion, prompt rendering/parsing, data cleaning and
leak-free stratified splits, metrics (Wilson CI, F1, McNemar), cascade replay, the LLM client (retry/backoff, logprob
confidence, cost) against a mock OpenAI transport, the semantic cache (exact, semantic, guard, namespaces, TTL, and the
RediSearch commands for RESP2 *and* RESP3), the gateway (auth, 429, 413/422/502, degradation without Redis, Prometheus),
the full benchmark runner (resume, fail-fast, summary schema), and the Streamlit dashboard via `streamlit.testing`.
The gateway was also smoke-tested as a real `uvicorn` process against a real Redis and a mock OpenAI server.

**Not executed here** (needs a GPU / your accounts): the actual Unsloth training run, GGUF conversion, Hub pushes,
real Ollama inference and real frontier API calls. Those paths are thin wrappers over documented library calls, but
**no accuracy/latency numbers are claimed in this repo - you generate them** with `make benchmark`.

## Quickstart

### 0. Setup
```bash
git clone <your-repo> && cd domain-slm-ops
python -m venv .venv && source .venv/bin/activate
pip install -e ".[data,serve,ui,dev]"
cp .env.example .env            # fill HF_TOKEN, HF_USERNAME, GEMINI_API_KEY
make test
```

### 1. Train on a free GPU (Kaggle / Colab)
Open `notebooks/train_colab_kaggle.ipynb` (T4 GPU, Internet on, `HF_TOKEN` secret). It runs:
```bash
python -m dslm.data.prepare             # clean -> dedupe -> stratified split -> push dataset @ sha, tag v1.0.0
python -m dslm.training.train           # QLoRA, response-only loss, eval loss every 100 steps
python -m dslm.training.export --push   # merge -> GGUF q4_k_m -> push adapter + GGUF, tag v1.0.0
```

### 2. Serve locally
```bash
python -m dslm.hub pull-lineage         # train_metrics.json + data_manifest.json
make ollama-models                      # base model + fine-tuned GGUF with the *training* chat template
make parity                             # served prompt == training prompt? (expect ~100%)
docker compose -f docker/docker-compose.yml --env-file .env up --build -d   # redis-stack, ollama, gateway, ui
```
Without Docker: run Redis Stack + Ollama yourself, then `make gateway` and `make ui`.
(Plain `redis:7` works too - the cache falls back to a brute-force scan; `/ready` reports `vector_search`.)

```bash
curl -s localhost:8000/v1/predict -H 'content-type: application/json' \
  -d '{"text":"Tesla shares jump 8% after record quarterly deliveries","model":"cascade"}'
```

### 3. Benchmark and publish
```bash
make benchmark                          # results/benchmarks/<run>/ + latest/
make ui                                 # http://localhost:8501
python -m dslm.hub publish-card         # real metrics into the model cards, version tag on the Hub
```

## Design decisions worth knowing

- **Train/serve prompt parity by construction.** `dslm/prompts.py` defines each chat family once; the same definition
  produces the training text, the response-only loss markers, and the Ollama `TEMPLATE` (`pack_ollama.py`). Template
  mismatch is the most common reason a fine-tuned model "works in the notebook, garbage in Ollama". `make parity`
  verifies it empirically (raw prompt vs templated chat request).
- **The benchmark measures the serving path.** The benchmark and gateway share one `LLMClient` (OpenAI protocol), so
  numbers reflect what production would see: Ollama quantised model, same prompt, same parser.
- **Honest metrics.** Invalid/failed outputs count as wrong; format compliance is reported separately (this is where
  fine-tuning shines vs the base model); Wilson CIs on accuracy; paired **McNemar exact test** between models;
  warm-up calls excluded; hardware recorded in `summary.json`; local models run sequentially (no contention).
- **Semantic cache with a safety guard.** Embeddings put "shares *jump* 8%" and "shares *plunge* 8%" next to each
  other. A semantic hit therefore also requires matching numbers and direction/negation words (`serving.cache.guard_words`
  to customise). Invalid outputs are never cached; entries are namespaced per route and expire (TTL).
- **Cascade routing.** SLM answers first; escalate if the output is not a valid label or (when Ollama returns logprobs)
  first-token confidence < `min_confidence`. `benchmark` replays the cascade offline over recorded predictions and sweeps
  the threshold -> accuracy-vs-cost Pareto curve with zero extra API calls.
- **Cost model.** API cost = tokens x *list* price (so comparisons stay meaningful on free tiers). Local cost = optional
  `LOCAL_GPU_HOUR_USD` x latency (dedicated GPU, no batching = conservative). Gateway `/v1/stats` reports actual spend
  vs the "everything to frontier" baseline (an escalated request counts as **one** frontier call, not two).
- **Resilience.** Redis down -> caching/limits disabled, requests still served. Frontier down during cascade -> SLM answer
  returned. Retries with backoff on 429/5xx, no retry on 4xx. Free-tier RPM limiter built in.

## Make it your own domain
Edit `configs/config.yaml` only: `domain` (labels + system prompt), `data` (HF dataset, column names, `label_map`),
`train.base_model` + `train.chat_family` (`llama3` | `chatml` for Qwen | `gemma`). For a new model family add one
`ChatFamily` entry in `prompts.py`. Any OpenAI-compatible endpoint (OpenAI, Groq, OpenRouter, vLLM) can replace the
frontier backend via `FRONTIER_BASE_URL` / `FRONTIER_MODEL`.

## Things to verify before you rely on them
- **Frontier model id and prices change often** (and some Gemini list prices change on 2027-01-01). `.env.example` has
  placeholders - check the provider's pricing page and edit `FRONTIER_*`. Free-tier RPM is set by `FRONTIER_RPM`.
- **Licences:** the default base model (Llama 3.2) uses the Llama community licence; model cards inherit it
  (`export.license`). Switch to an Apache-2.0 base (e.g. Qwen2.5-1.5B/7B) if you need that.
- **Unsloth / TRL move fast.** `train.py` resolves TRL config renames at runtime; if `pip install unsloth` breaks on
  your runtime, take the install cell from Unsloth's current official notebook and keep the rest.
- **CPU latency is not GPU latency.** The dashboard prints the hardware; quote numbers with it.

## API
| Endpoint | Purpose |
|---|---|
| `POST /v1/predict` | `{text, model?: cascade\|finetuned\|base\|frontier, use_cache?}` -> label, route, cache info, usage, latency |
| `GET /v1/stats` | requests, hit rate, escalation rate, spend vs frontier baseline, savings % |
| `GET /v1/models` `/health` `/ready` `/metrics` | discovery, liveness, readiness (Redis, vector search, backends), Prometheus |

Auth: set `GATEWAY_API_KEYS=k1,k2` and send `X-API-Key`. Rate limit: `serving.rate_limit_per_min` per key/IP.

## Layout
```
configs/config.yaml          single source of truth (${ENV} expansion)
src/dslm/prompts.py          chat families: training text == loss mask == Ollama template; label parser
src/dslm/data/               prepare.py (clean, dedupe, split, manifest, push), io.py
src/dslm/training/           train.py (Unsloth QLoRA), export.py (GGUF + push), pack_ollama.py
src/dslm/hub.py              Hub push/tag, model cards, lineage
src/dslm/llm.py              one async client for Ollama/Gemini/OpenAI-compatible, retries, cost
src/dslm/serving/            gateway.py, cache.py, router.py, stats.py
src/dslm/evaluation/         benchmark.py, metrics.py, cascade.py, parity.py
src/dslm/ui/app.py           Streamlit dashboard (5 tabs)
docker/  scripts/  notebooks/  tests/  .github/workflows/ci.yml
```# domain-slm-ops
