#!/usr/bin/env bash
# Registers (1) the base instruct model and (2) the fine-tuned GGUF in Ollama.
#   bash scripts/register_ollama.sh                     # local Ollama
#   OLLAMA_DOCKER=1 bash scripts/register_ollama.sh     # Ollama inside docker compose
set -euo pipefail

NAME="${OLLAMA_MODEL_NAME:-fin-slm}"
BASE_MODEL="${BASE_OLLAMA_MODEL:-llama3.2:3b}"
DIR="artifacts/ollama"
COMPOSE="docker compose -f docker/docker-compose.yml"

python -m dslm.training.pack_ollama "$@"

if [[ "${OLLAMA_DOCKER:-0}" == "1" ]]; then
  $COMPOSE exec -T ollama ollama pull "$BASE_MODEL"
  $COMPOSE cp "$DIR" ollama:/tmp/fin-slm
  $COMPOSE exec -T ollama sh -c "cd /tmp/fin-slm && ollama create $NAME -f Modelfile"
  $COMPOSE exec -T ollama ollama list
else
  ollama pull "$BASE_MODEL"
  (cd "$DIR" && ollama create "$NAME" -f Modelfile)
  ollama list
fi
echo "Registered '$NAME' (fine-tuned) and '$BASE_MODEL' (base)."
