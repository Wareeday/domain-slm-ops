"""Train/serve prompt parity check against a running Ollama.

Sends the *raw* training-format prompt (template bypassed) and the normal chat request (Ollama applies the
Modelfile TEMPLATE) for N test samples and reports how often the two outputs agree. ~100% = the template
registered in Ollama matches the one used for fine-tuning. Anything much lower => template mismatch.

    python -m dslm.evaluation.parity --n 50
"""

from __future__ import annotations

import argparse
import asyncio

import httpx

from dslm.config import get_config
from dslm.data.io import load_split
from dslm.llm import build_clients
from dslm.prompts import build_messages, get_family, parse_label, render_prompt_only


async def main_async(n: int, key: str) -> None:
    cfg = get_config()
    spec = cfg.models[key]
    family = get_family(cfg.train.chat_family)
    client = build_clients({key: spec})[key]
    host = spec.base_url.rsplit("/v1", 1)[0]
    rows = load_split(cfg, "test")[:n]
    agree = 0
    async with httpx.AsyncClient(timeout=120) as http:
        for r in rows:
            chat = await client.chat(build_messages(r["text"], cfg.domain))
            raw_prompt = render_prompt_only(r["text"], cfg.domain, family)
            resp = await http.post(f"{host}/api/generate", json={
                "model": spec.model, "prompt": raw_prompt, "raw": True, "stream": False,
                "options": {"temperature": 0, "num_predict": spec.max_tokens, "stop": list(family.stop)},
            })
            resp.raise_for_status()
            a = parse_label(chat.text, cfg.domain.label_names)
            b = parse_label(resp.json().get("response", ""), cfg.domain.label_names)
            agree += a == b
            if a != b:
                print(f"MISMATCH chat={chat.text!r} raw={resp.json().get('response')!r} | {r['text'][:60]}")
    print(f"parity: {agree}/{len(rows)} = {agree / max(1, len(rows)):.1%}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--model", default="finetuned")
    args = ap.parse_args()
    asyncio.run(main_async(args.n, args.model))


if __name__ == "__main__":
    main()
