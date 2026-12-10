"""Download the fine-tuned GGUF from the Hub and write an Ollama Modelfile whose TEMPLATE matches training.

    python -m dslm.training.pack_ollama [--repo user/repo] [--quant Q4_K_M]

Output: artifacts/ollama/{model.gguf, Modelfile}. scripts/register_ollama.sh then runs `ollama create`.
We write the TEMPLATE ourselves (from dslm.prompts) instead of trusting auto-detection: a template mismatch
between training and serving silently ruins fine-tuned models.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from dslm.config import get_config
from dslm.prompts import get_family


def build_modelfile(family_name: str, gguf_name: str = "model.gguf", num_ctx: int = 2048) -> str:
    fam = get_family(family_name)
    lines = [f"FROM ./{gguf_name}", f'TEMPLATE """{fam.ollama_template}"""']
    lines += [f'PARAMETER stop "{s}"' for s in fam.stop]
    lines += ["PARAMETER temperature 0", f"PARAMETER num_ctx {num_ctx}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=None)
    ap.add_argument("--quant", default=None)
    ap.add_argument("--gguf-file", default=None, help="use a local .gguf instead of downloading")
    args = ap.parse_args()

    cfg = get_config()
    out = Path(cfg.export.ollama_dir)
    out.mkdir(parents=True, exist_ok=True)
    quant = (args.quant or cfg.export.ollama_quant).lower()

    if args.gguf_file:
        shutil.copy(args.gguf_file, out / "model.gguf")
    else:
        from huggingface_hub import HfApi, hf_hub_download

        repo = args.repo or cfg.export.gguf_repo
        token = os.environ.get("HF_TOKEN")
        files = [f for f in HfApi(token=token).list_repo_files(repo) if f.lower().endswith(".gguf")]
        match = [f for f in files if quant in f.lower()]
        if not match:
            raise SystemExit(f"No *{quant}*.gguf in {repo}. Found: {files}")
        print(f"Downloading {repo}/{match[0]} ...")
        path = hf_hub_download(repo, match[0], token=token)
        shutil.copy(path, out / "model.gguf")

    (out / "Modelfile").write_text(build_modelfile(cfg.train.chat_family))
    print(f"Wrote {out}/Modelfile and {out}/model.gguf")


if __name__ == "__main__":
    main()
