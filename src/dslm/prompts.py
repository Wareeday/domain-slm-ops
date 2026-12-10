"""Prompt rendering shared by training, serving and evaluation.

The training text, the response-only loss mask and the Ollama Modelfile TEMPLATE are all derived from the
same ``ChatFamily`` definition. This guarantees train/serve prompt parity *by construction* - the #1 reason a
fine-tuned model "works in the notebook but gives garbage in Ollama".
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from dslm.config import DomainCfg


@dataclass(frozen=True)
class ChatFamily:
    name: str
    system: str  # contains {system}; empty if the family has no system role
    user: str  # contains {user}
    assistant_prefix: str
    assistant_suffix: str
    stop: tuple[str, ...]
    ollama_template: str
    merge_system_into_user: bool = False

    @property
    def instruction_part(self) -> str:
        """Marker that starts a user turn (used by train_on_responses_only)."""
        return self.user.split("{user}")[0]

    @property
    def response_part(self) -> str:
        """Marker that starts the assistant answer (loss is computed only after it)."""
        return self.assistant_prefix

    def render(self, system: str, user: str, answer: str | None = None) -> str:
        parts: list[str] = []
        if self.merge_system_into_user:
            user = f"{system}\n\n{user}"
        elif self.system:
            parts.append(self.system.format(system=system))
        parts.append(self.user.format(user=user))
        parts.append(self.assistant_prefix)
        if answer is not None:
            parts.append(answer + self.assistant_suffix)
        return "".join(parts)


_LLAMA3_TEMPLATE = """{{- if .System }}<|start_header_id|>system<|end_header_id|>

{{ .System }}<|eot_id|>{{ end }}
{{- range .Messages }}
{{- if eq .Role "user" }}<|start_header_id|>user<|end_header_id|>

{{ .Content }}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{{ else if eq .Role "assistant" }}{{ .Content }}<|eot_id|>{{ end }}
{{- end }}"""

_CHATML_TEMPLATE = """{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}
{{- range .Messages }}
{{- if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
<|im_start|>assistant
{{ else if eq .Role "assistant" }}{{ .Content }}<|im_end|>
{{ end }}
{{- end }}"""

_GEMMA_TEMPLATE = """{{- range .Messages }}
{{- if eq .Role "user" }}<start_of_turn>user
{{ if $.System }}{{ $.System }}

{{ end }}{{ .Content }}<end_of_turn>
<start_of_turn>model
{{ else if eq .Role "assistant" }}{{ .Content }}<end_of_turn>
{{ end }}
{{- end }}"""

FAMILIES: dict[str, ChatFamily] = {
    "llama3": ChatFamily(
        name="llama3",
        system="<|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>",
        user="<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>",
        assistant_prefix="<|start_header_id|>assistant<|end_header_id|>\n\n",
        assistant_suffix="<|eot_id|>",
        stop=("<|eot_id|>", "<|end_of_text|>"),
        ollama_template=_LLAMA3_TEMPLATE,
    ),
    "chatml": ChatFamily(
        name="chatml",
        system="<|im_start|>system\n{system}<|im_end|>\n",
        user="<|im_start|>user\n{user}<|im_end|>\n",
        assistant_prefix="<|im_start|>assistant\n",
        assistant_suffix="<|im_end|>",
        stop=("<|im_end|>", "<|endoftext|>"),
        ollama_template=_CHATML_TEMPLATE,
    ),
    "gemma": ChatFamily(
        name="gemma",
        system="",
        user="<start_of_turn>user\n{user}<end_of_turn>\n",
        assistant_prefix="<start_of_turn>model\n",
        assistant_suffix="<end_of_turn>",
        stop=("<end_of_turn>",),
        ollama_template=_GEMMA_TEMPLATE,
        merge_system_into_user=True,
    ),
}


def get_family(name: str) -> ChatFamily:
    try:
        return FAMILIES[name]
    except KeyError as e:
        raise ValueError(f"Unknown chat_family '{name}'. Available: {sorted(FAMILIES)}") from e


def build_messages(text: str, domain: DomainCfg) -> list[dict[str, str]]:
    """OpenAI-style messages used at serving/eval time (the server applies the chat template)."""
    return [
        {"role": "system", "content": domain.system},
        {"role": "user", "content": text.strip()},
    ]


def render_training_text(text: str, label: str, domain: DomainCfg, family: ChatFamily) -> str:
    return family.render(domain.system, text.strip(), answer=label)


def render_prompt_only(text: str, domain: DomainCfg, family: ChatFamily) -> str:
    return family.render(domain.system, text.strip(), answer=None)


def parse_label(output: str | None, labels: list[str]) -> str | None:
    """Map free-form model output to a label, or None if invalid/ambiguous.

    1. Exact match after stripping punctuation/whitespace/case (the format we trained for).
    2. Otherwise accept the output if it *starts with* a label (e.g. "Bullish. The headline suggests..."),
       or if exactly one label occurs and the text is not negated. "Neither bullish nor bearish" and
       "Not bullish" -> None (counted as invalid rather than guessed).
    """
    if not output:
        return None
    lowered = output.strip().lower()
    by_lower = {label.lower(): label for label in labels}
    core = re.sub(r"^[\W_]+|[\W_]+$", "", lowered)
    if core in by_lower:
        return by_lower[core]
    found = [label for label in labels if re.search(rf"\b{re.escape(label.lower())}\b", lowered)]
    if not found:
        return None
    lead = re.sub(r"^[\W_]+", "", lowered)
    starts = [label for label in found if lead.startswith(label.lower())]
    if len(starts) == 1:
        return starts[0]
    negated = re.search(r"\b(not|neither|nor|no|never|isn't|n't)\b", lowered) is not None
    if len(found) == 1 and not negated:
        return found[0]
    return None


def is_exact(output: str | None, labels: list[str]) -> bool:
    """True when the model followed the output format perfectly (just the label)."""
    if not output:
        return False
    core = re.sub(r"^[\W_]+|[\W_]+$", "", output.strip().lower())
    return core in {label.lower() for label in labels}
