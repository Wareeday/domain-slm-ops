import pytest

from dslm.prompts import FAMILIES, build_messages, get_family, is_exact, parse_label, render_training_text

LABELS = ["Bearish", "Bullish", "Neutral"]


@pytest.mark.parametrize(
    "out,expected",
    [
        ("Bullish", "Bullish"),
        ("  bullish.\n", "Bullish"),
        ("**Bearish**", "Bearish"),
        ("Neutral - no clear catalyst", "Neutral"),
        ("Bullish. The headline is not bearish.", "Bullish"),
        ("The sentiment is Bearish", "Bearish"),
        ("Neither bullish nor bearish", None),
        ("Not bullish", None),
        ("Bullish or Bearish", "Bullish"),
        ("Positive", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_label(out, expected):
    assert parse_label(out, LABELS) == expected


def test_is_exact():
    assert is_exact("Bullish", LABELS) and is_exact(" bullish. ", LABELS)
    assert not is_exact("Bullish, because...", LABELS)
    assert not is_exact(None, LABELS)


@pytest.mark.parametrize("name", list(FAMILIES))
def test_family_render_invariants(name, cfg):
    fam = get_family(name)
    prompt = fam.render("SYS", "some headline")
    full = fam.render("SYS", "some headline", answer="Bullish")
    assert full.startswith(prompt)  # serving prompt is an exact prefix of the training text
    assert full.endswith("Bullish" + fam.assistant_suffix)
    assert full.count(fam.response_part) == 1 and full.count(fam.instruction_part) == 1
    # the Ollama TEMPLATE must contain the same literal markers the loss mask relies on
    assert fam.instruction_part in fam.ollama_template
    assert fam.response_part in fam.ollama_template
    assert all(s for s in fam.stop)


def test_braces_in_user_text_do_not_break_render():
    fam = get_family("llama3")
    assert "{weird} {0}" in fam.render("s", "{weird} {0}")


def test_unknown_family():
    with pytest.raises(ValueError):
        get_family("nope")


def test_messages_and_training_text(cfg):
    msgs = build_messages("  Stocks rally  ", cfg.domain)
    assert msgs[0]["role"] == "system" and msgs[1] == {"role": "user", "content": "Stocks rally"}
    txt = render_training_text("Stocks rally", "Bullish", cfg.domain, get_family("llama3"))
    assert cfg.domain.system in txt and "<|eot_id|>" in txt
