from dslm.config import expand_env, load_config


def test_env_expansion(monkeypatch):
    monkeypatch.setenv("FOO", "bar")
    monkeypatch.setenv("EMPTY", "")
    assert expand_env("${FOO}-${MISSING:-dflt}-${EMPTY:-x}") == "bar-dflt-x"
    assert expand_env({"a": ["${FOO}"]}) == {"a": ["bar"]}


def test_default_config_loads(cfg):
    assert cfg.domain.label_names == ["Bearish", "Bullish", "Neutral"]
    assert {"base", "finetuned", "frontier"} <= set(cfg.models)
    assert "Bearish, Bullish, Neutral" in cfg.domain.system
    assert cfg.models["frontier"].price_in_per_mtok > 0  # list price kept even on the free tier


def test_env_overrides_models(monkeypatch):
    monkeypatch.setenv("FRONTIER_MODEL", "my-model")
    monkeypatch.setenv("FRONTIER_RPM", "3")
    cfg = load_config()
    assert cfg.models["frontier"].model == "my-model"
    assert cfg.models["frontier"].rpm == 3
