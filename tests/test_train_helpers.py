import dataclasses

from dslm.training.train import _filter_kwargs


def test_filter_kwargs_resolves_trl_renames_and_drops_unknown(capsys):
    @dataclasses.dataclass
    class NewSFTConfig:  # TRL >= 0.20 style: max_length / eval_strategy
        max_length: int = 0
        eval_strategy: str = "no"
        learning_rate: float = 0.0

    out = _filter_kwargs(NewSFTConfig, {"max_seq_length": 512, "eval_strategy": "steps", "learning_rate": 1e-4, "bogus": 1})
    assert out == {"max_length": 512, "eval_strategy": "steps", "learning_rate": 1e-4}
    assert "bogus" in capsys.readouterr().out

    @dataclasses.dataclass
    class OldSFTConfig:  # older style
        max_seq_length: int = 0
        evaluation_strategy: str = "no"

    out = _filter_kwargs(OldSFTConfig, {"max_seq_length": 256, "eval_strategy": "steps"})
    assert out == {"max_seq_length": 256, "evaluation_strategy": "steps"}
