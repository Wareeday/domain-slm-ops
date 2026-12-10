from dslm.prompts import FAMILIES
from dslm.training.pack_ollama import build_modelfile


def test_modelfile_matches_family():
    for name, fam in FAMILIES.items():
        mf = build_modelfile(name)
        assert mf.startswith("FROM ./model.gguf")
        assert f'TEMPLATE """{fam.ollama_template}"""' in mf
        for s in fam.stop:
            assert f'PARAMETER stop "{s}"' in mf
        assert "PARAMETER temperature 0" in mf
        assert mf.count('"""') == 2  # balanced triple quotes
