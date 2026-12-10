from collections import Counter

from dslm.data.prepare import clean_rows, map_label, normalize, stratified_split

LABEL_MAP = {"0": "Bearish", "1": "Bullish", "2": "Neutral"}
NAMES = ["Bearish", "Bullish", "Neutral"]


def make_rows(n_per=100):
    rows = []
    for lab in range(3):
        rows += [{"text": f"headline {lab} number {i}", "label": lab} for i in range(n_per)]
    return rows


def test_map_label():
    assert map_label(1, LABEL_MAP, NAMES) == "Bullish"
    assert map_label("bearish", LABEL_MAP, NAMES) == "Bearish"
    assert map_label(9, LABEL_MAP, NAMES) is None


def test_clean_drops_duplicates_invalid_and_short():
    raw = [
        {"text": "Stocks  RALLY today", "label": 1},
        {"text": "stocks rally today", "label": 1},  # duplicate after normalisation
        {"text": "ok", "label": 1},  # too short
        {"text": "Valid text here", "label": 7},  # unknown label
        {"text": "Another valid one", "label": 0},
    ]
    rows, stats = clean_rows(raw, "text", "label", LABEL_MAP, NAMES, min_chars=5)
    assert len(rows) == 2
    assert stats["dropped_duplicate"] == 1 and stats["dropped_invalid"] == 2


def test_split_is_stratified_disjoint_and_deterministic():
    rows, _ = clean_rows(make_rows(), "text", "label", LABEL_MAP, NAMES, 5)
    a = stratified_split(rows, 0.1, 0.1, seed=1)
    b = stratified_split([dict(r) for r in rows], 0.1, 0.1, seed=1)
    assert a == b
    assert sum(len(v) for v in a.values()) == 300
    texts = {k: {normalize(r["text"]) for r in v} for k, v in a.items()}
    assert not (texts["train"] & texts["test"]) and not (texts["train"] & texts["validation"])
    assert not (texts["validation"] & texts["test"])
    for split in a.values():
        assert set(Counter(r["label"] for r in split).values()) == {len(split) // 3}
    assert len(a["test"]) == 30 and len(a["validation"]) == 30
    assert [r["id"] for r in a["train"]] == list(range(len(a["train"])))
