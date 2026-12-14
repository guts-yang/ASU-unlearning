"""One factorial contrast at one layer, template, readout site and answer pair.

read(qid, answer) must return consistently aligned floating vectors (NumPy or
Torch). Accumulate in at least float32. No model or direction fitting here.
"""

KEYS = (
    "target",
    "same_subject_other_role",
    "other_subject_same_role",
    "other_subject_other_role",
)


def components(pair, read, answers=None):
    x, y = answers or (pair["x"], pair["y"])
    if x == y:
        raise ValueError("Two distinct answers required")
    a, b, c, d = [read(pair[k], x) - read(pair[k], y) for k in KEYS]
    return {
        "answer": (a + b + c + d) / 4,
        "subject_by_answer": (a + b - c - d) / 4,
        "role_by_answer": (a - b + c - d) / 4,
        "subject_by_role_by_answer": (a - b - c + d) / 4,
    }


if __name__ == "__main__":
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parent
    pairs = list(map(json.loads, (path / "pairs.jsonl").read_text().splitlines()))
    table = {
        (z["qid"], z["answer"]): z["matches_record"]
        for z in map(json.loads, (path / "grid.jsonl").read_text().splitlines())
    }
    for pair in pairs:
        # Synthetic scalar checks for sign and indexing only.
        coeffs = components(pair, lambda q, a: float(table[q, a]))
        assert list(coeffs.values()) == [0.5, 0, 0, 0.5]
        assert not any(
            components(
                pair, lambda q, a: float(table[q, a]), ("architect", "surgeon")
            ).values()
        )
        for i, k in enumerate(KEYS):
            v = components(
                pair, lambda q, a, qid=pair[k], x=pair["x"]: float(q == qid and a == x)
            )
            signs = ((1, 1, 1, 1), (1, 1, -1, -1), (1, -1, 1, -1), (1, -1, -1, 1))
            assert [sum(u * s for u, s in zip(v.values(), row)) for row in signs] == [
                float(i == j) for j in range(4)
            ]
    print("Index, sign and reconstruction checks passed. No activations measured.")
