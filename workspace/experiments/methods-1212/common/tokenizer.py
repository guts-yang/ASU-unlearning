"""Character-level tokenizer.

Why not the HuggingFace tokenizer? Two reasons, both structural rather than
convenient:

1. The proposals' constructs are defined over *token* positions
   (``T_q``, ``T_q + 1``, ``P_commit``). A char-level vocabulary makes those
   positions exactly reproducible and lets us guarantee the invariant that
   ``Z_old`` and ``Z_cf`` share token ids on ``1..T_q``.
2. The "two answers' first token are identical" edge case that CF3-v2-02 flags
   as a hard limitation is trivially filterable when we control the vocabulary.

The tokenizer is fixed before the model is built, so the embedding size and the
unembedding size always agree.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"


@dataclass
class CharTokenizer:
    stoi: Dict[str, int]
    itos: List[str]

    @classmethod
    def build(cls, corpus: Sequence[str]) -> "CharTokenizer":
        chars = sorted({c for s in corpus for c in s})
        itos = [PAD, BOS, EOS, UNK] + list(chars)
        stoi = {s: i for i, s in enumerate(itos)}
        return cls(stoi=stoi, itos=itos)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD]

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS]

    @property
    def eos_id(self) -> int:
        return self.stoi[EOS]

    def encode(self, text: str, add_eos: bool = False) -> List[int]:
        ids = [self.stoi.get(c, self.stoi[UNK]) for c in text]
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        out = []
        for i in ids:
            if i in (self.stoi[PAD], self.stoi[BOS], self.stoi[EOS]):
                continue
            out.append(self.itos[i] if 0 <= i < len(self.itos) else UNK)
        return "".join(out)

    def token_id(self, ch: str) -> int:
        return self.stoi.get(ch, self.stoi[UNK])
