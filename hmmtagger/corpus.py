"""A small hand-written HMM that generates tagged sentences.

Words are shared between tags on purpose ("report" is a noun and a verb,
"light" an adjective and a noun, "fast" an adjective and an adverb), so the
tagger has to use context and a per-token baseline has something to fail on.
"""
from __future__ import annotations

import numpy as np

TAGS = ["DET", "ADJ", "NOUN", "VERB", "ADV", "PREP"]
END = "<end>"

START = {"DET": 0.6, "NOUN": 0.2, "VERB": 0.2}

TRANSITIONS = {
    "DET": {"ADJ": 0.45, "NOUN": 0.55},
    "ADJ": {"NOUN": 0.85, "ADJ": 0.15},
    "NOUN": {"VERB": 0.55, "ADV": 0.10, "PREP": 0.20, END: 0.15},
    "VERB": {"DET": 0.35, "ADV": 0.25, "PREP": 0.15, END: 0.25},
    "ADV": {"VERB": 0.60, "ADJ": 0.40},
    "PREP": {"DET": 0.70, "NOUN": 0.30},
}

EMISSIONS = {
    "DET": {"the": 4, "a": 3, "this": 2},
    "ADJ": {"red": 3, "small": 3, "loud": 3, "light": 2, "fast": 1},
    "NOUN": {"dog": 3, "engine": 3, "report": 3, "light": 1},
    "VERB": {"barks": 3, "runs": 3, "prints": 3, "report": 2},
    "ADV": {"quickly": 3, "loudly": 3, "fast": 2},
    "PREP": {"near": 3, "with": 3},
}


def _normalise(d):
    total = sum(d.values())
    return {k: v / total for k, v in d.items()}


def generate(n_sentences: int = 500, seed: int = 0, max_len: int = 12):
    """Sample tagged sentences from the HMM above."""
    rng = np.random.default_rng(seed)
    starts = _normalise(START)
    trans = {t: _normalise(row) for t, row in TRANSITIONS.items()}
    emit = {t: _normalise(row) for t, row in EMISSIONS.items()}
    out = []
    for _ in range(n_sentences):
        tag = rng.choice(list(starts), p=list(starts.values()))
        sent = []
        while len(sent) < max_len:
            words = list(emit[tag])
            word = rng.choice(words, p=list(emit[tag].values()))
            sent.append((str(word), str(tag)))
            row = trans[tag]
            nxt = rng.choice(list(row), p=list(row.values()))
            if nxt == END:
                break
            tag = str(nxt)
        out.append(sent)
    return out
