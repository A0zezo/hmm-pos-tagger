import math

import numpy as np
import pytest

from hmmtagger.corpus import generate
from hmmtagger.model import UNK, HMMTagger


@pytest.fixture(scope="module")
def trained():
    train = generate(n_sentences=600, seed=1)
    test = generate(n_sentences=150, seed=2)
    return HMMTagger(smoothing=0.1).fit(train), test


def test_recovers_path_when_emissions_are_unique():
    corpus = [
        [("p", "A"), ("q", "B")],
        [("q", "B"), ("p", "A")],
        [("p", "A"), ("p", "A")],
        [("q", "B"), ("q", "B")],
    ]
    model = HMMTagger(smoothing=0.1).fit(corpus)
    assert model.tag(["p", "q"]) == ["A", "B"]
    assert model.tag(["q", "q", "p"]) == ["B", "B", "A"]


def test_tag_length_matches_tokens(trained):
    model, test = trained
    for sent in test[:20]:
        tokens = [w for w, _ in sent]
        assert len(model.tag(tokens)) == len(tokens)
    assert model.tag([]) == []


def test_viterbi_matches_brute_force(trained):
    model, _ = trained
    tokens = ["the", "light", "report"]
    best = max(model.path_logprob(tokens, [a, b, c])
               for a in model.tags for b in model.tags for c in model.tags)
    pred = model.tag(tokens)
    assert math.isclose(model.path_logprob(tokens, pred), best, rel_tol=1e-12)


def test_transition_rows_are_distributions(trained):
    model, _ = trained
    for t in model.tags:
        total = sum(math.exp(v) for v in model.log_trans[t].values())
        assert math.isclose(total, 1.0, rel_tol=1e-9)


def test_unknown_word_uses_unk_emission(trained):
    model, _ = trained
    assert model.emission_logp("NOUN", "zzzz") == model.log_emit["NOUN"][UNK]
    assert model.tag(["zzzz"])[0] in model.tags


def test_accuracy_beats_greedy_baseline(trained):
    model, test = trained
    acc = model.accuracy(test)
    base = model.baseline_accuracy(test)
    assert acc > 0.80
    assert acc >= base


def test_smoothing_must_be_positive():
    with pytest.raises(ValueError):
        HMMTagger(smoothing=0.0)


def test_path_logprob_rejects_mismatched_lengths(trained):
    model, _ = trained
    with pytest.raises(ValueError):
        model.path_logprob(["a", "b"], ["NOUN"])
