"""Supervised HMM part-of-speech tagger with Viterbi decoding."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

START = "<s>"
END = "</s>"
UNK = "<unk>"


class HMMTagger:
    def __init__(self, smoothing: float = 0.1):
        if smoothing <= 0:
            raise ValueError("smoothing must be positive")
        self.smoothing = smoothing
        self.tags: list[str] = []
        self.vocab: list[str] = []
        self.log_start: dict[str, float] = {}
        self.log_trans: dict[str, dict[str, float]] = {}
        self.log_emit: dict[str, dict[str, float]] = {}

    # ---------- training ----------
    def fit(self, tagged_sentences):
        tags = sorted({t for s in tagged_sentences for _, t in s})
        vocab = sorted({w for s in tagged_sentences for w, _ in s})
        self.tags, self.vocab = tags, vocab
        start_c = Counter()
        trans_c = {t: Counter() for t in tags}
        emit_c = {t: Counter() for t in tags}
        for sent in tagged_sentences:
            prev = START
            for word, tag in sent:
                if prev == START:
                    start_c[tag] += 1
                else:
                    trans_c[prev][tag] += 1
                emit_c[tag][word] += 1
                prev = tag
            trans_c[prev][END] += 1

        k = self.smoothing
        start_denom = sum(start_c.values()) + k * len(tags)
        self.log_start = {t: math.log((start_c[t] + k) / start_denom) for t in tags}

        self.log_trans = {}
        for t in tags:
            denom = sum(trans_c[t].values()) + k * (len(tags) + 1)
            self.log_trans[t] = {u: math.log((trans_c[t][u] + k) / denom)
                                 for u in tags + [END]}

        words = vocab + [UNK]
        self.log_emit = {}
        for t in tags:
            denom = sum(emit_c[t].values()) + k * len(words)
            self.log_emit[t] = {w: math.log((emit_c[t][w] + k) / denom) for w in words}
        return self

    # ---------- inference ----------
    def emission_logp(self, tag: str, word: str) -> float:
        return self.log_emit[tag].get(word, self.log_emit[tag][UNK])

    def path_logprob(self, tokens, tags) -> float:
        if len(tokens) != len(tags) or not tokens:
            raise ValueError("tokens and tags must have the same, non-zero length")
        total = self.log_start.get(tags[0], -math.inf)
        total += self.emission_logp(tags[0], tokens[0])
        for prev, cur, word in zip(tags, tags[1:], tokens[1:]):
            total += self.log_trans[prev].get(cur, -math.inf)
            total += self.emission_logp(cur, word)
        total += self.log_trans[tags[-1]][END]
        return total

    def tag(self, tokens):
        """Viterbi: most likely tag sequence for the tokens."""
        if not tokens:
            return []
        score = {t: self.log_start[t] + self.emission_logp(t, tokens[0]) for t in self.tags}
        back = []
        for word in tokens[1:]:
            new_score, ptr = {}, {}
            for cur in self.tags:
                best_prev, best_val = None, -math.inf
                for prev in self.tags:
                    val = score[prev] + self.log_trans[prev][cur]
                    if val > best_val:
                        best_prev, best_val = prev, val
                new_score[cur] = best_val + self.emission_logp(cur, word)
                ptr[cur] = best_prev
            score = new_score
            back.append(ptr)
        last = max(score, key=score.get)
        path = [last]
        for ptr in reversed(back):
            path.append(ptr[path[-1]])
        return list(reversed(path))

    def greedy_baseline(self, tokens):
        """Context-free baseline: pick each token's most likely tag on its own."""
        return [max(self.tags, key=lambda t: self.emission_logp(t, w) + self.log_start[t])
                for w in tokens]

    # ---------- evaluation ----------
    def accuracy(self, tagged_sentences) -> float:
        hit = total = 0
        for sent in tagged_sentences:
            tokens = [w for w, _ in sent]
            gold = [t for _, t in sent]
            pred = self.tag(tokens)
            hit += sum(p == g for p, g in zip(pred, gold))
            total += len(gold)
        return hit / total

    def baseline_accuracy(self, tagged_sentences) -> float:
        hit = total = 0
        for sent in tagged_sentences:
            tokens = [w for w, _ in sent]
            gold = [t for _, t in sent]
            pred = self.greedy_baseline(tokens)
            hit += sum(p == g for p, g in zip(pred, gold))
            total += len(gold)
        return hit / total
