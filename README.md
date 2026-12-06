# hmm-pos-tagger

A supervised hidden Markov model part-of-speech tagger with Viterbi decoding, plus a context-free baseline to show what the sequence model buys.

## What is here

- `hmmtagger/corpus.py` - a hand-written HMM (transition and emission tables) that generates tagged sentences. Words are shared across tags on purpose: `report` is a noun and a verb, `light` an adjective and a noun, `fast` an adjective and an adverb.
- `hmmtagger/model.py` - `HMMTagger`: add-k smoothed start, transition and emission tables in log space, `tag` (Viterbi), `path_logprob`, `greedy_baseline`, `accuracy`, `baseline_accuracy`.
- `tests/test_tagger.py` - exact recovery when emissions are unique, Viterbi equals brute force over all tag sequences, transition rows are distributions, unknown words fall back to an UNK emission, accuracy beats the baseline.
- `demo.py` - trains on 800 sentences, evaluates on 200 held-out ones, and breaks the result down for the ambiguous words.

## Run it

```
pip install numpy pytest
python3 -m pytest -q
python3 demo.py
```

## Real output (`python3 demo.py`, this machine)

```
train: 800 sentences, 5678 tokens
test:  200 sentences, 1408 tokens
tags: ['ADJ', 'ADV', 'DET', 'NOUN', 'PREP', 'VERB']
vocabulary: 18 words: ['a', 'barks', 'dog', 'engine', 'fast', 'light', 'loud', 'loudly', 'near', 'prints', 'quickly', 'red', 'report', 'runs', 'small', 'the', 'this', 'with']

Viterbi accuracy:        0.989
per-token baseline:      0.767
difference:              +0.222 (313 tokens)

ambiguous words (gold tags matter):
  report   177 occurrences {'NOUN': 116, 'VERB': 61}  viterbi 0.95  baseline 0.66
  light     67 occurrences {'NOUN': 37, 'ADJ': 30}  viterbi 0.90  baseline 0.55
  fast      41 occurrences {'ADJ': 17, 'ADV': 24}  viterbi 1.00  baseline 0.00

example decodes (gold / viterbi):
  the dog loudly barks a dog prints loudly loud dog runs
    gold    DET NOUN ADV VERB DET NOUN VERB ADV ADJ NOUN VERB
    viterbi DET NOUN ADV VERB DET NOUN VERB ADV ADJ NOUN VERB
  engine
    gold    NOUN
    viterbi NOUN
  a red report with the engine
    gold    DET ADJ NOUN PREP DET NOUN
    viterbi DET ADJ NOUN PREP DET NOUN
```

Tests: `8 passed in 0.19s`

## What the numbers say

- Viterbi gets 0.989 token accuracy against 0.767 for tagging each word in isolation: 313 of 1408 tokens decided by context alone.
- The gap is concentrated exactly where it should be. `fast` is an adjective or an adverb and the baseline gets it wrong every time (0.00) because it always picks the globally more likely tag; Viterbi gets all 41 right. `light` goes 0.55 -> 0.90 and `report` 0.66 -> 0.95.
- The remaining errors are genuinely ambiguous single-token sentences such as a bare `engine`, where there is no context to use.

## Limits

- The test data comes from the same HMM family that generated the training data, so 0.989 measures how well the estimator recovers a known generator, not how a tagger does on real text. Real POS tagging with this model sits far lower.
- Vocabulary is 18 words and there are 6 tags. There are no unknown-word features (suffixes, capitalisation, word shape) beyond a single UNK emission, which is what makes real HMM taggers usable.
- Supervised training only; no EM / Baum-Welch for unlabelled data, and no higher-order (trigram) transitions.
