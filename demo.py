from collections import Counter

from hmmtagger import HMMTagger, generate

train = generate(n_sentences=800, seed=1)
test = generate(n_sentences=200, seed=2)
model = HMMTagger(smoothing=0.1).fit(train)

n_tokens = sum(len(s) for s in test)
print(f"train: {len(train)} sentences, {sum(len(s) for s in train)} tokens")
print(f"test:  {len(test)} sentences, {n_tokens} tokens")
print(f"tags: {model.tags}")
print(f"vocabulary: {len(model.vocab)} words: {model.vocab}")

acc = model.accuracy(test)
base = model.baseline_accuracy(test)
print(f"\nViterbi accuracy:        {acc:.3f}")
print(f"per-token baseline:      {base:.3f}")
print(f"difference:              {acc - base:+.3f} ({(acc - base) * n_tokens:.0f} tokens)")

print("\nambiguous words (gold tags matter):")
for word in ("report", "light", "fast"):
    gold, viterbi_ok, baseline_ok = [], 0, 0
    for sent in test:
        tokens = [w for w, _ in sent]
        gold_tags = [t for _, t in sent]
        pred = model.tag(tokens)
        pred_b = model.greedy_baseline(tokens)
        for i, w in enumerate(tokens):
            if w == word:
                gold.append(gold_tags[i])
                viterbi_ok += pred[i] == gold_tags[i]
                baseline_ok += pred_b[i] == gold_tags[i]
    if gold:
        dist = Counter(gold)
        print(f"  {word:<7} {len(gold):>4} occurrences {dict(dist)}  "
              f"viterbi {viterbi_ok / len(gold):.2f}  baseline {baseline_ok / len(gold):.2f}")

print("\nexample decodes (gold / viterbi):")
for sent in test[:3]:
    tokens = [w for w, _ in sent]
    gold = [t for _, t in sent]
    pred = model.tag(tokens)
    print(f"  {' '.join(tokens)}")
    print(f"    gold    {' '.join(gold)}")
    print(f"    viterbi {' '.join(pred)}")
