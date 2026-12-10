# Sentəhal translator

A translator for Sentəhal, the LIGN 005 class conlang, live at **https://matthieufuller.com/sentehal/**.

- **Rule-based** (`translate.js`): English → Sentəhal with conjugation (tense + person endings), SOV word order,
  postpositions and the `-ka` object marker; Sentəhal → English word by word with every parse shown.
- **Mini GPT** (`model/`): a 10.8M-parameter character-level GPT (6 layers, width 384, 192-char context) trained on
  ~770k sentence pairs in both directions. It runs in the browser in plain JavaScript (`model/model.js`), no libraries.
  88.6% exact match English → Sentəhal on held-out sentences.

## How the model was made
1. `tools/build.py` reads the lexicon PDF into `data.js`.
2. `tools/corpus.js` runs English sentences through the rule-based translator and keeps those whose every word is in
   the lexicon. Sources: [Tatoeba](https://tatoeba.org) (CC BY 2.0 FR) and a few film scripts (not included here).
3. `tools/synth.js` adds template sentences so every lexicon word appears.
4. `model/gpt.py train` trains on the pairs (RTX 5070 Ti, ~25 min); `model/gpt.py export` writes `weights.bin`.

Since the training targets come from the rule-based translator, the model inherits its mistakes.

## Run locally
```
py -m http.server 8765      # then open http://localhost:8765
node test.js
```
