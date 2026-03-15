# Tiny Char Lab Research Brief

Goal: improve `combined_score` from `evaluator.py`.

The score is better when the candidate:

- lowers validation bits-per-character
- stays stable across seeds
- stays fast on CPU
- stays reasonably small

## Contract

- The candidate file must keep `run_trial(seed: int)`.
- `run_trial` must return a dictionary with:
  - `train_bpc`
  - `val_bpc`
  - `runtime_seconds`
  - `parameter_count`
- Keep runtime short. A good target is under 10 seconds for two seeds on a laptop.

## Suggested search order

1. Mutate only the `SEARCH_SPACE` block.
2. Study which changes survive a rerun across seeds.
3. Only then try small architecture edits.
4. If you change architecture, keep the code readable enough to explain line by line.

## Good ideas

- tune `context_len`, `embed_dim`, `hidden_dim`
- tune learning rate, decay, momentum, weight decay
- compare `tanh` vs `relu`
- add a tiny residual path
- add token-frequency smoothing
- change the pooling rule

## Bad ideas

- increasing runtime a lot for tiny score gains
- adding complexity you cannot explain
- optimizing for a single seed
- changing the evaluator instead of improving the model unless the goal is explicitly evaluator research

## Learning mindset

Treat this as a tiny science lab, not a benchmark game.

For every accepted change, answer:

- What changed?
- Why did it help?
- Did it help on more than one seed?
- Did the gain survive a rerun?

