# Experiment group: second

Dev split, 131 questions (83 answerable, 48 to refuse), golden set `0e4edb07981c7500`.

| trial | right | risky shown | false answers | off-label | cut quotes | clause retrieved | LLM s/question | verdict |
|---|---|---|---|---|---|---|---|---|
| baseline | 35/83 | 16/51 shown | 1/48 | 15 | 0 | 67/83 | 4.3 | reference |
| second-llama | 33/83 | 12/45 shown | 0/48 | 12 | 0 | 67/83 | not timed | PROMISING: safer, but could be luck |
| second-gemma | 35/83 | 12/47 shown | 1/48 | 11 | 0 | 67/83 | not timed | PROMISING: better, but could be luck |
| second-both | 33/83 | 9/42 shown | 0/48 | 9 | 0 | 67/83 | 7.6 | WIN on dev for safety: try it on the gate split |

* **right**: delivered, every citation on a CUAD-labelled clause, no condition cut off.
* **risky shown**: every other delivered answer: a false answer, an off-label citation (CUAD labels are not complete, so some of these are fine) or a cut-off condition.
* p-values are exact and paired. They are not corrected for the number of trials, so the more trials, the likelier a lucky win. The gate split decides.
* LLM seconds include replayed replies at their original speed.

## second-llama: PROMISING: safer, but could be luck

The model that wrote the answer repeats its own mistake when it checks it. Changes: `{"verifier": {"second_model": "llama3.2:3b"}}`

- right answers gained: none; lost: `h057`, `h115` (p = 0.500)
- risky answers added: none; removed: `h004`, `h061`, `h065`, `h104` (p = 0.125)

## second-gemma: PROMISING: better, but could be luck

Same check with a larger model from a third maker. Changes: `{"verifier": {"second_model": "gemma3:4b"}}`

- right answers gained: none; lost: none (p = 1.000)
- risky answers added: none; removed: `h004`, `h018`, `h019`, `h053` (p = 0.125)

## second-both: WIN on dev for safety: try it on the gate split

On dev the two judges caught almost entirely different mistakes, so ask both. Changes: `{"verifier": {"second_model": "llama3.2:3b, gemma3:4b"}}`

- right answers gained: none; lost: `h057`, `h115` (p = 0.500)
- risky answers added: none; removed: `h004`, `h018`, `h019`, `h053`, `h061`, `h065`, `h104` (p = 0.016)
