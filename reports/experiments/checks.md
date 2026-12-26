# Experiment group: checks

Dev split, 131 questions (83 answerable, 48 to refuse), golden set `0e4edb07981c7500`.

| trial | right | risky shown | false answers | off-label | cut quotes | clause retrieved | LLM s/question | verdict |
|---|---|---|---|---|---|---|---|---|
| baseline | 35/83 | 16/51 shown | 1/48 | 15 | 0 | 67/83 | 4.3 | reference |
| rules | 34/83 | 7/41 shown | 0/48 | 7 | 0 | 67/83 | 4.1 | WIN on dev for safety: try it on the gate split |
| rules-blend | 37/83 | 7/44 shown | 0/48 | 7 | 0 | 70/83 | 3.6 | WIN on dev: try it on the gate split |
| rules-blend-top8 | 39/83 | 8/47 shown | 0/48 | 8 | 0 | 79/83 | 3.7 | PROMISING: better, but could be luck |
| rules-blend-again | 40/83 | 9/49 shown | 2/48 | 7 | 0 | 78/83 | 5.2 | REJECT: more false answers |

* **right**: delivered, every citation on a CUAD-labelled clause, no condition cut off.
* **risky shown**: every other delivered answer: a false answer, an off-label citation (CUAD labels are not complete, so some of these are fine) or a cut-off condition.
* p-values are exact and paired. They are not corrected for the number of trials, so the more trials, the likelier a lucky win. The gate split decides.
* LLM seconds include replayed replies at their original speed.

## rules: WIN on dev for safety: try it on the gate split

Show only the contract's own words, and only if they mention what was asked about. Changes: `{"answer": {"exact_quotes": true}, "verifier": {"check_subject": true}}`

- right answers gained: `h065`, `h123`; lost: `h115`, `h120`, `h122` (p = 1.000)
- risky answers added: `h120`; removed: `h004`, `h010`, `h018`, `h019`, `h031`, `h044`, `h061`, `h065`, `h067`, `h104` (p = 0.012)

## rules-blend: WIN on dev: try it on the gate split

Blending finds more clauses but let false answers through; the rules may stop those. Changes: `{"answer": {"exact_quotes": true}, "verifier": {"check_subject": true}, "rerank": {"blend": true}}`

- right answers gained: `h017`, `h030`, `h037`, `h053`, `h059`, `h066`, `h110`, `h123`; lost: `h008`, `h034`, `h045`, `h055`, `h068`, `h115` (p = 0.791)
- risky answers added: `h035`, `h045`, `h068`; removed: `h004`, `h010`, `h017`, `h018`, `h019`, `h031`, `h037`, `h044`, `h053`, `h065`, `h067`, `h104` (p = 0.035)

## rules-blend-top8: PROMISING: better, but could be luck

Eight excerpts instead of five, now that the rules can stop distracting clauses. Changes: `{"answer": {"exact_quotes": true}, "verifier": {"check_subject": true}, "rerank": {"blend": true}, "retrieval": {"top_k": 8}}`

- right answers gained: `h002`, `h015`, `h037`, `h059`, `h063`, `h116`, `h123`; lost: `h064`, `h115`, `h120` (p = 0.344)
- risky answers added: `h030`, `h035`, `h112`, `h120`; removed: `h004`, `h010`, `h015`, `h017`, `h019`, `h031`, `h037`, `h044`, `h063`, `h065`, `h067`, `h104` (p = 0.077)

## rules-blend-again: REJECT: more false answers

If nothing is accepted, look once more in the next five excerpts and check again. Changes: `{"answer": {"exact_quotes": true, "second_look": true}, "verifier": {"check_subject": true}, "rerank": {"blend": true}}`

- right answers gained: `h017`, `h020`, `h023`, `h030`, `h032`, `h037`, `h053`, `h059`, `h066`, `h110`, `h123`; lost: `h008`, `h034`, `h045`, `h055`, `h068`, `h115` (p = 0.332)
- risky answers added: `h035`, `h045`, `h068`, `h079`, `h100`; removed: `h004`, `h010`, `h017`, `h018`, `h019`, `h031`, `h037`, `h044`, `h053`, `h065`, `h067`, `h104` (p = 0.143)
