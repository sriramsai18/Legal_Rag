# Experiment group: clause

Dev split, 131 questions (83 answerable, 48 to refuse), golden set `68cf8f7c4cd61bb0`.

| trial | right | risky shown | false answers | off-label | cut quotes | clause retrieved | LLM s/question | verdict |
|---|---|---|---|---|---|---|---|---|
| baseline | 28/83 | 23/51 shown | 1/48 | 15 | 13 | 66/83 | 4.1 | reference |
| complete-quotes | 34/83 | 18/52 shown | 2/48 | 16 | 0 | 66/83 | 4.3 | REJECT: more false answers |
| verbatim-prompt | 25/83 | 16/41 shown | 1/48 | 12 | 3 | 66/83 | 2.6 | TRADE-OFF: safer, but fewer right answers |
| triage-prompt | 26/83 | 27/53 shown | 7/48 | 17 | 8 | 66/83 | 6.5 | REJECT: more false answers |
| top3 | 31/83 | 20/51 shown | 3/48 | 10 | 10 | 61/83 | 3.1 | REJECT: more false answers |
| top8 | 29/83 | 25/54 shown | 3/48 | 15 | 9 | 73/83 | 4.7 | REJECT: more false answers |

* **right**: delivered, every citation on a CUAD-labelled clause, no condition cut off.
* **risky shown**: every other delivered answer: a false answer, an off-label citation (CUAD labels are not complete, so some of these are fine) or a cut-off condition.
* p-values are exact and paired. They are not corrected for the number of trials, so the more trials, the likelier a lucky win. The gate split decides.
* LLM seconds include replayed replies at their original speed.

## complete-quotes: REJECT: more false answers

Quotes that stop before "provided that" or skip "except for" are misleading. Changes: `{"answer": {"complete_quotes": true}}`

- right answers gained: `h008`, `h028`, `h033`, `h034`, `h048`, `h120`; lost: none (p = 0.031)
- risky answers added: `h065`, `h096`; removed: `h008`, `h028`, `h033`, `h034`, `h048`, `h049`, `h120` (p = 0.180)

## verbatim-prompt: TRADE-OFF: safer, but fewer right answers

Ask for the excerpt on the question's subject, copied as whole sentences. Changes: `{"answer": {"prompt": "answer-v3-verbatim"}}`

- right answers gained: `h028`, `h033`, `h034`, `h052`, `h123`; lost: `h001`, `h016`, `h025`, `h038`, `h058`, `h069`, `h115`, `h122` (p = 0.581)
- risky answers added: `h002`, `h030`, `h035`, `h069`, `h108`; removed: `h014`, `h018`, `h019`, `h028`, `h033`, `h034`, `h048`, `h052`, `h061`, `h063`, `h067`, `h104` (p = 0.143)

## triage-prompt: REJECT: more false answers

Make the model name each excerpt's subject before it writes anything. Changes: `{"answer": {"prompt": "answer-v3-triage"}}`

- right answers gained: `h007`, `h028`, `h034`, `h037`, `h059`, `h065`; lost: `h016`, `h038`, `h039`, `h043`, `h045`, `h046`, `h051`, `h122` (p = 0.791)
- risky answers added: `h016`, `h040`, `h046`, `h078`, `h080`, `h086`, `h094`, `h098`, `h113`, `h117`, `h122`, `h126`, `h128`; removed: `h014`, `h017`, `h018`, `h028`, `h034`, `h037`, `h048`, `h052`, `h104` (p = 0.523)

## top3: REJECT: more false answers

Fewer neighbouring clauses to confuse a small model. Changes: `{"retrieval": {"top_k": 3}}`

- right answers gained: `h028`, `h030`, `h037`, `h052`, `h053`, `h059`, `h116`, `h120`, `h123`; lost: `h011`, `h038`, `h043`, `h057`, `h062`, `h122` (p = 0.607)
- risky answers added: `h035`, `h040`, `h047`, `h057`, `h094`, `h096`, `h100`, `h110`, `h117`; removed: `h014`, `h018`, `h019`, `h028`, `h031`, `h037`, `h052`, `h053`, `h063`, `h067`, `h104`, `h120` (p = 0.664)

## top8: REJECT: more false answers

The right clause was missing from the top 5 in 17 of 83 questions. Changes: `{"retrieval": {"top_k": 8}}`

- right answers gained: `h004`, `h007`, `h034`, `h052`, `h063`, `h065`, `h067`, `h120`; lost: `h016`, `h036`, `h038`, `h064`, `h068`, `h069`, `h122` (p = 1.000)
- risky answers added: `h016`, `h030`, `h036`, `h066`, `h068`, `h069`, `h087`, `h100`, `h112`, `h116`, `h122`, `h128`; removed: `h004`, `h014`, `h018`, `h031`, `h034`, `h052`, `h063`, `h067`, `h104`, `h120` (p = 0.832)
