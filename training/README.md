# Training the clause checker on Kaggle

Two small models learn from CUAD's expert labels on contracts that no golden set uses:

| model | question it answers | starts from |
|---|---|---|
| `rerank` | Which chunks belong in the top five? | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| `judge` | Does this statement answer this question? | `cross-encoder/nli-deberta-v3-base` |

`qwen2.5:3b` still writes the answers. The trained models only rank clauses and withhold statements.

## 1. Build the upload file (laptop, under a minute)

```powershell
.\tasks.ps1 checker-data -Zip "$HOME\Downloads\CUAD_v1.zip"
```
This writes `data_checker\checker_kaggle.zip` (about 36 MB). It holds public CUAD text and the training
script, nothing else.

## 2. Upload it

1. kaggle.com > **Create** > **New Dataset**, drop `checker_kaggle.zip`, name it `clause-checker`.
2. Keep it **Private** and press **Create**. Kaggle unpacks the zip by itself.

## 3. Train

1. On the dataset page press **New Notebook**.
2. In the right panel under **Session options**: Accelerator **GPU T4 x2**, Internet **On**. Kaggle asks for
   a verified phone number before it allows either.
3. Put this into the only cell. The first line is a short trial, so mistakes show up early:
   ```
   !python $(find /kaggle/input -name train_checker.py | head -1) --smoke --out /tmp/smoke
   !python $(find /kaggle/input -name train_checker.py | head -1)
   ```
4. Press **Save Version** > **Save & Run All**. You can close the browser; it goes on without you.

The script prints the time left. No model trains longer than 150 minutes (`--minutes` changes that).

## 4. Bring the models home

Open the finished version > **Output** > download `checker_models.zip` (about 830 MB), then:
```powershell
Expand-Archive "$HOME\Downloads\checker_models.zip" "$env:LOCALAPPDATA\legal-rag\models\checker"
```
That folder is outside OneDrive on purpose. Each model has a `report.json` with its scores.

`.\tasks.ps1 doctor` then lists both models with the names that the settings use, such as
`checker/judge@4e6077c3`. The part after `@` belongs to these weights: after a new training, put the new names
into the `checker` trials in `config/experiments.yaml`. Then compare them on dev:
```powershell
.\tasks.ps1 experiment -V2 -Group checker
```

## If something goes wrong

| message | what to do |
|---|---|
| `no GPU` | step 3.2: choose the accelerator, then run again |
| `no training data` | the dataset is not attached: **Add Input** in the right panel |
| `Failed to resolve huggingface.co` | Internet is off |
| `CUDA out of memory` | add `--batch 16` to the second line |
| one model failed | the other is saved anyway; rerun with `--task judge` or `--task rerank` |

## What the numbers mean

* 39 contracts are never trained on (**check** part) and are asked with wordings the model has not seen.
* `known topics` / `topics never trained`: five topics are left out of training completely. If the second
  number is much worse, the model has learned CUAD's topics rather than how to read a question.
* `unsure` rows are sentences that nobody labelled but that contain the topic's words. They count little in
  training and not at all in the scores.
* The best epoch is chosen on the check part, so its scores are slightly too good. They do not decide
  anything: a trained model must still win on dev and pass the gate like every other change.

## Result of the first run

Measured on contracts that were never trained on, for the epoch that was saved (the second, for both models).
The last column has few questions (22 for the reranker), so it is rough.

| | known topics | topics never trained |
|---|---|---|
| reranker, right clause found first | 37% before, 68% after | |
| reranker, mean reciprocal rank | 0.523 before, 0.778 after | 0.807 before, **0.666 after** |
| judge, average precision | 0.927 | 0.931 |
| judge at probability 0.9, right pairs kept | 73% | 30% |
| judge at probability 0.9, wrong pairs accepted | 1.2% | none |

The reranker got much better at the kinds of question it was trained on, and worse at others. On topics it does
not know, the judge refuses most clauses, right ones too: it fails by giving no answer, not a wrong one. Neither
model is used by the app yet: each must first win on dev and pass the gate.

## Rules that keep the evaluation honest

* `questions.yaml` was written before the questions of the second gate set, and
  `tests/test_checker_data.py` fails if a wording comes close to one in any golden set.
* No contract shares a company with a golden set, and near copies of golden contracts are left out.

Data: Contract Understanding Atticus Dataset (CUAD) v1, The Atticus Project, CC BY 4.0. The rows are derived
from it: text extracted again from the PDFs, cut into passages, and paired with our own questions.
