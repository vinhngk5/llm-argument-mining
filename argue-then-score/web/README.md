# ArguScore

**Essay scoring with argument analysis.** ArguScore reads the argument structure of an English essay
(thesis, claims, evidence, counterclaims, rebuttals, conclusion), then gives a holistic score from 1 to 6
with an explanation, a confidence estimate and highlighted fixes.

> Tiếng Việt: xem [README.vi.md](README.vi.md). This folder (`argue-then-score/web/`) is a self-contained web demo inside the
> `llm-argument-mining` repository; it does not modify any other part of the repository.

It is the web demo of the research project *Argue-then-Score*: a small LLM (Qwen2.5-3B-Instruct + LoRA, QLoRA)
that labels every sentence of an essay with its role in the argument and predicts the score.

> **Study aid, not a replacement for a teacher.** Scores are model estimates. In our validation experiments
> LLM scorers rated essays by English-language learners about 0.11 standard deviations lower on average
> (Qwen T1b); the app shows a fairness note with every result.

## Features

| Tab | What you can do |
|---|---|
| **Practice** | Pick a task type (Argumentative, Opinion, Narrative, Independent/TOEFL-style), get a random prompt or paste your own, write in the editor with live word / character / sentence counters and a target length (150–450 words), use the built-in timer, and submit. |
| **Result, step 1: argument analysis** | Sentence-by-sentence argument map (Lead, Position, Claim, Counterclaim, Rebuttal, Evidence, Conclusion), what is present, what is missing, with sentence numbers. |
| **Result, step 2: score** | Score 1–6, four rubric bars (Content, Organization, Language, Argument strength), and a short "why this score" explanation derived from the structure. |
| **Confidence** | Probability of each score 1–6 read from the model's output distribution, plus a High / Medium / Low level. (Simulated in demo mode, and labelled as such.) |
| **Fairness note** | Warning about lower scores for English-language learners; stronger wording when many spelling/grammar patterns are found. |
| **Annotated essay** | Your essay coloured by argument role, or underlined for spelling, grammar and style issues (hover for the suggestion). |
| **Feedback** | Concrete tips: missing components, evidence, length, language. |
| **Mock Exam** | 3 tasks, 60-minute countdown, auto-submit at 00:00, total score out of 18. |
| **My Progress** | Score history chart, average rubric scores, and a skill tree (structure, reasoning, language) that marks a skill as mastered when it appears in most of your last 5 essays. Stored in your browser. |
| **Discussion** | A simple message board (stored in `discussion.json` on the server). |
| **Photo upload (OCR)** | Turn a photo of a handwritten or printed essay into text (needs `easyocr`; always proofread the result). |

## Two ways to run it

| Mode | Needs | Scores |
|---|---|---|
| **Demo mode** (default) | Python only, no GPU, no model download | Heuristic rules, **not the research model**. For trying the interface. |
| **Real model** | The LoRA adapter + Qwen2.5-3B-Instruct (~6 GB download) + a GPU (recommended) | The T1b model (score-first, seed 43). |

### 1. Get the code

The repository is private: you need a GitHub account with access (log in with `gh auth login` or your credentials).

```bash
git clone -b duong/argue-then-score https://github.com/vinhngk5/llm-argument-mining.git
cd llm-argument-mining/argue-then-score/web
```

No git? On the GitHub page switch to the branch `duong/argue-then-score`, click **Code → Download ZIP**, unzip it and open
the folder `argue-then-score/web`. (Keep the ZIP's `argue-then-score/src/` folder: the web app reads
`argue_score_lib.py` from there.)

### 2. Run in demo mode (2 minutes)

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn app:app --port 8765
```

Open **http://localhost:8765**. The result card shows `engine: heuristic-mock`.

### 3. Run with the real model

1. Install the model dependencies:
   ```bash
   pip install -r requirements-model.txt
   ```
2. Download the adapter (`adapter_config.json` and `adapter_model.safetensors`, ~120 MB) from
   `<ADAPTER_DOWNLOAD_LINK>` and put both files in the `adapter/` folder (see [adapter/README.md](adapter/README.md)).
   The adapter is not in this repository because it is larger than GitHub's 100 MB file limit.
3. Start the server as before. The base model (Qwen/Qwen2.5-3B-Instruct, ~6 GB) is downloaded from
   Hugging Face on first start. The result card then shows `engine: qwen2.5-3b + LoRA T1b ...`.

Measured speed (same essay settings, our runs):

| Hardware | ~100 words (8 sentences) | ~450 words (25 sentences) |
|---|---|---|
| CPU (bf16, 15 GB RAM) | 100 s | about 260 s for 294 words |
| Google Colab T4 GPU (4-bit) | 6.3 s | about 18 s |

Time grows with the number of sentences, because the model writes one label per sentence. CPU works but is slow.

### 4. Run on a free GPU (Google Colab)

Open [notebooks/colab_gpu.ipynb](notebooks/colab_gpu.ipynb) in Colab (Runtime → Change runtime type → T4 GPU),
set `ADAPTER_URL` and `ADAPTER_CONFIG_URL` in the first cell (the repository is private, so the notebook asks for a GitHub token with read access), and run the cells from top to bottom. The last cell prints a link
to the web app. The tunnel link is public while the notebook runs, so stop the notebook when you are done.

## Configuration

| Environment variable | Meaning |
|---|---|
| `ARGUE_ADAPTER` | Adapter folder (default: `./adapter`). |
| `ARGUE_BASE` | Base model id (default: `Qwen/Qwen2.5-3B-Instruct`). |
| `ARGUE_MOCK=1` | Force demo mode even when an adapter is present. |

Windows PowerShell example: `$env:ARGUE_MOCK = "1"; python -m uvicorn app:app --port 8765`

## API

| Endpoint | Description |
|---|---|
| `GET /api/info` | Which engine is running. |
| `POST /api/score` | Body `{"text": "...", "target": 300}` → score, sentence labels, rubric, confidence, issues, feedback. |
| `GET /api/prompt?type=argumentative` | Random prompt (`argumentative`, `opinion`, `narrative`, `independent`). |
| `GET /api/exam` | Three prompts for the mock exam. |
| `POST /api/ocr` | Multipart image → text. |
| `GET/POST /api/discussion` | Read / add messages. |

```bash
curl -X POST localhost:8765/api/score -H "Content-Type: application/json" \
     -d '{"text": "Should schools require uniforms? I believe ...", "target": 300}'
```

Interactive docs: http://localhost:8765/docs

## Repository layout

```
app.py                 FastAPI server and endpoints
scorer.py              demo engine, model engine, rubric, confidence, language checks, fairness note
(../src/argue_score_lib.py   prompt format and output parser shared with the training code; not duplicated here)
static/index.html      the whole front end (one file, no build step)
adapter/               put the LoRA adapter here (not stored in git)
notebooks/colab_gpu.ipynb   run the app on a Colab GPU
examples/              a sample essay (451 words) for testing
```

## How scoring works

1. The essay is split into sentences and numbered.
2. The model (prompt `score_first`) writes `{"score": k, "labels": "1:LD 2:PO 3:CL ..."}`. Before it writes the
   score, we read the probability of each digit 1–6 to get the confidence.
3. The labels become the argument map; the rubric bars and the explanation are **derived from the labels and
   the score by rules** (the model does not output them), so treat the four rubric values as estimates.
4. Spelling / grammar / style marks come from simple pattern rules, not from the model.

## Limitations

- Demo mode uses heuristics; only the real model reflects the research results.
- The system was trained on US school argumentative essays; other genres (narrative, TOEFL-style) are outside the
  training data, so scores there are less reliable.
- Language checks are basic (a short list of common errors and patterns).
- CPU inference is slow; GPU is recommended.
- Data and model licences: check the licence of the training data before redistributing the adapter or any
  derived data.

## Results from the research (for context)

On the held-out private test, the T1b system reached QWK 0.790 ± 0.001 (3 seeds). See the paper / project notes
for the full protocol and caveats.

## Licence

The repository's root `LICENSE` applies to the code. The adapter and the data it was trained on may have their own terms.
