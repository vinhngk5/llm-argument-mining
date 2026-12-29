# ArguScore

**Essay scoring with argument analysis.** ArguScore reads the argument structure of an English essay
(lead, position, claims, evidence, counterclaims, rebuttals, conclusion), then gives a holistic score from 1 to 6
with the probability of each score.

> Tiếng Việt: xem [README.vi.md](README.vi.md). This folder (`argue-then-score/web/`) is a self-contained web demo inside the
> `llm-argument-mining` repository; it does not modify any other part of the repository.

It is the web demo of the research project *Argue-then-Score*: Qwen2.5-3B-Instruct + LoRA adapter T1b
(score-first, seed 43), loaded in 4-bit NF4 on a CUDA GPU, the same setup as the experiments.

**There is one engine: the model.** Sentence labels, the score and P(score = 1..6) all come from the model.
There is no rule-based scorer, no rubric estimate, no spelling checker and no fallback engine:

* the server does not start if the adapter is missing or no CUDA GPU is visible;
* if the model output cannot be parsed, the request returns an error instead of a score.

> **Study aid, not a replacement for a teacher.** Scores are model estimates. In our validation experiments
> LLM scorers rated essays by English-language learners about 0.11 standard deviations lower on average
> (Qwen T1b); the app shows a fairness note with every result.

## Features

| Part | What you can do |
|---|---|
| **Practice** | Pick a task type (Argumentative, Opinion, Narrative, Independent/TOEFL-style), get a random prompt or paste your own, write with live word / character / sentence counters, a target length and a timer, and submit. |
| **Off-topic check** | When a prompt is provided, the base Qwen2.5-3B-Instruct (LoRA switched off) checks in one forward pass whether the essay addresses the prompt's subject; off-topic essays immediately receive `0 / 6` with an off-topic notice and no extra sections. |
| **Step 1: argument analysis** | Sentence-by-sentence argument map (Lead, Position, Claim, Counterclaim, Rebuttal, Evidence, Concluding Statement), what is present and what is missing, with sentence numbers. |
| **Step 2: score** | Score 1–6 and a one-line link between the detected structure and the score. |
| **Confidence** | Probability of each score 1–6 read from the model's next-token distribution, plus a High / Medium / Low level. |
| **Compare with the base model** (optional) | Tick the box next to "Submit": the same essay is also run through the untuned Qwen2.5-3B-Instruct (see below). |
| **Fairness note** | Reminder about lower scores for English-language learners. |
| **Annotated essay, feedback** | Your essay coloured by argument role; tips built from the labels (missing position, evidence, counterclaim, rebuttal, conclusion, length). |
| **Mock Exam** | 3 tasks, 60-minute countdown, auto-submit at 00:00, total score out of 18. |
| **My Progress** | Score history and skill progress, stored in your browser. |
| **Discussion** | A simple message board (stored in `discussion.json` on the server). |
| **Settings** | Interface language: English or Vietnamese (feedback and explanations follow it). |
| **Photo upload (OCR)** | Turn a photo of a handwritten essay into text: EasyOCR finds the lines, TrOCR (`microsoft/trocr-base-handwritten`, MIT) reads them; always proofread the result. |

### Comparison with the base model

The comparison uses the same 4-bit weights with the LoRA adapter switched off (`PeftModel.disable_adapter`),
the same prompt and decoding, so no second model is loaded. The base score is the most probable digit after
`{"score": ` (the way T1b's score is chosen); its sentence labels are shown only if its JSON output parses,
together with the share of sentences where both models agree. Scoring takes about twice as long.

## Run it

You need an NVIDIA GPU with CUDA (a free Colab T4 is enough). The base model Qwen/Qwen2.5-3B-Instruct (~6 GB)
is downloaded from Hugging Face on first start.

### On Google Colab (recommended)

Open [notebooks/colab_gpu.ipynb](notebooks/colab_gpu.ipynb) in Colab (Runtime → Change runtime type → T4 GPU),
set `ADAPTER_URL` and `ADAPTER_CONFIG_URL` in the first cell (the repository is private, so the notebook asks for a
GitHub token with read access), and run the cells from top to bottom. The speed-check cell stops with an error if
the server is not running the model on the GPU.

### On your own CUDA machine

```bash
git clone -b duong/argue-then-score https://github.com/vinhngk5/llm-argument-mining.git
cd llm-argument-mining/argue-then-score/web
pip install -r requirements.txt
# put adapter_config.json and adapter_model.safetensors (~120 MB) in ./adapter (see adapter/README.md)
python -m uvicorn app:app --port 8765     # open http://localhost:8765
```

The adapter is not in this repository because it is larger than GitHub's 100 MB file limit; download link:
`<ADAPTER_DOWNLOAD_LINK>`. Keep the repository's `argue-then-score/src/` folder: the app reads
`argue_score_lib.py` (prompt format and output parser shared with the training code) from there.

Measured speed (our runs, Colab T4, 4-bit): about 6–10 s for a ~100-word essay and 17–18 s for a ~450-word essay
(25 sentences). Time grows with the number of sentences, because the model writes one label per sentence.
Results on the GPU are deterministic (same essay, same probabilities).

## Configuration

| Environment variable | Meaning |
|---|---|
| `ARGUE_ADAPTER` | Adapter folder (default: `./adapter`). |
| `ARGUE_BASE` | Base model id (default: `Qwen/Qwen2.5-3B-Instruct`). |
| `TROCR_DIR` | Local TrOCR folder for photo upload (default: `~/trocr_model`); without it OCR falls back to EasyOCR. |

## API

| Endpoint | Description |
|---|---|
| `POST /api/score` | Body `{"text": "...", "prompt": "...", "target": 300, "lang": "en", "compare": false, "feedback": true}` -> when off-topic against `prompt`, returns `{"off_topic": true, "score": 0, ...}`; otherwise returns score 1-6, status, sentence labels, counts, confidence, reasoning, model-written feedback, fairness note (and `compare` when `"compare": true`). |
| `GET /api/prompt?type=argumentative` | Random prompt (`argumentative`, `opinion`, `narrative`, `independent`). |
| `GET /api/exam` | Three prompts for the mock exam. |
| `POST /api/ocr` | Multipart image → text. |
| `GET/POST /api/discussion` | Read / add messages. |

```bash
curl -X POST localhost:8765/api/score -H "Content-Type: application/json" \
     -d '{"text": "Should schools require uniforms? I believe ...", "target": 300, "compare": true}'
```

Interactive docs: http://localhost:8765/docs

## Folder layout

```
app.py                 FastAPI server and endpoints
scorer.py              the model engine, confidence, base-model comparison, text built from the labels
ocr_hw.py              handwriting OCR (EasyOCR line detection + TrOCR)
(../src/argue_score_lib.py   prompt format and output parser shared with the training code; not duplicated here)
static/index.html      the whole front end (one file, no build step, English/Vietnamese)
adapter/               put the LoRA adapter here (not stored in git)
notebooks/colab_gpu.ipynb   run the app on a Colab GPU
examples/              a sample essay (451 words) for testing
```

## How scoring works

1. The essay is split into sentences and numbered.
2. The prompt is built exactly as in training (`argue_score_lib.SYSTEM`, `build_user_text(..., "score_first")`)
   and the prefix `{"score": ` is added. We read the probability of each digit 1–6 (confidence), force the best
   digit, then let the model write the sentence labels greedily; `parse_output` reads them.
3. The labels become the argument map; the feedback tips and the "present / missing" list are worded from the
   labels the model assigned. Nothing else changes the score.

## Limitations

- GPU only: without a CUDA GPU the server does not start.
- The model was trained on US school argumentative essays; other genres (narrative, TOEFL-style) are outside the
  training data, so scores there are less reliable. No language detection: non-English text is still scored.
- The sentence splitter only splits before an upper-case letter or digit, so text written all in lower case can
  be rejected as "fewer than 2 sentences".
- The confidence level is a heuristic on the output probabilities and has not been calibrated.
- Data and model licences: check the licence of the training data before redistributing the adapter.

## Results from the research (for context)

On the held-out private test, the T1b system reached QWK 0.790 ± 0.001 (3 seeds). This is the research result,
not a separate measurement of the web app.

## Licence

The repository's root `LICENSE` applies to the code. The adapter and the data it was trained on may have their own terms.
