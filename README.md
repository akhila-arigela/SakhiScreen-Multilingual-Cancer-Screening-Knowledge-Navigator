# SakhiScreen

**Ask in your language. Find source-attributed screening information.**

SakhiScreen is a research prototype for frontline healthcare workers in India who need to find educational information about common cancer screening in regional languages. It retrieves existing English knowledge cards from general English, Hindi, Telugu and Marathi questions. No answers are generated at runtime. It is not a medical device, screening eligibility engine, triage system or diagnostic tool; the corpus requires qualified clinical review before field use.

## Architecture

Public source summaries -> Param 2 document embeddings -> local NumPy vector index.

User question -> Param 2 query embedding -> cosine similarity -> top 3 stored cards with source links. An exact-token-overlap search of the same cards is shown separately as a non-AI baseline. It has no translation or transliteration, deliberately illustrating the cross-script problem; it is not a competitive multilingual lexical baseline.

## Quick start (Windows PowerShell)

Run from the project root using Python 3.10 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Set the full HTTPS embedding endpoint, team API key and other fields **exactly as specified in the registered team's event documentation**. The event API documentation was not available in this project during the final audit, so the endpoint, authentication, model ID, instruction format, dimensions and response schema remain unverified. The current adapter assumes bearer authentication and an OpenAI-style request/response (`input`, optional `model`/`dimensions`/`instruction`, response `data[].index` and `data[].embedding`). Do not use it against the event service until those assumptions have been checked against organizer documentation. Never commit `.env` or share the private key.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.build_index
.\.venv\Scripts\python.exe -m evaluation.run
.\.venv\Scripts\python.exe -m streamlit run src/app.py
```

macOS/Linux: use `.venv/bin/python` instead of `.\.venv\Scripts\python.exe`, and `cp .env.example .env`.

## Runtime model-call inventory (complete for supplied code)

Static audit of `src/`, `evaluation/` and `tests/` found one network inference call: `requests.post` inside `src/embeddings.py:ParamClient.embed`. No other runtime model clients, endpoints, model packages, rerankers, or generated-answer calls were found. Every request is routed through this method to the configured Param 2 Embedding endpoint. The exact event contract is not verified, so this inventory describes the code's current behavior, not a confirmed successful event API call.

| Caller | Input | Purpose | When |
|---|---|---|---|
| `src/retrieval.py:load_index` via `src/build_index.py` | Each English card title + body; batches of `BHARATGEN_BATCH_SIZE`; no query instruction | Document embeddings for the local index | On first build or cache miss; `--rebuild` forces fresh calls. With 17 cards and batch size B, this is `ceil(17/B)` requests. |
| `src/app.py` via `src/retrieval.py:build` | One submitted general question; query instruction follows `BHARATGEN_INSTRUCTION_MODE` | Query embedding for semantic search | One request per submitted nonempty search, plus document embedding requests if the index cache is missing. |
| `evaluation/run.py` via `src/retrieval.py:build` | Each of the 28 synthetic evaluation queries; same query settings as app | Live semantic benchmark | One request per query, plus document embedding requests on a cache miss. A full live run has not been recorded. |

The exact-token keyword search and metrics are deterministic code, not model calls. Cosine similarity and normalization are deterministic arithmetic. No re-ranker, LLM, other model, runtime translation, speech recognition or OCR is used. Codex/ChatGPT helped prepare the starter code and dataset, not runtime inference. Mock tests use artificial vectors solely for software testing; they are not model output and are not used in the app.

## Knowledge base and credits

`data/cards.json` contains 17 English, author-prepared paraphrased educational cards; every card cites a public source. Sources: Indian Cancer Society, WHO breast cancer, cervical cancer and oral health fact sheets, National Cancer Institute screening overview, the Indian Government Press Information Bureau section “Screening for Common Cancers at Primary Healthcare Centres,” IARC recommendations for India and NHS mouth cancer symptoms. Links are in each record. The PIB link is a page containing this screening section; the section heading is used as the card attribution, not the page's unrelated main headline. These are not official guideline excerpts or clinician-approved translations. Source information can change; verify locally applicable programmes before use.

Model: [BharatGen Param 2 Embedding](https://bharatgen.com/models/text/param-2-embedding/), [technical launch notes](https://bharatgen.com/blogs/introducing-param-2-embedding-model/), [model card and Apache 2.0 weights](https://huggingface.co/bharatgenai/Param2-Embedding-1.4B). Libraries: NumPy, Requests, python-dotenv, Streamlit and Pytest; see requirements.txt.

## Evaluation

`evaluation/queries.csv` contains 28 synthetic, manually labeled questions: 24 answerable (six per language across English, Hindi, Telugu and Marathi), and four out-of-scope. Multiple expected IDs are accepted where cards overlap. These are small, authored examples, not a blinded clinical benchmark; native-speaker and clinician review is outstanding. No actual patient data is used. The corpus and query set are separate. Benchmarking uses the same corpus for each retrieval method. Hit@1 and Hit@3 mean at least one expected card appears in the first 1 or 3 positions, respectively; MRR@3 measures reciprocal rank of the first expected hit. Out-of-scope abstention is reported separately, not counted as a retrieval hit. A threshold is optional and off by default; calibrate it on a separate development set, not on this benchmark.

### Verified results and current status

- Unit tests: `python -m pytest -q` passed, **5 passed**. Dependency check: `python -m pip check` reported no broken requirements. Local Streamlit startup and its health endpoint succeeded; the page loaded without Streamlit exceptions, and English/Hindi/Telugu/Marathi example selection was checked. These UI checks did not submit a search or call the event API.
- Exact-token keyword baseline, 24 answerable questions: Hit@1 = 5/24 (20.83%); Hit@3 = 5/24 (20.83%); MRR@3 = 0.2083. By language, English Hit@1/Hit@3/MRR@3 = 0.8333/0.8333/0.8333; Hindi, Telugu and Marathi = 0/0/0. It abstained on 3/4 out-of-scope queries overall (English 0/1, Hindi 1/1, Telugu 1/1, Marathi 1/1), so one out-of-scope query received keyword matches. The recorded outputs include every query, expected IDs, retrieved IDs and hit flags so misses and the false match can be inspected per query. This is the deterministic exact-token baseline only, not Param 2 performance. The recorded files contain all 28 query rows and match `evaluation/queries.csv` in order.
- Param 2 results: **not measured**. No `live_param_outputs.json` or `live_param_summary.json` exists. The local event API documentation was unavailable, so no live evaluation or API validation is claimed. Do not report the keyword baseline as semantic model performance.
- Reproducibility: `requirements.txt` contains version ranges, not a fully pinned lock file. The test environment was Python 3.12; use the commands above and record the environment used when reproducing results.

Reproduce only the non-AI baseline with `python -m evaluation.run --keyword-only`. See `evaluation/keyword_only_outputs.json` and `evaluation/keyword_only_summary.json`. Live runs write `evaluation/live_param_outputs.json` and `evaluation/live_param_summary.json` only when completed. Do not treat the existing cached vectors as proof of current API availability or as live evaluation results.

## Safety, limitations and future work

- For general education only. Source relevance is not disease probability, medical certainty or clinical validation. Personal symptoms require professional assessment. Out-of-scope or ambiguous retrieval can fail; the app displays candidate information and does not pretend to answer questions. A threshold must be validated separately.
- No patient records, identities, or proprietary employer information. User text is sent to the team-configured API; enter only synthetic or non-identifying educational questions. No query text is persisted by this app (the evaluation script saves authored test queries/results). API provider data handling is not verified.
- Input is multilingual; returned cards are English. A future version could provide clinician-reviewed regional-language content, with no translation model required. Review programme availability locally and conduct field usability testing with frontline workers.
- Private event access may expire. A public demo is optional; include a recorded genuine local demonstration and actual evaluation instead of sharing the event key or silently substituting a model. Do not commit raw vector caches without permission.

## Repository layout

- `src/`: UI, sole model adapter, index and retrieval
- `data/`: source-attributed cards
- `evaluation/`: labeled queries, scripts, measured outputs
- `tests/`: deterministic unit tests and mock API tests
- `extra/`: optional actual demo video/screenshots and presentation
- `AGENTS.md`: Codex guardrails and definition of done
