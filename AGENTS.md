# SakhiScreen - instructions for Codex

Goal: ship a working, original, multilingual cancer screening information retrieval prototype for BharatGen Embeddathon. Keep changes small and testable.

## Non-negotiable constraints
- Param 2 Embedding is the only AI model that may run in the product. No LLM, translation, OCR, speech model, alternative embeddings or AI reranker. No OpenAI runtime API or model fallback. Codex may write/review code only.
- Preserve English corpus for the cross-language evaluation. Do not put benchmark questions or translations into the indexed corpus; do not tune on the final evaluation set.
- All model calls must use src/embeddings.py and be disclosed in README. Compare real semantic retrieval with exact token overlap on the same corpus.
- Use only public sources and synthetic general queries. Never ingest company or patient data. Do not claim clinician approval or medical accuracy. Do not diagnose, triage or recommend individual treatment. Display source URLs, relevance (not confidence) and limitations.
- Read event API documentation supplied by the user locally, not private credentials in chat. The supplied adapter assumes the publicly documented OpenAI-style schema; verify the exact event URL, auth, model ID, instruction format, dimensions and response shape. Do not guess them. Do not print or commit secrets; never inspect or display the real .env unless necessary, and never show its contents. Use one minimal smoke test after configuration.
- Do not invent evaluation results or report mock tests as real model runs. Do not deploy with the private event key or share the key. Keep raw vector cache local unless organizers authorize redistribution. No runtime fallback if the API is unavailable.
- Keep public repo layout README.md, .env.example, .gitignore, requirements.txt, src/, data/, evaluation/, tests/, extra/.

## Definition of done
1. `python -m pytest -q` passes.
2. With team-provided config, `python -m src.build_index` succeeds and the app answers in at least two languages by retrieving existing English cards.
3. `python -m evaluation.run` produces real output and metrics. Record failed queries and limitations honestly. Include per-language results and out-of-scope behavior. Never mark API validation complete without real calls.
4. `python -m streamlit run src/app.py` works locally. Test at least English and two Indian-language queries. No invented source or answer.
5. README contains setup, architecture, source attribution, exact model-call inventory, actual test results and limitations. Review `git status` and `git diff` for secrets before pushing. Team leader handles official submission.
