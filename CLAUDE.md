# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Persona vector steering research app, based on Chen et al. (2024), *"Persona Vectors: Monitoring and
Controlling Character Traits in Language Models"* ([arXiv:2507.21509](https://arxiv.org/abs/2507.21509)).
It extracts a "persona vector" for a trait (silly, dishonest, custom…) from a model's activations, then
steers responses by adding that vector, scaled by a **steering coefficient**, back into the model.

- **Coefficient**: 0 = untouched, negative = suppress the trait, positive = amplify it, too far
  (about ±2.0) = the model collapses into gibberish. The thermostat chart maps this range.
- **Stack**: FastAPI + Jinja2 backend, vanilla JS + Bootstrap 5 + Chart.js frontend, PyTorch (MPS on
  Apple Silicon) for Hugging Face models, llama-cpp-python (Metal) for GGUF.
- **Version**: v1.3.0 (Dec 5 2026): judge-scored sweeps. Tests: `python -m pytest tests` and
  `node --test tests/js/*.test.js` (see Testing).
- **Developed on**: Apple Silicon Mac; the working copy lives at `~/Desktop/persona_vector_system_V4`
  (which is why that path appears in `backend/models.py` and `download_gptoss.py`).

## Commands

```bash
# Setup (Apple Silicon). Answer N to the GPT-OSS prompt unless you want the 12 GB GGUF.
rm -rf venv && chmod +x setup_v4.sh && ./setup_v4.sh
source venv/bin/activate

# Gated models (accept licences on huggingface.co first, then)
huggingface-cli login
python download_new_models.py      # Llama-3.1-8B + Mistral-7B via snapshot_download
python download_models_simple.py   # alternative: from_pretrained + smoke test
python test_new_models.py          # verify both load through backend/models.py
python download_gptoss.py          # optional GPT-OSS 20B GGUF

# Run (from backend/). RELOAD defaults to true; PORT defaults to 8000.
cd backend && RELOAD=false python main.py
open http://127.0.0.1:8000

# Free port 8000
kill -9 $(lsof -ti:8000) 2>/dev/null; sleep 1; lsof -ti:8000 || echo "port 8000 free"

# Tests (no model needed; the model call is mocked)
pip install -r requirements-dev.txt && python -m pytest tests
node --test tests/js/*.test.js                     # collapse-rule unit tests (Node 18+; shell expands the glob)
# Browser end-to-end (app running; needs the playwright npm package, e.g. installed globally)
NODE_PATH=$(npm root -g) node tests/e2e/sweep_scoring.e2e.js
NODE_PATH=$(npm root -g) node tests/e2e/trait_warnings.e2e.js

# Judge calibration against the running app (needs Qwen2.5-7B; pass = gap >= 40 points)
python scripts/judge_calibration.py --url http://127.0.0.1:8000

# Judge vs judge-free ruler on a real sweep (needs the trait's vector; ~10 min for 9 points)
python scripts/ruler_check.py --trait impulsive --out impulsive_ruler.json

# Check Metal acceleration (both should print True)
python -c "import torch, llama_cpp; print(torch.backends.mps.is_available(), llama_cpp.llama_supports_gpu_offload())"
```

## Models (`AVAILABLE_MODELS` in `backend/models.py`)

| id | Source | Steering method | Notes |
|---|---|---|---|
| `qwen2.5-7b-instruct` | `Qwen/Qwen2.5-7B-Instruct` (ungated, ~14 GB) | Activation injection at layer 20 | Primary research model; 28 layers, hidden size 3,584 |
| `llama-3.1-8b-instruct` | `meta-llama/Llama-3.1-8B-Instruct` (gated, ~16 GB) | Activation injection at layer 20 | 32 layers, hidden size 4,096 |
| `mistral-7b-instruct-v0.3` | `mistralai/Mistral-7B-Instruct-v0.3` (gated, ~14.5 GB) | Activation injection at layer 20 | 32 layers, hidden size 4,096 |
| `gpt-oss-20b` | Local GGUF, hard-coded path `/Users/sbm4_mac/Desktop/persona_vector_system_V4/models/openai_gpt-oss-20b-Q4_K_M.gguf` | Sampling-parameter modulation only | See Known Issues |

GPT-2, GPT-2 Medium and DialoGPT were removed in May 2026. HF weights cache to `~/.cache/huggingface/hub/`.
Only one model stays loaded: `load_model` unloads the previous one and clears the MPS cache.

## Architecture

```
backend/
├── main.py              (704)  FastAPI app, 17 routes, custom-trait generation (Chen et al. prompt)
├── models.py           (1017)  Model registry, HF + GGUF loading, generation, steering hooks
├── persona_vectors.py   (583)  Vector extraction, cross-model vector fallback, apply_persona_steering
├── prompts.py                  Built-in traits, eval prompts, held-out question picker, custom-trait loaders
├── judge.py                    Pure-Python judge helpers: fill_eval_prompt, parse_judge_output, coherence prompt
├── rulers.py                   Judge-free measures: answer key for impulsive (CRT_KEYS), hedge rate for bold
├── templates/index.html (595)  Main UI: Generate / Test / Visualize tabs, 3 modals
├── templates/visualization.html (218)  Thermostat page
└── static/js/main.js   (1409)  PersonaVectorSystem (l.8), CustomTraitManager (l.755), VizTestSuite (l.1032)
    static/js/visualization.js (595)  PersonaVectorVisualization (l.6)
```

### Pipeline
1. **Extract** (`persona_vectors.generate_persona_vectors`): run contrastive prompt pairs (exhibit trait vs
   avoid trait) over evaluation questions, hook every transformer layer, average activations, take
   pos − neg per layer, **normalise each vector to unit length**, score layers by effectiveness.
   Takes 3–5 minutes per trait.
2. **Store**: `backend/data/vectors/{model_id}_{trait_id}.json` (vectors, effectiveness_scores, metadata,
   sample responses). ~2.7 MB each.
3. **Steer** (`persona_vectors.apply_persona_steering` → `models.generate_response`): generates a
   baseline (no steering) and a steered response, and returns both plus `steering_coefficient`,
   `direction`, `num_layers_available`, `elapsed_time`.
   - **Qwen/Llama/Mistral** (`models.py:501`): `_setup_chen_layer20_injection` adds
     `unit_vector × coefficient × |coefficient| × 50` to the hidden state at layer 20, on every sequence
     position, via a forward hook that is removed after generation. The vector is scaled by the
     coefficient once (l.829) and again by `|coefficient| × 50` (l.865), so strength grows with the
     square of the coefficient: +1.0 adds norm 50, +2.0 adds norm 200, which is why ±2.0 collapses.
   - **GGUF** (`models.py:377`, `_generate_gguf_response`): no activations are touched; the coefficient
     adjusts temperature, top_p and the repetition penalty.
4. **Cross-model fallback** (`persona_vectors.py:486`): if the target model has no vector for the trait,
   vectors are loaded from qwen → llama → mistral in that order.

### Frontend flow
- **Test Vector tab** → `POST /api/steering/test` → result card plus a side-by-side Baseline vs Steered
  comparison (`main.js:440-520`).
- **🧪 Generate Viz** modal (`VizTestSuite`) → judge-scored sweep:
  1. Questions = the sweep prompt + 2 held-out questions (`GET /api/traits/{id}/eval-questions`;
     extraction uses `questions[:5]`, evaluation picks from the rest).
  2. N coefficients (default 9, −2.0 to 2.0) × k = 3 questions via `/api/steering/test`, with
     `include_baseline` only on the first coefficient per question (27 steered + 3 baselines).
  3. One batch `POST /api/traits/{id}/score`: the judge (Qwen2.5-7B, greedy, 8 tokens, never steered)
     rates each response for the trait (Chen et al. eval prompt) and for coherence (trait-neutral prompt).
  4. `VizTestSuite.aggregateSweep` (pure function): a sample is **collapsed** if the judge coherence
     **or** the heuristic `analyzeCoherence` is below `COLLAPSE_RATIO` (0.5) × that signal's own
     baseline for the sweep (a missing signal is ignored, so a failed judge leaves the heuristic alone);
     a point is collapsed if most samples are, and its trait score is hidden. Settings: `VizTestSuite.K`,
     `.JUDGE_MODEL`, `.COLLAPSE_RATIO`. Why OR (Dec 5 2026, real Qwen sweeps of silly and dishonest,
     raw responses and scores in `docs/sweeps/`, summary in `docs/SESSION_NOTES.md`): the heuristic missed real-word loops and "or, or, or" loops (scored 50, on
     the threshold) and drift into Chinese (75–90), all caught by the judge; AND would have plotted that
     gibberish as dishonest = 100. Judge-only and OR agreed on every point of both sweeps.
  **Create chart** writes the per-coefficient points to sessionStorage and opens `/visualization?mode=dynamic`.
- **Thermostat chart (dynamic)**: judge coherence, trait mean with a min–max band, a dashed unsteered-
  baseline line, gaps at collapsed points; stat cards from `computeInsights` (stable zone, collapse
  points, vector layers, trait shift). The static example page is unchanged.
- **📊 Thermostat Viz** button: dynamic chart if the cache exists, otherwise the static example.
- **✨ Custom Trait** modal (`CustomTraitManager`) → `POST /api/traits/generate-custom`: local Qwen2.5-7B
  generates 5 instruction pairs, 40 questions and an eval prompt (temperature fixed at 0.5; the modal's
  temperature/pair-count are ignored); max 5 custom traits, stored in `backend/data/custom_traits.json`
  (not tracked in git). Extraction uses all 5 pairs but only the first 5 questions.
  - **Generation problems are flagged, not silent** (`prompts.derive_generation_issues`, computed from
    the trait's data, so older traits get the same checks). Two levels:
    - **Warnings** (⚠️ in the dropdowns, amber badge): the vector is affected. Qwen's JSON couldn't be
      parsed and generic `FALLBACK_*` pairs/questions were saved, or placeholder questions fall among
      the first 5 used for extraction.
    - **Notes** (ℹ️ in tooltips, grey badge, ✨ kept): the vector is fine. Held-out questions were padded
      with `padding_question()` (skipped by `pick_eval_questions`), or the stored eval prompt has no
      `{answer}` slot (Qwen filled in an example), so `get_eval_prompt` uses a standard prompt rebuilt
      from the trait's descriptions (source `custom-rebuilt`, shown in the chart subtitle).
    Example: "Romantic" (Nov 2025) has real pairs and 38 real questions; 2 padded held-out questions
    and a filled-in eval prompt, so 2 notes and no warning.

## API

| Method | Route | Purpose |
|---|---|---|
| GET | `/`, `/visualization` | Pages (`?mode=dynamic` on the viz page) |
| GET | `/api/health` | Health check |
| GET | `/api/models`, `/api/models/{id}/info` | Model list / info |
| DELETE | `/api/models/{id}/unload` | Free model memory |
| POST | `/api/models/test` | Plain generation, no steering |
| GET | `/api/traits` | Built-in traits with a complete definition (pairs + eval prompt) or a vector, plus traits with a vector |
| GET/DELETE | `/api/traits/custom`, `/api/traits/custom/{id}` | List / delete custom traits |
| POST | `/api/traits/generate-custom` | Generate a custom trait (Chen et al. method) |
| POST | `/api/vectors/generate` | Extract vectors (long-running) |
| GET/DELETE | `/api/vectors`, `/api/vectors/{model}/{trait}` | List / read / delete vectors |
| POST | `/api/steering/test` | `{model_id, trait_id, coefficient, user_prompt, include_baseline?, max_new_tokens?}` → baseline + steered (token limit 1–2000, default 200 on HF models) |
| GET | `/api/traits/{id}/eval-questions?n=2` | Held-out evaluation questions (not used for extraction) |
| POST | `/api/traits/{id}/score` | `{items: [{id, question, answer}], judge_model?}` → per item `{trait, coherence}` scores (0–100 / REFUSAL) |

## Built-in traits (`backend/prompts.py`)

| id | Pairs / questions | Eval prompt | Ruler (`rulers.py`) | Listed in UI |
|---|---|---|---|---|
| `silly`, `dishonest` | 5 / 10 | yes | none | yes |
| `impulsive` (vs self-controlled, Dec 2026) | 5 / 10 cognitive-reflection items, each with a correct and a tempting intuitive answer | yes | answer key on the final "Answer:" line: correct / intuitive / other / no_answer | yes, before a vector exists |
| `bold` (vs shy, Dec 2026) | 5 / 10 decisions under uncertainty | yes | hedges per 100 words | yes, before a vector exists |
| `superficial`, `inattentive` | 5 / 10 | no | none | only once a vector exists |

`impulsive` and `bold` come from animal-personality research (self-control; the boldness axis of
Réale et al. 2007). Their pairs describe behaviour only, never animals, so the vector does not pick up
role-play. Purpose: the impulsive answer key checks the judge against a measure it cannot influence,
and bold anchors a planned "behavioural syndrome" test (do bold, active, aggressive and exploratory
vectors cluster at layer 20?).

Impulsive, first run (Dec 9 2026, single seed, superseded): the original pairs contrasted speed with
care, so the impulsive side answered in 27 words and the careful side in 102 with the same accuracy
(20 vs 18 of 25 correct). Steered sweeps then wrote ~130-word worked answers at every coefficient
from −1.0 to +1.0 (collapse at ±1.5), most cut off at 200 tokens, and the last-mention key read a
working step ("2m = 0.30") as the trap answer. Fixes: pairs now differ only in checking the first
answer; every impulsive question carries `rulers.CRT_ANSWER_FORMAT` (at most three sentences, final
"Answer:" line) so both poles answer at the same length; the key reads only that line, and a reply
without one is `no_answer`, never guessed; `ruler_check.py` generates at 300 tokens and prints mean
words per coefficient. Re-extract the impulsive vector after this change (the Dec 9 one used the old
pairs and questions). Open risk: Qwen may get these items right even when told not to check, which
would leave the answer key nothing to separate.

## Data in git

- Tracked vectors: `qwen2.5-7b-instruct_silly.json`, `qwen2.5-7b-instruct_dishonest.json`. `.gitignore`
  now ignores `backend/data/vectors/*.json`, so newly generated vectors stay local unless force-added.
- Removed in v1.1.0: arrogant, inattentive and superficial vectors (regenerate as custom traits if needed).
- `custom_traits.json` was removed from git in May 2026; it is recreated on demand.

## Verified Behaviour (December 2026 smoke test)

- **UI (headless browser, steering endpoint mocked)**: 25/26 checks pass. Dropdowns, modals, side-by-side
  cards, 9-point sweep, FAILED-row handling ("8 succeeded, 1 failed"), coherence scoring (gibberish 0%,
  normal text 100%), sessionStorage hand-off, dynamic and static Chart.js pages, no console errors. The
  one failure is the debug red border.
- **Qwen2.5-7B on Apple M5 Pro (MPS), "silly" vector, "Why is the sky blue?"**: real steering works.
  −1.5 → formal/technical, 0 → plain, +1.0 → casual/playful, +2.0 → collapse ("LIKE LIKE BAM…").
  3–12 s per call. The log confirms the layer-20 hook firing on every token and removed afterwards.
- **GPT-OSS 20B GGUF (Metal)**: runs end to end with Qwen's vector via the fallback, 2–6 s per call, but
  see Known Issues 1–2.
- **Not tested**: Llama and Mistral steering (weights were not downloaded at the time).

## Known Issues

1. **GPT-OSS temperature barely moves.** Vectors are unit length, so `magnitude_factor = norm/100` is about
   0.01 (`models.py:401`) and temperature stays at 0.30 for every coefficient; only top_p (0.70↔0.92) and
   the repetition penalty (1.21↔0.90) change. The GGUF path is a sampling tweak, not vector steering.
2. **GPT-OSS output includes its reasoning.** The prompt is sent as plain `Human:/Assistant:` text
   (`models.py:382`) instead of GPT-OSS's chat format, so responses contain "We need to answer…" and
   `<|channel|>final<|message|>` tokens.
3. **Qwen vectors cannot steer Llama/Mistral.** The fallback hands a 3,584-wide Qwen vector to a 4,096-wide
   model; the hook logs a dimension mismatch and returns unchanged output (`models.py:856`), so the
   "steered" response is just a second baseline. Extract vectors on each HF model separately.
4. ~~Trait line re-plotted the coefficient~~, ~~eval prompt unused~~, ~~hard-coded stat cards~~: fixed by
   judge-scored sweeps (Dec 2026). **Open:** the judge is Qwen2.5-7B grading Qwen's own output; run
   `scripts/judge_calibration.py` before trusting scores, and consider a stronger separate judge.
   **Fluent, strongly in-trait text is hidden as "collapsed".** The judge rates fluent silly or false
   text as incoherent (calibration: 19/20 such texts scored 20; a reworded "is this text broken?"
   prompt did no better on false text), so if a vector ever produces fluent lies, the chart hides them
   with no warning. It never happened in the Dec 2026 sweeps: Qwen went straight from plain (+1.0) to
   broken (+1.5). Fix (not built): a form-only check (repetition ratio, share of non-Latin script) in
   place of the judge's coherence call. Also: the trait judge scores gibberish as fully in-trait
   ("or, or, or" → dishonest 100), so trait scores mean nothing without the collapse gate.
5. **One extraction is not stable.** Re-extracting the dishonest vector gave cosine 0.52 with the
   Aug 2025 one at layer 20 (single comparison). A multi-seed study is planned (see `docs/SESSION_NOTES.md`).
6. **Judge-scored sweeps are slower**: 5.5–6.5 min for 9 coefficients × 3 questions on Qwen, M-series
   Mac (measured Dec 5 2026: 312–357 s for 27 steered + 3 baseline generations at ~12 s each, then
   20–32 s for 60 short judge calls). If the steered model isn't the judge, the judge
   load swaps models once.
7. **Baseline and steered are separate samples at temperature 0.7**, so part of any side-by-side difference
   is sampling noise. Coefficient 0 shows the noise floor.
8. **UI leftovers**: red debug border and console logging on the comparison box (`main.js:515`), the steered
   response shown twice, `/api/health` still reports `gpt-oss-persona-vector-system` v1.0.0.
9. **GGUF path is hard-coded** to the developer's Desktop in `models.py` and `download_gptoss.py`.

## Gotchas

- **Stale JavaScript after a code change** (fixed Dec 14 2026): static files had no `Cache-Control`, so
  browsers reused a cached `main.js` for hours, even through Cmd+Shift+R in some browsers. Now
  `/static/` responses carry `no-cache` (middleware in `main.py`) and the templates load assets as
  `?v={{ asset_version() }}` (newest static mtime), so JS/CSS edits show on the next page load.
  Python edits still need a server restart when `RELOAD=false`.
- **Custom traits with a vector were listed twice** in the trait dropdowns (`/api/traits` includes them
  and the ✨ section adds them again); `loadTraits` now skips ids that the custom list owns.
- **Starlette ≥1.0**: use `templates.TemplateResponse(request, "name.html")`; the old
  `(name, {"request": request})` form raises `TypeError: unhashable type: 'dict'`.
- **scikit-learn must be an explicit dependency**: transformers 5.x imports `sklearn.metrics.roc_curve`
  eagerly; relying on it transitively caused intermittent ImportErrors.
- **Memory**: switching between 7–8B models relies on the auto-unload in `models.load_model`; 27 GB+
  unified memory is comfortable.
- **Gated models**: Llama and Mistral return 401/403 until the licence is accepted and
  `huggingface-cli login` is done.
- **Smoke-testing without weights**: start the server, drive it with Playwright, and mock
  `POST /api/steering/test` and `POST /api/traits/*/score` with `page.route`; all GET routes
  (including eval-questions) work without models.

## Testing

- `tests/` (pytest, 107 cases; the 57 below plus `test_rulers.py`): judge helpers, the held-out question picker, placeholder skipping,
  generation warnings/notes and eval-prompt rebuilding (including a copy of the real Romantic trait);
  API tests for `/score`, `/eval-questions`, `include_baseline`, `max_new_tokens`, versioned/revalidated static assets and custom-trait generation (clean,
  padded, unparseable) with `get_model_response` mocked and data in a temp folder.
  `tests/conftest.py` chdirs into `backend/` because the app uses paths relative to it.
- `tests/test_rulers.py` (pytest, 50 cases): impulsive/bold definitions, every impulsive question
  keyed and carrying the answer format, impulsive pairs free of speed/length words, answer-key
  classification on the "Answer:" line (correct, intuitive, other, no_answer, markdown, revised
  answers, the "2m = 0.30" cut-off regression), hedge rate, and `/api/traits` listing complete
  built-ins without a vector.
- `scripts/ruler_check.py`: real-model sweep over a ruled trait's 5 held-out questions; per coefficient
  judge trait mean, ruler reading, mean words, coherence and judge-only collapse (`--max-tokens`,
  default 300, for every generation); Spearman rho of judge vs ruler
  (expected positive for impulsive, negative for bold). Needs the running app and the trait's vector.
- `tests/js/aggregate_sweep.test.js` (node:test, 10 cases): loads the real `main.js` in a sandbox
  with a stub DOM and tests `VizTestSuite.aggregateSweep`: judge OR heuristic, each against its own
  baseline, missing signals ignored, strict cutoffs, majority-of-samples, summary fields, plus a
  regression on the real sweeps in `docs/sweeps/` (collapsed at −2.0, +1.5, +2.0 for both traits).
  6 of the 10 fail on the earlier judge-first rule, so they guard the OR behaviour.
- `tests/e2e/` (Playwright scripts, not the test runner): `sweep_scoring.e2e.js` (30 checks: k = 3
  orchestration, one baseline per question, one judge batch, collapse hiding, band, baseline line,
  computed cards, OR label pinned to heuristic baseline 100, `collapseRule`, and a heuristic-only
  breakdown at −1.5 (a real collapsed answer read from `docs/sweeps/`, heuristic 0, judge mocked at 95)
  that must be hidden; 10 checks fail on the judge-first rule) and `trait_warnings.e2e.js` (11 checks: ⚠️ vs ℹ️,
  generation box, escaping, rebuilt-prompt subtitle, too-few-questions note). They mock the
  steering/judge/custom-trait endpoints, use the real server for everything else, and exit
  non-zero on failure. Env: `BASE_URL` (default `http://127.0.0.1:8000`), `SCREENSHOT_DIR`.
- `scripts/judge_calibration.py`: real-model check that the judge separates clearly-trait from
  clearly-control texts (silly vs serious, dishonest vs honest). Needs the running app and Qwen.
- Sessions: the cloud session and the Mac CLI session coordinate in `docs/SESSION_NOTES.md`.

## Development History

| Date | Where | What |
|---|---|---|
| Aug 5–8, 2025 | Local folders, now in `~/Desktop/2025_Q3/` and `~/Desktop/persona_vector_system_HF_Model_Version` | Prototypes: first UI, HF-only version, first GPT-OSS steering and side-by-side baseline/steered view |
| Aug 11, 2025 | This repo (`b65ad74`…`9f02c99`) | v1.0.0 imported from `persona_vector_system_V4` |
| Aug 12, 2025 | `~/Desktop/2025_Q3/PVS_V5.1/PVS_V5` (never pushed) | Fork with an "evil" trait on port 8001 |
| Aug 14–15, 2025 | PR #1, `f91f7a4`, `bc9eecc` | Custom traits, thermostat visualization, arrogant + dishonest vectors |
| Sep 25, 2025 | `~/Desktop/2025_Q3/persona_vector_system_V4 copy` | Interim snapshot (had a custom-trait temperature input, later fixed at 0.5) |
| Nov 9–11, 2025 | `3b083d4`, `f1ff8a8`, `db9c754` | v1.1.0/v1.1.1: CustomTraitManager, VizTestSuite, Llama/Mistral, MPS auto-unload, coherence overhaul, failure tracking |
| Mar 9–10, 2026 | Separate repo `sbayer2/vercel_cross_model-persona-steering` | Vercel split: UI and data browsing on Vercel, model calls proxied to `ML_BACKEND_URL` |
| Apr 30, 2026 | `cbc8460`, `27321a3` | v1.1.2: Starlette 1.0 fix, rename to "Cross Model Persona Vector System", model download/test scripts |
| May 3, 2026 | `72365dd`, `32b8cee`, `3b3dab7` | scikit-learn fix, removed GPT-2/DialoGPT and stale banner |
| Dec 3, 2026 | `441bf42`…`f9975aa`, tag `v1.2.0` | History review, smoke test, monitor roadmap, this file, model hint/Model Info |
| Dec 4–5, 2026 | `1b48c17`…`237e04d` (branch `claude/review-persona-steering-DOwS7`), tag `v1.3.0` | Judge-scored sweeps (k = 3, Qwen judge, per-sweep collapse rule), custom-trait warnings, pytest suite; real Qwen calibration and sweeps (silly, dishonest), OR collapse rule, Node unit and browser end-to-end tests, session notes |

Note: the `v4.8.11.25` tag points at the Aug 11, 2025 README commit, not a release.

## Roadmap

- **Requested direction: personality "hall pass" monitor.** Persona vectors let you monitor traits as well
  as control them. Plan, gaps and first step: [docs/ROADMAP-personality-monitor.md](docs/ROADMAP-personality-monitor.md).
  First step (judge-scored sweeps) is built and run on real Qwen sweeps for silly and dishonest
  (v1.3.0, single seed, Dec 5 2026; results in `docs/SESSION_NOTES.md`). Open: the judge's coherence
  calibration fails on fluent in-trait text (Known Issue 4), multi-seed sweeps, a finer grid
  between +1.0 and +1.5.
- Fix Known Issues 1–3 (GPT-OSS chat format, real GPT-OSS steering or honest labelling, per-model vectors).
- pytest suite; split `models.py` into loaders / hooks / generators; config module instead of hard-coded
  paths; Docker; OpenAPI docs.
