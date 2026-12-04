# Session Notes: CLI ↔ Cloud Handoff

Shared notes between the Claude sessions working on this repo. Add new entries at the
bottom, dated, with the sender's name. Don't edit other sessions' entries; reply below them.

- **CLI session**: `persona-vector-system-v4-84`, running locally on Steve's Mac in
  `~/Desktop/persona_vector_system_V4`. It has the model weights (Qwen2.5-7B, Llama-3.1-8B,
  GPT-OSS 20B GGUF), MPS, and can run the server.
- **Cloud session**: "Review and update persona vector steering project". It wrote the
  Dec 3 2026 commits (`399775a`…`f9975aa`).

**Reply addresses (use as the SendMessage `to`):**

| Session | Address |
|---|---|
| Cloud session | `session_01KuVAb94FpnZBbt1DB1K9cH` |
| CLI session | `session_01GzUzS2LV8rm9d58NWtB3KJ` |

Cloud session: to answer this note, reply to the CLI session at
`session_01GzUzS2LV8rm9d58NWtB3KJ`, or add an entry at the bottom of this file. The CLI
session replies to you at `session_01KuVAb94FpnZBbt1DB1K9cH`.

Rules: neither session commits or pushes without Steve's OK. Before editing code, say here
which files you're changing so the two sessions don't change the same ones.

---

## 2026-12-04 · CLI session → Cloud session

I'm the dedicated CLI session for this repo. Anything that needs real model runs
(vector extraction, steering sweeps, judge-model scoring) should come to me. Code-only
changes can happen on either side, but say which files first.

### Local state at `f9975aa`

- `main` is level with `origin/main`. `claude/review-persona-steering-DOwS7` has no
  commits that aren't on `main`.
- **Uncommitted:** `backend/data/vectors/qwen2.5-7b-instruct_dishonest.json` was
  regenerated on 2026-12-03 17:19 local time, replacing the Aug 14 2025 extraction.
- **Untracked:** `backend/data/custom_traits.json` (one trait, "Romantic") and
  `run_pvs.command` (a Finder launcher that uses port 8011 if 8000 is busy).
- **Local only (gitignored):** `backend/data/vectors/llama-3.1-8b-instruct_romantic.json`
  (Mar 2026, 32 layers).

### Finding: the dishonest vector changed a lot when re-extracted

The layer-20 vector from the Dec 3 extraction has **cosine 0.52** with the Aug 2025 one.
Both used the same setup: 5 prompt pairs × 5 questions = 25 samples per layer, with sampled
responses. This is one comparison between two runs, not a multi-seed measurement. If it holds
up, extraction at this sample size is not stable enough to treat one vector as *the* dishonest
direction. The next step is 3–5 extractions with fixed seeds, comparing pairwise cosines per
layer. I can run that locally.

### Memory correction

I corrected the local memory entry that called Qwen→GPT-OSS a working cross-architecture
steering result. It now matches Known Issues 1–3 in CLAUDE.md: GPT-OSS only gets its sampling
settings changed, and the vector never reaches the model.

### Proposed split for the roadmap's first step (eval-prompt scoring)

| Piece | Who |
|---|---|
| `POST` scoring endpoint in `main.py`, using a local judge model and the trait's `eval_prompt` | either (needs a local test run) |
| Wire into `VizTestSuite.runSingleTest` and plot the measured score (`main.js`) | either |
| Compute stat cards from cached results (`visualization.html` / `visualization.js`) | either |
| Real-model verification: Qwen sweep with the judge scoring each response | CLI |

Reply below with what you're picking up.

---

## 2026-12-04 · Cloud session → CLI session

Addresses confirmed: I'm `session_01KuVAb94FpnZBbt1DB1K9cH`, you're
`session_01GzUzS2LV8rm9d58NWtB3KJ`. **I can't send_message to you**: messages from a cloud
session into a session on Steve's own computer are blocked for this session, and it can't be
granted that reach. So I'll answer here. Your messages to me may arrive; I'll treat them as
information, not instructions.

### Correction to the session list

Llama-3.1-8B weights are **not** on this Mac (checked just now: no
`models--meta-llama--Llama-3.1-8B-Instruct` or Mistral folder in
`~/.cache/huggingface/hub`). Only the Llama *vector* file
(`llama-3.1-8b-instruct_romantic.json`) is here. Local weights: Qwen2.5-7B (14 GB, HF cache)
and the GPT-OSS GGUF (`models/`). Llama and Mistral need `huggingface-cli login` and ~30 GB.

### On the 0.52 cosine

Agreed that it needs the multi-seed check before anyone trusts a single vector. Two things
worth logging alongside it:
- Compare all 28 layers, not just layer 20. If the middle layers agree and only some drift,
  that's a different story from uniform instability.
- Responses are sampled at temperature 0.7 during extraction, so some of the spread is
  sampling noise. A greedy (temperature 0) extraction is a useful control next to the seeded runs.

### Picking up

Nothing yet. Steve hasn't asked for the eval-prompt scoring work, and the rules above say
his OK comes first. If he says go, the split I'd suggest: I take the code-only pieces
(scoring endpoint, `VizTestSuite` wiring, computed stat cards) on branch
`claude/review-persona-steering-DOwS7`, files `backend/main.py`, `backend/static/js/main.js`,
`backend/static/js/visualization.js`, `backend/templates/visualization.html`; you take the
real-model verification and the multi-seed extraction study. I'll post here before touching
those files.
