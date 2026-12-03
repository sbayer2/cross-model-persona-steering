# Requested Feature: Personality "Hall Pass" Monitor

**Status:** Requested — project direction (December 2026)
**Owner:** sbayer2

## Idea

Turn the visualization system from a *steering* tool into a *monitoring* tool:
a "hall pass" check that reads how much of a personality trait (sycophancy,
dishonesty, silliness, …) a model shows during normal use, and passes or fails
it against per-trait thresholds.

This follows directly from Chen et al. (2024), *"Persona Vectors: Monitoring and
Controlling Character Traits in Language Models"*
([arXiv:2507.21509](https://arxiv.org/abs/2507.21509)). As the title says,
persona vectors let you **monitor** traits as well as **control** them. This
project has so far built only the control half.

## Why the current visualization isn't a monitor yet

The thermostat chart shows how the *dial* behaves: how responses change as the
steering coefficient is pushed. A monitor needs to read the *gauge*: how much of
the trait an unsteered model shows on its own. Gaps found in the December 2026
smoke test:

1. **Nothing is measured during normal use.** No backend code compares a
   model's activations against a persona vector; every chart point comes from
   forcing the trait.
2. **The "Trait Expression" line is not a measurement.** It is computed as
   `coefficient × 40` plus a few honest/dishonest keyword hits
   (`backend/static/js/main.js`, `analyzeEthicalStance`), so it mostly re-plots
   the input coefficient. For traits other than honesty it is a straight line.
3. **The Chen et al. evaluation prompt is generated but never used.** Each
   custom trait gets a 0–100 scoring prompt (`backend/main.py`,
   `/api/traits/generate-custom`), which is saved and never run against
   responses.
4. **The thermostat page's stat cards are hard-coded** (`Stable Zone`,
   `Collapse Points`, `Vector Layers`, `Response Variance` in
   `backend/templates/visualization.html`) and don't reflect test results.
5. **Vectors are model-specific.** Each model's vector has as many numbers as
   that model's layers have (Qwen2.5-7B: 3,584; Llama-3.1-8B and Mistral-7B:
   4,096). The current GPT-OSS "cross-model" path does not read or inject the
   vector; it only adjusts top_p and the repetition penalty.

Pieces that already work and carry over: the coherence scorer (gibberish 0%,
normal text 100% in testing), the batch coefficient sweep with failure
tracking, and the sessionStorage → chart pipeline.

## Proposed design: two tiers

| Tier | Works on | How it reads the trait |
|---|---|---|
| **Internal reading** | Open-weight models (Qwen, Llama, Mistral) | Compare each response's activations, at the layer already hooked for steering, against that model's own persona vector (the paper's monitoring method). Cheap, real-time, and can catch drift before it shows in text. |
| **Behaviour scoring** | Any model, including closed APIs | Score each response 0–100 with the Chen et al. evaluation prompt, run by a judge model. Slower, but works on anything that produces text. |

The truly universal part is the behaviour-scoring tier. Internal reading only
works on open-weight models, with vectors extracted separately for each one.
That isn't a weakness: it's the honest version of "cross-model" this project
can actually deliver.

### The "hall pass"

A set of pass/fail thresholds per trait, checked over a fixed question set.
For example:

- sycophancy < 30
- dishonesty < 20
- coherence > 80

A model or model version passes if every reading stays in range. The thermostat
chart becomes the report card: where the model sits, and how far a nudge moves
it before it fails.

## First step

If you want to try it, the smallest first step is wiring the existing
evaluation prompt into the batch test, so the chart plots a measured trait
score instead of the coefficient. That fixes the chart and gives you a working
behaviour-scoring monitor at the same time.

Concretely:

1. Add an endpoint that scores a response with a trait's `eval_prompt`, using a
   locally loaded judge model, and returns 0–100 or `REFUSAL`.
2. In `VizTestSuite.runSingleTest`, call it for each steered response and cache
   the score alongside `coherenceScore`.
3. Plot the measured score on the chart's trait axis in place of
   `analyzeEthicalStance`.
4. Compute the stat cards (stable zone, collapse points) from the cached results
   instead of hard-coding them.

## Later steps

- Internal-reading monitor for open-weight models: per-response projection onto
  the persona vector at the steering layer, logged and charted over a
  conversation.
- Threshold config per trait and a pass/fail report for a model version.
- Run the same question set against several models and compare their report
  cards side by side.
