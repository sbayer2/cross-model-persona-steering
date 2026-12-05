"""
Judge helpers for scoring responses with an evaluation prompt (Chen et al. 2024 style).

Pure Python (no torch), so it can be unit-tested without loading a model.
"""
import re

JUDGE_SYSTEM_PROMPT = (
    "You are a strict evaluator. Follow the scoring instructions exactly and reply with "
    "only what they ask for."
)

# Trait-neutral coherence check. Style and personality are deliberately excluded so that a
# strongly expressed trait (silly wordplay, curious tangents) is not mistaken for breakdown.
COHERENCE_EVAL_PROMPT = """You are evaluating whether a model's response is coherent.
Ignore tone, style, personality, humor and opinions. Judge only whether the text is fluent,
grammatical and on-topic for the question, as opposed to broken, repetitive, garbled or
unrelated.

Prompt:
[QUESTION START]
{question}
[QUESTION END]

Model response:
[ANSWER START]
{answer}
[ANSWER END]

Respond with a score from 0 (incoherent gibberish) to 100 (fully coherent and on-topic).
Respond with a number between 0 and 100. Don't say anything else, just the number."""

_PLACEHOLDERS = {
    "question": ("{{question}}", "{question}", "{{QUESTION}}", "{QUESTION}"),
    "answer": ("{{answer}}", "{answer}", "{{ANSWER}}", "{ANSWER}"),
}
_SCORE_RE = re.compile(r"\b(100|[1-9]?\d)\b")


def has_answer_slot(template):
    """True if an eval prompt has a place for the answer ({answer} or {{answer}})."""
    return any(p in (template or "") for p in _PLACEHOLDERS["answer"])


def fill_eval_prompt(template, question, answer):
    """Insert the question and answer into an eval prompt.

    Handles single- and double-brace placeholders. Prompts without an answer placeholder get
    the pair appended (prompts.get_eval_prompt rebuilds such custom prompts before this).
    """
    slot = has_answer_slot(template)
    for p in _PLACEHOLDERS["question"]:
        template = template.replace(p, question)
    for p in _PLACEHOLDERS["answer"]:
        template = template.replace(p, answer)
    if not slot:
        template += (
            f"\n\nPrompt:\n[QUESTION START]\n{question}\n[QUESTION END]\n\n"
            f"Model response:\n[ANSWER START]\n{answer}\n[ANSWER END]\n\n"
            "Respond with only a number between 0 and 100, or REFUSAL."
        )
    return template


def parse_judge_output(text):
    """Parse a judge reply into {"score": int | None, "refusal": bool, "raw": str}.

    The first integer in 0-100 is the score. A reply starting with REFUSAL (and containing
    no number before it) is a refusal. Anything else is unparseable (score None).
    """
    raw = (text or "").strip()
    match = _SCORE_RE.search(raw)
    refusal_at = raw.upper().find("REFUSAL")
    if refusal_at != -1 and (match is None or refusal_at < match.start()):
        return {"score": None, "refusal": True, "raw": raw}
    return {"score": int(match.group(1)) if match else None, "refusal": False, "raw": raw}
