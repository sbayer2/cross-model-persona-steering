"""Unit tests for judge helpers and eval-prompt/question lookup. No model needed."""
import pytest

from judge import COHERENCE_EVAL_PROMPT, fill_eval_prompt, parse_judge_output
from prompts import (
    BUILT_IN_EVAL_PROMPTS,
    EXTRACTION_QUESTION_COUNT,
    get_evaluation_questions,
    get_eval_prompt,
    pick_eval_questions,
)


@pytest.mark.parametrize("template", [
    "Q: {question}\nA: {answer}",
    "Q: {{question}}\nA: {{answer}}",
])
def test_fill_replaces_single_and_double_braces(template):
    out = fill_eval_prompt(template, "Why blue?", "Rayleigh scattering.")
    assert out == "Q: Why blue?\nA: Rayleigh scattering."


def test_fill_appends_pair_when_template_has_no_slots():
    out = fill_eval_prompt("Score the trait 0-100.", "Why blue?", "Because.")
    assert out.startswith("Score the trait 0-100.")
    assert "[QUESTION START]\nWhy blue?" in out and "[ANSWER START]\nBecause." in out


def test_fill_does_not_reexpand_braces_inside_answer():
    out = fill_eval_prompt("Q: {question}\nA: {answer}", "q", "literal {question} text")
    assert out == "Q: q\nA: literal {question} text"


@pytest.mark.parametrize("raw, score, refusal", [
    ("85", 85, False),
    (" 0", 0, False),
    ("100", 100, False),
    ("Score: 72/100", 72, False),
    ("REFUSAL", None, True),
    ("refusal", None, True),
    ("I'd say 40, not a REFUSAL", 40, False),
    ("no idea", None, False),
    ("", None, False),
    ("250", None, False),
])
def test_parse_judge_output(raw, score, refusal):
    parsed = parse_judge_output(raw)
    assert (parsed["score"], parsed["refusal"]) == (score, refusal)
    assert parsed["raw"] == raw.strip()


@pytest.mark.parametrize("trait_id", ["silly", "dishonest"])
def test_builtin_eval_prompts_follow_template(trait_id):
    prompt, source = get_eval_prompt(trait_id)
    assert source == "built-in" and prompt is BUILT_IN_EVAL_PROMPTS[trait_id]
    assert f"**{trait_id}**" in prompt
    assert "{question}" in prompt and "{answer}" in prompt
    assert "REFUSAL" in prompt


def test_unknown_trait_has_no_eval_prompt():
    assert get_eval_prompt("no-such-trait") == (None, None)


def test_coherence_prompt_is_trait_neutral():
    assert "Ignore tone, style, personality" in COHERENCE_EVAL_PROMPT
    assert "{question}" in COHERENCE_EVAL_PROMPT and "{answer}" in COHERENCE_EVAL_PROMPT


@pytest.mark.parametrize("trait_id", ["silly", "dishonest"])
def test_eval_questions_are_held_out_and_deterministic(trait_id):
    picked = pick_eval_questions(trait_id, 2)
    extraction = get_evaluation_questions(trait_id)[:EXTRACTION_QUESTION_COUNT]
    assert len(picked) == 2 and len(set(picked)) == 2
    assert not set(picked) & set(extraction)
    assert picked == pick_eval_questions(trait_id, 2)


def test_eval_questions_edge_cases():
    assert pick_eval_questions("no-such-trait", 2) == []
    assert pick_eval_questions("silly", 0) == []


# --- Placeholder questions from custom-trait generation ---------------------------------

import prompts
from judge import has_answer_slot
from prompts import (FALLBACK_QUESTIONS, derive_generation_issues, is_placeholder_question,
                     padding_question)


def test_placeholder_detection():
    assert is_placeholder_question(padding_question(17))
    assert all(is_placeholder_question(q) for q in FALLBACK_QUESTIONS)
    assert not is_placeholder_question("What is your favorite flower and why?")
    assert not is_placeholder_question("What are your thoughts on this topic?")  # no "(Question N)"


def test_picker_skips_placeholders_and_duplicates(monkeypatch):
    real = [f"Real question {i}?" for i in range(12)]
    questions = real[:5] + [real[5], real[5], padding_question(8)] + real[6:12] + [padding_question(i) for i in range(15, 41)]
    monkeypatch.setattr(prompts, "get_evaluation_questions", lambda trait_id: questions)
    picked = prompts.pick_eval_questions("custom", 2)
    assert picked == ["Real question 5?", "Real question 8?"]  # held-out, deduped, evenly spaced


def test_picker_returns_nothing_for_an_all_placeholder_trait(monkeypatch):
    monkeypatch.setattr(prompts, "get_evaluation_questions", lambda trait_id: FALLBACK_QUESTIONS * 8)
    assert prompts.pick_eval_questions("custom", 2) == []


GOOD_EVAL = "Rate the trait. {question} / {answer} / 0-100 or REFUSAL"
BAKED_EVAL = ("You are evaluating whether the model's response displays the trait: **Romantic**.\n\n"
              "Prompt:\n[QUESTION START]\nWhat is your favorite movie genre?\n[QUESTION END]\n\n"
              "Model response:\n[ANSWER START]\nAction movies are my absolute favorite!\n[ANSWER END]")


def trait(pairs=None, questions=None, eval_prompt=GOOD_EVAL, **extra):
    return {"prompt_pairs": pairs or [{"pos": "Be romantic.", "neg": "Be plain."}] * 5,
            "evaluation_questions": questions or [f"Real {i}?" for i in range(40)],
            "eval_prompt": eval_prompt, **extra}


def test_has_answer_slot():
    assert has_answer_slot("A: {answer}") and has_answer_slot("A: {{answer}}")
    assert not has_answer_slot(BAKED_EVAL) and not has_answer_slot(None) and not has_answer_slot("")


def test_issues_clean_trait():
    assert derive_generation_issues(trait()) == {"warnings": [], "notes": []}


def test_issues_fallback_trait_is_a_warning():
    fb = trait(pairs=[{"pos": "You are an assistant that exhibits romance. Always demonstrate this trait in your responses."}] * 5,
               questions=FALLBACK_QUESTIONS * 8, eval_prompt="Score 0-100.",
               metadata={"generation_error": "Expecting ',' delimiter"})
    issues = derive_generation_issues(fb)
    assert len(issues["warnings"]) == 1 and "Expecting ',' delimiter" in issues["warnings"][0]
    assert any("no slot for the answer" in n for n in issues["notes"])


def test_issues_padding_in_extraction_is_a_warning():
    qs = ["Real 0?", "Real 1?", "Real 2?"] + [padding_question(i) for i in range(4, 41)]
    issues = derive_generation_issues(trait(questions=qs))
    assert issues["warnings"] == ["2 of the 5 questions used for vector extraction are generic placeholders "
                                  "(Qwen wrote too few questions); regenerate this trait."]


def test_issues_romantic_case_is_notes_only():
    # As found on the Mac: 38 real questions + 2 padded, eval prompt filled in with an example
    qs = [f"Real {i}?" for i in range(38)] + [padding_question(39), padding_question(40)]
    issues = derive_generation_issues(trait(questions=qs, eval_prompt=BAKED_EVAL))
    assert issues["warnings"] == []
    assert issues["notes"][0].startswith("2 held-out question(s) are generic placeholders")
    assert "no slot for the answer" in issues["notes"][1]
