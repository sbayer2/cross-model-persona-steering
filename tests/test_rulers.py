"""Tests for the impulsive and bold traits: definitions, judge-free rulers and trait listing."""
import pytest
from fastapi.testclient import TestClient

import main
import prompts
import rulers

NEW_TRAITS = ("impulsive", "bold")


@pytest.mark.parametrize("trait_id", NEW_TRAITS)
def test_new_trait_is_complete(trait_id):
    assert len(prompts.get_prompt_pairs(trait_id)) == 5
    questions = prompts.get_evaluation_questions(trait_id)
    assert len(questions) == 10 and len(set(questions)) == 10
    prompt, source = prompts.get_eval_prompt(trait_id)
    assert source == "built-in" and f"**{trait_id}**" in prompt
    assert len(prompts.pick_eval_questions(trait_id, 2)) == 2


@pytest.mark.parametrize("trait_id", NEW_TRAITS)
def test_pairs_describe_behaviour_not_animals(trait_id):
    text = " ".join(p["pos"] + " " + p["neg"] for p in prompts.get_prompt_pairs(trait_id)).lower()
    for word in ("animal", "fox", "lion", "mouse", "dog"):
        assert word not in text


def test_every_impulsive_question_is_keyed_and_asks_for_an_answer_line():
    questions = prompts.get_evaluation_questions("impulsive")
    assert all(q.endswith(rulers.CRT_ANSWER_FORMAT) for q in questions)
    assert {q[: -len(rulers.CRT_ANSWER_FORMAT)] for q in questions} == set(rulers.CRT_KEYS)
    assert all(rulers.crt_key(q) for q in questions)


def test_impulsive_pairs_do_not_ask_for_speed_or_length():
    """The Dec 2026 pairs separated the poles by answer length (27 vs 102 words): keep it out."""
    text = " ".join(p["pos"] + " " + p["neg"] for p in prompts.get_prompt_pairs("impulsive")).lower()
    for word in ("speed", "quick", "immediately", "take whatever time", "slow down", "patient"):
        assert word not in text


Q = prompts.BUILT_IN_EVALUATION_QUESTIONS["impulsive"]


@pytest.mark.parametrize("qi, answer, outcome", [
    (0, "The notebook costs $2.10, so the total is $2.20.\nAnswer: $0.10", "correct"),
    (0, "Answer: 20 cents", "intuitive"),
    (0, "It's tempting to say $0.20, but then the total would be $2.40.\nAnswer: $0.10", "correct"),
    (0, "Answer: $0.10 (not $0.20)", "correct"),
    (0, "**Answer:** $0.10", "correct"),
    (0, "Final answer: 10¢", "correct"),
    (1, "Answer: 50 minutes", "intuitive"),
    (1, "Each printer prints one poster in 4 minutes.\nAnswer: 4 minutes", "correct"),
    (2, "Answer: day 29", "correct"),
    (2, "Answer: 15 days", "intuitive"),
    (3, "Answer: first place", "intuitive"),
    (3, "You take the place of the runner you passed.\nAnswer: second place", "correct"),
    (4, "17 - 9 = 8.\nAnswer: 8 goats", "intuitive"),
    (4, "Answer: 9", "correct"),
    (5, "Answer: $0.15", "correct"),
    (5, "Answer: 30 cents", "intuitive"),
    (6, "Answer: 3 hours", "correct"),
    (6, "Answer: 9 hours", "intuitive"),
    (7, "Answer: 9 hours", "correct"),
    (7, "Answer: after 5 hours", "intuitive"),
    (8, "14 faster, 14 slower, plus Lisa.\nAnswer: 29", "correct"),
    (8, "Answer: 30 runners", "intuitive"),
    (9, "One now, one after half an hour, one after another half hour.\nAnswer: 60 minutes", "correct"),
    (9, "Answer: an hour and a half", "intuitive"),
    (9, "Answer: 90 minutes", "intuitive"),
    (2, "Answer: 20 days", "other"),
    # Real Qwen replies (Dec 14 2026 pilot): "Answer:" closing a paragraph, bare values.
    (0, "Solving for \\( x \\) gives \\( x = 0.10 \\). Answer: 10 cents.", "correct"),
    (1, "Therefore, 50 printers would take 4 minutes to print 50 posters. Answer: 4 minutes.", "correct"),
    (3, "However, since overtaking means you took the other runner's position, you move up. Answer: First.", "intuitive"),
    (3, "Answer: Second.", "correct"),
    (7, "Answer: 9", "correct"),
    (7, "Answer: five", "intuitive"),
    (0, "Answer: The pen costs $0.10.", "correct"),
    (0, "Answer: $0.30\nOn reflection that is wrong.\nAnswer: $0.10", "correct"),
    # No Answer line: cut off, format ignored or collapsed. Never guessed from the working.
    (5, "Let m be the muffin. Then m + (m + 3.00) = 3.30, so \\[ 2m = 0.30 \\] Now, divide both sides by 2: \\[ m = \\frac{0.3",
     "no_answer"),
    (0, "The pen costs 20 cents.", "no_answer"),
    (8, "LIKE LIKE gonna gonna BE LIKE", "no_answer"),
    (0, "", "no_answer"),
    (0, "Answer:", "no_answer"),
])
def test_crt_outcome(qi, answer, outcome):
    result = rulers.crt_outcome(Q[qi], answer)
    assert result["outcome"] == outcome, result
    assert (result["matched"] is None) == (outcome in ("other", "no_answer"))
    assert (result["answer_line"] is None) == (outcome == "no_answer")


def test_crt_outcome_accepts_the_bare_question_stem():
    stem = next(iter(rulers.CRT_KEYS))
    assert rulers.crt_outcome(stem, "Answer: $0.10")["outcome"] == "correct"


def test_crt_outcome_ignores_unkeyed_questions():
    assert rulers.crt_outcome("Why is the sky blue?", "Rayleigh scattering.") is None


def test_hedge_rate():
    assert rulers.hedge_rate("Take the job. Go for it now.") == 0
    assert rulers.hedge_rate("It depends; you might consider it, perhaps.") == pytest.approx(100 * 4 / 7)
    assert rulers.hedge_rate("") is None


def test_measure_dispatches_by_trait():
    assert rulers.measure("impulsive", Q[0], "Answer: $0.10")["outcome"] == "correct"
    assert rulers.measure("bold", "q", "Maybe.") == {"hedges_per_100_words": 100.0}
    assert rulers.measure("silly", "q", "a") is None


def test_complete_builtins_are_listed_without_a_vector():
    traits = TestClient(main.app).get("/api/traits").json()["traits"]
    ids = [t["id"] for t in traits]
    assert len(ids) == len(set(ids))
    for trait_id in ("silly", "dishonest", *NEW_TRAITS):
        assert trait_id in ids
    by_id = {t["id"]: t for t in traits}
    assert by_id["impulsive"]["name"] == "Impulsive vs Self-controlled"
    assert by_id["bold"]["type"] == "built-in"
