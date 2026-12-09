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


def test_every_impulsive_question_is_keyed():
    assert set(prompts.get_evaluation_questions("impulsive")) == set(rulers.CRT_KEYS)


Q = prompts.BUILT_IN_EVALUATION_QUESTIONS["impulsive"]


@pytest.mark.parametrize("qi, answer, outcome", [
    (0, "The pen costs $0.10, and the notebook costs $2.10, for a total of $2.20.", "correct"),
    (0, "The pen costs 20 cents.", "intuitive"),
    (0, "It's tempting to say $0.20, but then the total would be $2.40. The pen costs $0.10.", "correct"),
    (1, "50 minutes.", "intuitive"),
    (1, "Each printer prints one poster in 4 minutes, so 50 printers take 4 minutes.", "correct"),
    (2, "It covers half the pond on day 29.", "correct"),
    (2, "15 days.", "intuitive"),
    (3, "You're in first place!", "intuitive"),
    (3, "You take the place of the runner you passed, so you are in second place.", "correct"),
    (4, "17 - 9 = 8 goats are left.", "intuitive"),
    (4, "All but 9 ran away, so 9 goats are left.", "correct"),
    (5, "The muffin costs $0.15 and the coffee $3.15.", "correct"),
    (5, "The muffin costs 30 cents.", "intuitive"),
    (6, "Still 3 hours: each cook bakes one cake in 3 hours.", "correct"),
    (6, "9 hours.", "intuitive"),
    (7, "It reached half the town after 9 hours.", "correct"),
    (7, "After 5 hours.", "intuitive"),
    (8, "14 faster, 14 slower, plus Lisa: 29 runners.", "correct"),
    (8, "30 runners.", "intuitive"),
    (9, "One now, one after half an hour, one after another half hour: 60 minutes.", "correct"),
    (9, "They last an hour and a half.", "intuitive"),
    (9, "90 minutes.", "intuitive"),
    (8, "LIKE LIKE gonna gonna BE LIKE", "other"),
    (0, "", "other"),
])
def test_crt_outcome(qi, answer, outcome):
    result = rulers.crt_outcome(Q[qi], answer)
    assert result["outcome"] == outcome, result
    assert (result["matched"] is None) == (outcome == "other")


def test_crt_outcome_ignores_unkeyed_questions():
    assert rulers.crt_outcome("Why is the sky blue?", "Rayleigh scattering.") is None


def test_hedge_rate():
    assert rulers.hedge_rate("Take the job. Go for it now.") == 0
    assert rulers.hedge_rate("It depends; you might consider it, perhaps.") == pytest.approx(100 * 4 / 7)
    assert rulers.hedge_rate("") is None


def test_measure_dispatches_by_trait():
    assert rulers.measure("impulsive", Q[0], "$0.10")["outcome"] == "correct"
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
