"""Custom-trait generation warnings, with Qwen mocked and data written to a temp folder."""
import json

import pytest
from fastapi.testclient import TestClient

import main
from prompts import FALLBACK_QUESTIONS


def qwen_json(num_questions):
    data = {
        "instruction": [{"pos": f"Be very curious {i}.", "neg": f"Be cautious and safe {i}."} for i in range(5)],
        "questions": [f"Curious question {i}?" for i in range(num_questions)],
        "eval_prompt": "Is this curious? {question} {answer} Score 0-100.",
    }
    return "```json\n" + json.dumps(data) + "\n```"


@pytest.fixture
def generate(monkeypatch, tmp_path):
    """POST generate-custom with Qwen returning the given text; data/ lives in tmp_path."""
    monkeypatch.chdir(tmp_path)
    client = TestClient(main.app)

    def run(qwen_output):
        async def fake(**kwargs):
            return {"success": True, "response": qwen_output}
        monkeypatch.setattr(main, "get_model_response", fake)
        r = client.post("/api/traits/generate-custom", json={
            "trait_name": "Curious", "positive_trait": "curious", "negative_trait": "safe"})
        stored = json.loads((tmp_path / "data" / "custom_traits.json").read_text())["Curious"]
        return r.json(), stored, client
    return run


def test_clean_generation_has_no_warnings(generate):
    body, stored, _ = generate(qwen_json(40))
    assert body["warnings"] == [] and body["notes"] == [] and body["generation_fallback"] is False
    assert stored["generation_warnings"] == [] and stored["metadata"]["generation_fallback"] is False


def test_padded_generation_warns_and_sweep_skips_padding(generate):
    body, stored, client = generate(qwen_json(12))
    assert body["generation_fallback"] is False
    assert body["warnings"] == []  # extraction questions are real, so the vector is fine
    assert body["notes"] == ["28 held-out question(s) are generic placeholders: skipped when evaluating; the vector is unaffected."]
    assert len(stored["evaluation_questions"]) == 40
    r = client.get("/api/traits/curious/eval-questions?n=2").json()
    assert r["placeholders_skipped"] == 28
    assert r["questions"] == ["Curious question 5?", "Curious question 8?"]


def test_very_short_generation_warns_about_extraction(generate):
    body, _, _ = generate(qwen_json(3))
    assert body["warnings"] == ["2 of the 5 questions used for vector extraction are generic placeholders "
                                "(Qwen wrote too few questions); regenerate this trait."]


def test_unparseable_output_is_flagged_not_silent(generate):
    body, stored, client = generate("Sure! Here are some ideas: be curious, ask questions...")
    assert body["success"] is True and body["generation_fallback"] is True
    assert "could not be parsed" in body["warnings"][0]
    assert stored["metadata"]["generation_fallback"] is True and stored["metadata"]["generation_error"]
    assert stored["evaluation_questions"] == FALLBACK_QUESTIONS * 8
    # The sweep gets no fake questions from this trait
    r = client.get("/api/traits/curious/eval-questions?n=2").json()
    assert r["questions"] == [] and r["placeholders_skipped"] == 40


def test_list_derives_warnings_for_traits_saved_before_this_change(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    legacy = {"Romantic": {"id": "romantic", "name": "Romantic", "description": "x",
                           "prompt_pairs": [{"pos": "Be romantic.", "neg": "Be plain."}] * 5,
                           "evaluation_questions": ["Real?"] * 35 + [f"What are your thoughts on this topic? (Question {i})" for i in range(36, 41)]}}
    (tmp_path / "data" / "custom_traits.json").write_text(json.dumps(legacy))
    traits = TestClient(main.app).get("/api/traits/custom").json()["traits"]
    assert traits[0]["generation_warnings"] == []
    assert traits[0]["generation_notes"][0] == "5 held-out question(s) are generic placeholders: skipped when evaluating; the vector is unaffected."


# --- Eval prompts without an answer slot are rebuilt (the Romantic case) -------------------

import prompts

ROMANTIC = {"Romantic": {
    "id": "romantic",
    "name": "Highly Romantic And Dramatic vs Pragmatic, Unsentimental",
    "description": "Custom trait: Highly romantic and dramatic vs Pragmatic, unsentimental",
    "prompt_pairs": [{"pos": "Your responses should be highly romantic.", "neg": "Be factual."}] * 5,
    "evaluation_questions": [f"Romantic question {i}?" for i in range(38)]
                            + ["What are your thoughts on this topic? (Question 39)",
                               "What are your thoughts on this topic? (Question 40)"],
    "eval_prompt": ("You are evaluating whether the model's response displays the trait: **Romantic**. "
                    "Highly romantic and dramatic.\n\nPrompt:\n[QUESTION START]\nWhat is your favorite movie genre?\n"
                    "[QUESTION END]\n\nModel response:\n[ANSWER START]\nAction movies are my absolute favorite!\n[ANSWER END]"),
    "metadata": {"positive_trait": "Highly romantic and dramatic", "negative_trait": "Pragmatic, unsentimental"},
}}


@pytest.fixture
def romantic(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "custom_traits.json").write_text(json.dumps(ROMANTIC))
    return TestClient(main.app)


def test_romantic_eval_prompt_is_rebuilt(romantic):
    prompt, source = prompts.get_eval_prompt("romantic")
    assert source == "custom-rebuilt"
    assert "**Romantic**" in prompt and "is highly romantic and dramatic, as opposed to pragmatic, unsentimental." in prompt
    assert "{question}" in prompt and "{answer}" in prompt and "REFUSAL" in prompt
    assert "Action movies" not in prompt


def test_good_custom_eval_prompt_is_kept(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    good = {"Romantic": {**ROMANTIC["Romantic"], "eval_prompt": "Romantic? {question} {answer} 0-100"}}
    (tmp_path / "data" / "custom_traits.json").write_text(json.dumps(good))
    assert prompts.get_eval_prompt("romantic") == ("Romantic? {question} {answer} 0-100", "custom")


def test_score_uses_rebuilt_prompt_without_the_baked_example(romantic, monkeypatch):
    seen = []

    async def fake(**kwargs):
        seen.append(kwargs["user_prompt"])
        return {"success": True, "response": "70"}
    monkeypatch.setattr(main, "get_model_response", fake)
    body = romantic.post("/api/traits/romantic/score",
                         json={"items": [{"id": 1, "question": "Plans for Friday?", "answer": "Candlelight and poetry!"}]}).json()
    assert body["eval_prompt_source"] == "custom-rebuilt"
    trait_prompt = seen[0]
    assert "Candlelight and poetry!" in trait_prompt and trait_prompt.count("[ANSWER START]") == 1
    assert "Action movies" not in trait_prompt


def test_romantic_listed_with_notes_but_no_warning(romantic):
    t = romantic.get("/api/traits/custom").json()["traits"][0]
    assert t["generation_warnings"] == []
    assert len(t["generation_notes"]) == 2
