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
    assert body["warnings"] == [] and body["generation_fallback"] is False
    assert stored["generation_warnings"] == [] and stored["metadata"]["generation_fallback"] is False


def test_padded_generation_warns_and_sweep_skips_padding(generate):
    body, stored, client = generate(qwen_json(12))
    assert body["generation_fallback"] is False
    assert body["warnings"] == ["Qwen produced only 12 of 40 questions; 28 generic placeholder questions were added (skipped when evaluating)."]
    assert len(stored["evaluation_questions"]) == 40
    r = client.get("/api/traits/curious/eval-questions?n=2").json()
    assert r["placeholders_skipped"] == 28
    assert r["questions"] == ["Curious question 5?", "Curious question 8?"]


def test_very_short_generation_warns_about_extraction(generate):
    body, _, _ = generate(qwen_json(3))
    assert any("Vector extraction uses the first 5 questions" in w for w in body["warnings"])


def test_unparseable_output_is_flagged_not_silent(generate):
    body, stored, client = generate("Sure! Here are some ideas: be curious, ask questions...")
    assert body["success"] is True and body["generation_fallback"] is True
    assert "could not be parsed" in body["warnings"][0]
    assert stored["metadata"]["generation_fallback"] is True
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
    assert traits[0]["generation_warnings"] == ["5 of 40 questions are generic placeholders (skipped when evaluating)."]
