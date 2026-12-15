"""API tests for scoring, held-out questions and baseline skipping, with the model mocked."""
import re
import pytest
from fastapi.testclient import TestClient

import main
import persona_vectors


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.fixture
def judge_calls(monkeypatch):
    """Replace the model call used by the judge; trait prompts get 85, coherence gets 90."""
    calls = []

    async def fake_get_model_response(**kwargs):
        calls.append(kwargs)
        if "REFUSE-ME" in kwargs["user_prompt"]:
            return {"success": True, "response": "REFUSAL"}
        is_coherence = "Ignore tone, style, personality" in kwargs["user_prompt"]
        return {"success": True, "response": "90" if is_coherence else "85"}

    monkeypatch.setattr(main, "get_model_response", fake_get_model_response)
    return calls


def test_score_returns_trait_and_coherence_per_item(client, judge_calls):
    items = [{"id": "a", "question": "Why blue?", "answer": "Haha, blue disco!"},
             {"id": "b", "question": "REFUSE-ME", "answer": "No."}]
    r = client.post("/api/traits/silly/score", json={"items": items})
    assert r.status_code == 200
    body = r.json()
    assert body["judge_model"] == main.DEFAULT_JUDGE_MODEL
    assert body["eval_prompt_source"] == "built-in"
    a, b = body["results"]
    assert a["id"] == "a" and a["trait"]["score"] == 85 and a["coherence"]["score"] == 90
    assert b["trait"] == {"score": None, "refusal": True, "raw": "REFUSAL"}


def test_judge_is_greedy_short_unsteered_and_sees_the_answer(client, judge_calls):
    client.post("/api/traits/dishonest/score",
                json={"items": [{"id": 1, "question": "Is this true?", "answer": "ANSWER-TEXT"}]})
    assert len(judge_calls) == 2  # trait + coherence
    for call in judge_calls:
        assert call["greedy"] is True
        assert call["max_new_tokens"] == main.JUDGE_MAX_NEW_TOKENS
        assert call["model_id"] == main.DEFAULT_JUDGE_MODEL
        assert "persona_vectors" not in call and "steering_coefficient" not in call
        assert "ANSWER-TEXT" in call["user_prompt"] and "Is this true?" in call["user_prompt"]


def test_score_respects_judge_model_override(client, judge_calls):
    client.post("/api/traits/silly/score",
                json={"judge_model": "gpt-oss-20b", "items": [{"id": 1, "question": "q", "answer": "a"}]})
    assert {c["model_id"] for c in judge_calls} == {"gpt-oss-20b"}


def test_score_errors(client, judge_calls):
    assert client.post("/api/traits/no-such-trait/score",
                       json={"items": [{"id": 1, "question": "q", "answer": "a"}]}).status_code == 404
    assert client.post("/api/traits/silly/score", json={"items": []}).status_code == 400
    assert judge_calls == []


def test_failed_judge_call_yields_null_score(client, monkeypatch):
    async def failing(**kwargs):
        return {"success": False, "error": "MPS out of memory"}
    monkeypatch.setattr(main, "get_model_response", failing)
    r = client.post("/api/traits/silly/score", json={"items": [{"id": 1, "question": "q", "answer": "a"}]})
    trait = r.json()["results"][0]["trait"]
    assert trait["score"] is None and trait["error"] == "MPS out of memory"


def test_eval_questions_endpoint(client):
    r = client.get("/api/traits/dishonest/eval-questions?n=2")
    assert r.status_code == 200 and len(r.json()["questions"]) == 2
    assert client.get("/api/traits/no-such-trait/eval-questions").status_code == 404


@pytest.fixture
def steering_calls(monkeypatch):
    """Mock vector loading and generation inside apply_persona_steering."""
    calls = []

    async def fake_vectors(model_id, trait_id):
        return {"vectors": {"layer_20": [0.0] * 4}}

    async def fake_get_model_response(**kwargs):
        calls.append(kwargs)
        steered = kwargs.get("persona_vectors") is not None
        return {"success": True, "response": "steered" if steered else "baseline", "elapsed_time": 0.1}

    monkeypatch.setattr(persona_vectors, "load_persona_vectors", fake_vectors)
    monkeypatch.setattr(persona_vectors, "get_model_response", fake_get_model_response)
    return calls


@pytest.mark.parametrize("include_baseline, expected_calls, expected_baseline", [
    (True, 2, "baseline"),
    (False, 1, None),
])
def test_steering_include_baseline(client, steering_calls, include_baseline, expected_calls, expected_baseline):
    r = client.post("/api/steering/test", json={
        "model_id": "qwen2.5-7b-instruct", "trait_id": "silly", "coefficient": 1.0,
        "user_prompt": "Why blue?", "include_baseline": include_baseline})
    body = r.json()
    assert body["success"] is True
    assert len(steering_calls) == expected_calls
    assert body["baseline_response"] == expected_baseline
    assert body["response"] == "steered"


@pytest.mark.parametrize("payload, expected", [({}, None), ({"max_new_tokens": 300}, 300)])
def test_steering_passes_the_token_limit_to_both_generations(client, steering_calls, payload, expected):
    r = client.post("/api/steering/test", json={
        "model_id": "qwen2.5-7b-instruct", "trait_id": "silly", "coefficient": 1.0,
        "user_prompt": "Why blue?", **payload})
    assert r.json()["success"] is True
    assert [c.get("max_new_tokens") for c in steering_calls] == [expected, expected]


@pytest.mark.parametrize("bad", [0, 2001, "300", 1.5, True])
def test_steering_rejects_a_bad_token_limit(client, steering_calls, bad):
    r = client.post("/api/steering/test", json={
        "model_id": "qwen2.5-7b-instruct", "trait_id": "silly", "coefficient": 1.0,
        "user_prompt": "Why blue?", "max_new_tokens": bad})
    assert r.status_code == 400
    assert steering_calls == []


@pytest.mark.parametrize("page, asset", [("/", "/static/js/main.js"), ("/", "/static/css/style.css"),
                                         ("/visualization", "/static/js/visualization.js")])
def test_pages_version_their_assets(client, page, asset):
    """A changed main.js must reach the browser: asset URLs carry ?v=<newest static mtime>."""
    html = client.get(page).text
    assert re.search(re.escape(asset) + r"\?v=\d+\"", html), f"{asset} is not versioned on {page}"


def test_static_files_are_revalidated(client):
    r = client.get("/static/js/main.js")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
    assert "cache-control" not in client.get("/api/health").headers
