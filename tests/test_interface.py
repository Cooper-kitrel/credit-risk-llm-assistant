"""Interface tests: extraction, unit conversion, edge cases, grounded explanations, and failure handling.

The LLM is replaced by FakeLLM (tests/conftest.py), so no API key or network is needed. The fake returns
the structured output a well-behaved model would return; these tests check what OUR code does with it.
"""

import json

import numpy as np
import pandas as pd
import pytest

from src import assistant as A
from src.assistant import ConversationState, handle_message

MODEL = "test-model"
FULL = {"intent": "assess_risk", "loan_amnt": 15000, "term_months": 36, "annual_inc": 65000,
        "fico_score": 700, "monthly_debt": 900, "purpose": "credit_card"}


def run(messages, fake, cfg, bundle, state=None):
    state = state or ConversationState()
    replies = [handle_message(m, state, fake, MODEL, cfg, bundle) for m in messages]
    return replies, state


# ----------------------------------------------------------------------------
# Input parsing
# ----------------------------------------------------------------------------
def test_extraction_parses_tool_call_into_features(cfg, bundle, fake_llm):
    fake = fake_llm([FULL])
    data = A.extract(fake, MODEL, cfg, bundle,
                     "I want $15k over 3 years for credit cards. I make $65k, score 700, $900/month in debts.", None)
    assert {k: data[k] for k in ("loan_amnt", "term_months", "annual_inc", "fico_score", "monthly_debt")} == \
           {"loan_amnt": 15000, "term_months": 36, "annual_inc": 65000, "fico_score": 700, "monthly_debt": 900}
    request = fake.requests[0]
    assert request["tool_choice"]["function"]["name"] == "record_borrower_details"
    assert request["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False  # D17
    schema = request["tools"][0]["function"]["parameters"]["properties"]
    assert set(schema["purpose"]["enum"]) - {None} == set(bundle.categories["purpose"])  # only model categories


def test_extraction_falls_back_to_json_in_text(cfg, bundle, fake_llm):
    fake = fake_llm([FULL], text_mode=True)  # no tool call; JSON wrapped in reasoning text
    assert A.extract(fake, MODEL, cfg, bundle, "...", None)["fico_score"] == 700


def test_previous_question_is_sent_for_context(cfg, bundle, fake_llm):
    fake = fake_llm([{"intent": "assess_risk", "loan_amnt": 15000}, {"intent": "assess_risk", "fico_score": 700}])
    run(["I need 15k", "700"], fake, cfg, bundle)
    second = fake.requests[1]["messages"]
    assert second[1]["role"] == "assistant" and "still need" in second[1]["content"]
    assert second[2] == {"role": "user", "content": "700"}


def test_unit_conversions_happen_in_code(cfg, bundle):
    state = ConversationState()
    notes = A.merge_extraction(state, {"monthly_income": 5000, "monthly_debt": 1000, "term_months": 5,
                                       "emp_length_years": 15}, bundle)
    assert state.fields["annual_inc"] == 60000
    assert state.fields["dti"] == pytest.approx(20.0)        # 1000 / (60000 / 12)
    assert state.fields["term_months"] == 60                 # 5 years -> months
    assert state.fields["emp_length_years"] == 10            # Lending Club caps at "10+ years"
    assert any("monthly income" in n for n in notes)
    A.merge_extraction(state, {"annual_inc": 120000}, bundle)  # income correction recomputes DTI
    assert state.fields["dti"] == pytest.approx(10.0)


# ----------------------------------------------------------------------------
# Edge cases: no garbage predictions
# ----------------------------------------------------------------------------
def test_missing_required_fields_trigger_follow_up_not_prediction(cfg, bundle, fake_llm):
    (reply,), state = run(["I need 15k and I make 65k"], fake_llm([{"intent": "assess_risk", "loan_amnt": 15000,
                                                                    "annual_inc": 65000}]), cfg, bundle)
    assert reply.result is None
    for label in ("Loan term", "Credit score", "Loan purpose"):
        assert label in reply.text
    assert state.fields == {"loan_amnt": 15000, "annual_inc": 65000}


def test_ambiguous_input_asks_for_clarification(cfg, bundle, fake_llm):
    fake = fake_llm([
        {"intent": "assess_risk", "loan_amnt": 10000, "annual_inc": 5000},           # "I make 5000"
        {"intent": "assess_risk", "monthly_income": 5000},                           # "per month"
        {"intent": "assess_risk", "clarification_needed": "What is your credit score?"},  # "my credit is good"
    ])
    state = ConversationState()
    first = handle_message("I want 10k and I make 5000", state, fake, MODEL, cfg, bundle)
    assert first.result is None and "per month" in first.text
    assert "annual_inc" not in state.fields  # the implausible figure is held back, not used
    second = handle_message("per month", state, fake, MODEL, cfg, bundle)
    assert second.result is None and state.fields["annual_inc"] == 60000
    third = handle_message("my credit is good", state, fake, MODEL, cfg, bundle)
    assert third.result is None and third.text == "What is your credit score?"


@pytest.mark.parametrize("bad, expected", [
    ({"loan_amnt": 250000}, "outside the range"),
    ({"term_months": 48}, "36 or 60 months"),
    ({"fico_score": 900}, "outside the range"),
])
def test_out_of_range_values_are_rejected(cfg, bundle, fake_llm, bad, expected):
    (reply,), _ = run(["..."], fake_llm([{**FULL, **bad}]), cfg, bundle)
    assert reply.result is None and expected in reply.text


@pytest.mark.parametrize("intent, expected", [("off_topic", "I can only help"), ("help", "Required:")])
def test_out_of_scope_and_help_requests(cfg, bundle, fake_llm, intent, expected):
    (reply,), _ = run(["What will the stock market do?"], fake_llm([{"intent": intent}]), cfg, bundle)
    assert reply.result is None and expected in reply.text


def test_empty_message_and_reset(cfg, bundle, fake_llm):
    state = ConversationState(fields={"loan_amnt": 15000.0})
    assert "describe the loan" in handle_message("   ", state, fake_llm([]), MODEL, cfg, bundle).text
    handle_message("start over", state, fake_llm([{"intent": "reset"}]), MODEL, cfg, bundle)
    assert state.fields == {}


def test_llm_failure_returns_graceful_message(cfg, bundle, fake_llm):
    (reply,), _ = run(["anything"], fake_llm(raise_error=True), cfg, bundle)
    assert reply.result is None and "couldn't process" in reply.text


# ----------------------------------------------------------------------------
# Prediction and grounded explanation
# ----------------------------------------------------------------------------
def test_complete_input_returns_model_prediction(cfg, bundle, fake_llm):
    (reply,), _ = run(["..."], fake_llm([FULL]), cfg, bundle)
    r = reply.result
    assert r is not None and 0 <= r["p_repaid"] <= 1
    assert r["p_repaid"] + r["p_default"] == pytest.approx(1)
    assert f"{r['p_repaid']:.0%}" in reply.text                       # the prediction is in the response
    assert "not a lending decision or financial advice" in reply.text  # the caveat is in the response
    # the number comes from the trained model, not the LLM
    expected = {f: np.nan for f in bundle.features}
    expected.update(loan_amnt=15000, term_months=36, annual_inc=65000, fico_score=700,
                    dti=round(900 / (65000 / 12) * 100, 2), purpose="credit_card", home_ownership=None)
    p_default = bundle.model.predict_proba(pd.DataFrame([expected])[bundle.features])[0, 1]
    assert r["p_default"] == pytest.approx(float(p_default))


def _with_factors(result_level="about average"):
    return {"p_repaid": 0.78, "p_default": 0.22, "risk_level": result_level, "average_default_rate": 0.2,
            "assumed_values": {}, "factors": [
                {"id": "term_months", "label": "loan term", "value": "60 months", "typical": None,
                 "position": None, "intuitive": True, "effect": "raises", "display": "loan term (60 months)"},
                {"id": "dti", "label": "debt-to-income ratio", "value": "10.0%", "typical": "17.5%",
                 "position": "below", "intuitive": True, "effect": "lowers",
                 "display": "debt-to-income ratio (10.0% vs. typical 17.5%)"}]}


def test_explanation_uses_valid_llm_sentences(cfg, fake_llm):
    fake = fake_llm(explanation={"summary": "Overall, this loan carries typical risk.",
                                 "term_months": "A longer term leaves more time for setbacks.",
                                 "dti": "Less of the income is already committed to debt."})
    text = A.explain(fake, MODEL, cfg, _with_factors())
    assert "Overall, this loan carries typical risk." in text
    assert "A longer term leaves more time for setbacks." in text
    assert text.index("78%") < text.index("Raising the risk") < text.index("Lowering the risk")
    assert text.rstrip().endswith("financial advice._")


def test_explanation_rejects_contradictions_and_invented_numbers(cfg, fake_llm):
    fake = fake_llm(explanation={"summary": "This loan is higher than average risk.",        # contradicts level
                                 "term_months": "A longer term lowers the risk of default.",   # wrong direction
                                 "dti": "About 78% of borrowers like you repay."})             # invented number
    text = A.explain(fake, MODEL, cfg, _with_factors())
    assert "higher than average risk." not in text and "lowers the risk of default" not in text
    assert "About 78% of borrowers" not in text
    assert A.DEFAULT_SUMMARY["about average"] in text
    assert A.REASONS["term_months"][0] in text and A.REASONS["dti"][1] in text


def test_counterintuitive_factor_gets_neutral_explanation(cfg, fake_llm):
    result = _with_factors()
    result["factors"].append({"id": "fico_score", "label": "credit score", "value": "700", "typical": "692",
                              "position": "above", "intuitive": False, "effect": "raises",
                              "display": "credit score (700 vs. typical 692)"})
    fake = fake_llm(explanation={"fico_score": "A strong score reflects reliable payments."})
    text = A.explain(fake, MODEL, cfg, result)
    assert "above the typical value, but combined with your other details" in text
    asked = [f["id"] for f in json.loads(fake.requests[0]["messages"][-1]["content"])["factors"]]
    assert "fico_score" not in asked  # the LLM isn't asked to justify a counterintuitive effect


def test_explanation_falls_back_to_template_when_llm_fails(cfg, fake_llm):
    text = A.explain(fake_llm(raise_error=True), MODEL, cfg, _with_factors())
    assert "78% chance this loan will be repaid in full" in text and A.REASONS["dti"][1] in text


# ----------------------------------------------------------------------------
# Secrets handling
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("value", [None, "your_key_here"])
def test_missing_or_placeholder_api_key_raises_clear_error(monkeypatch, value):
    monkeypatch.setattr(A, "load_dotenv", lambda *a, **k: None)  # ignore any local .env
    if value is None:
        monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    else:
        monkeypatch.setenv("NEBIUS_API_KEY", value)
    with pytest.raises(RuntimeError, match="NEBIUS_API_KEY"):
        A.get_llm_client()


def test_env_values_with_windows_line_endings_are_cleaned(monkeypatch):
    """`docker run --env-file` keeps CRLF endings from Windows-edited .env files."""
    monkeypatch.setattr(A, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("NEBIUS_API_KEY", "real-key\r")
    monkeypatch.setenv("NEBIUS_BASE_URL", "https://example.test/v1/\r")
    monkeypatch.setenv("LLM_MODEL", "nvidia/Nemotron-3_5-Lightning\r")
    client = A.get_llm_client()
    assert client.api_key == "real-key" and str(client.base_url) == "https://example.test/v1/"
    assert A.llm_model_name() == "nvidia/Nemotron-3_5-Lightning"
