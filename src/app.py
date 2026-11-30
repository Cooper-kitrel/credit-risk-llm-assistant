"""Streamlit chat interface for the loan repayment risk assistant.

    streamlit run src/app.py

All logic lives in src/assistant.py; this file only handles the UI.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `streamlit run src/app.py` can import src.*

import pandas as pd
import streamlit as st

from src import assistant as A
from src.preprocess import load_config

st.set_page_config(page_title="Loan Repayment Risk Assistant", page_icon="💳", layout="wide")

EXAMPLES = [
    "I want to borrow $15k over 3 years to pay off credit cards. I make $65k a year, my credit score "
    "is about 700, and I pay $900 a month on debts.",
    "I need $25,000 for 5 years to start a small business. I earn $6,000 a month, my FICO is 660, "
    "and my debt-to-income ratio is 28%.",
    "What will the stock market do next year?",
]


# ----------------------------------------------------------------------------
# Resources (loaded once per server process)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the model...")
def load_resources():
    cfg = load_config()
    bundle = A.load_model_bundle(cfg)
    client = A.get_llm_client()
    model_name = A.llm_model_name()
    return cfg, bundle, client, model_name, A.check_model_available(client, model_name)


try:
    cfg, bundle, client, model_name, llm_available = load_resources()
except FileNotFoundError as exc:
    st.error(f"**Model not found.** {exc}")
    st.stop()
except RuntimeError as exc:
    st.error(f"**LLM not configured.** {exc}")
    st.stop()

if "conversation" not in st.session_state:
    st.session_state.conversation = A.ConversationState()
    st.session_state.messages = [{
        "role": "assistant",
        "content": "Hi! Describe the loan and the borrower, and I'll estimate the chance it gets repaid. "
                   "Type **help** to see what I need, or try an example from the sidebar.",
    }]


def reset() -> None:
    for key in ("conversation", "messages"):
        st.session_state.pop(key, None)


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------
def render_result(result: dict) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric("Chance of repayment", f"{result['p_repaid']:.0%}")
    c2.metric("Chance of default", f"{result['p_default']:.0%}")
    c3.metric("Risk vs. typical borrower", result["risk_level"].capitalize(),
              help=f"Typical borrower default rate in the data: {result['average_default_rate']:.0%}")
    with st.expander("How this estimate was made"):
        left, right = st.columns(2)
        with left:
            st.markdown("**Raising the risk** (vs. a typical borrower)")
            st.markdown(md("\n".join(f"- {f}" for f in result["factors_raising_risk"]) or "_None of your inputs_"))
            st.markdown("**Lowering the risk** (vs. a typical borrower)")
            st.markdown(md("\n".join(f"- {f}" for f in result["factors_lowering_risk"]) or "_None of your inputs_"))
        with right:
            st.markdown("**Your inputs**")
            st.dataframe(pd.Series(result["inputs"], name="value"), use_container_width=True)
            if result["assumed_values"]:
                st.markdown("**Assumed (typical) values** - tell me these for a more specific estimate")
                st.dataframe(pd.Series(result["assumed_values"], name="assumed"), use_container_width=True)


def md(text: str) -> str:
    """Escape $ so Streamlit doesn't render text between two dollar signs as a math formula."""
    return text.replace("$", "\\$")


def render_message(msg: dict) -> None:
    with st.chat_message(msg["role"]):
        st.markdown(md(msg["content"]))
        for note in msg.get("notes", []):
            st.caption(md(note))
        if msg.get("result"):
            render_result(msg["result"])


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("Loan Repayment Risk Assistant")
    st.caption("Estimates the probability a personal loan is repaid in full, using an XGBoost model "
               "trained on Lending Club loans (2007-2018).")
    if not llm_available:
        st.warning(f"The configured LLM `{model_name}` was not found in the provider's model list. "
                   "Check LLM_MODEL in your .env file.")

    st.subheader("Details so far")
    fields = st.session_state.conversation.fields
    if fields:
        shown = {A.FEATURE_INFO[k][0]: A._display_value(k, v) for k, v in fields.items() if k in A.FEATURE_INFO}
        st.dataframe(pd.Series(shown, name="value"), use_container_width=True)
    else:
        st.caption("Nothing yet.")
    st.button("Start over", on_click=reset, use_container_width=True)

    st.subheader("Try an example")
    for i, example in enumerate(EXAMPLES):
        if st.button(example[:60] + "...", key=f"example_{i}", use_container_width=True):
            st.session_state.pending = example

    meta = bundle.metadata
    with st.expander("About the model"):
        st.markdown(
            f"- **Model:** `{meta['model_name']}`\n"
            f"- **Test ROC-AUC:** {meta['test_metrics']['roc_auc']:.3f}\n"
            f"- **Calibration error (ECE):** {meta['test_metrics']['ece']:.3f}\n"
            f"- **Typical default rate:** {meta['test_metrics']['observed_default_rate']:.1%}\n"
            f"- **LLM:** `{model_name}` (extracts details and writes explanations; "
            "the prediction itself comes from the trained model)"
        )
    st.caption("Not financial advice. Estimates reflect historical Lending Club loans and are not a lending decision.")


# ----------------------------------------------------------------------------
# Chat
# ----------------------------------------------------------------------------
st.title("Will this loan be repaid?")
for msg in st.session_state.messages:
    render_message(msg)

prompt = st.chat_input("Describe the loan: amount, term, income, credit score, monthly debts, purpose...")
prompt = prompt or st.session_state.pop("pending", None)

if prompt:
    user_msg = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_msg)
    render_message(user_msg)
    with st.spinner("Thinking..."):
        reply = A.handle_message(prompt, st.session_state.conversation, client, model_name, cfg, bundle)
    assistant_msg = {"role": "assistant", "content": reply.text, "notes": reply.notes, "result": reply.result}
    st.session_state.messages.append(assistant_msg)
    st.rerun()  # redraw so the sidebar shows the updated details
