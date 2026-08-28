from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from docextract.extractors import run_extractor  # noqa: E402
from docextract.guardrails import validate_model_output  # noqa: E402


METHODS = ["zero_shot_prompt", "few_shot_prompt", "fine_tuned_qlora"]

st.set_page_config(page_title="DocExtract", page_icon="DE", layout="wide")

st.title("DocExtract")
st.caption("Structured resume extraction benchmark and demo")

uploaded = st.file_uploader("Upload a resume text file", type=["txt", "md"])
default_text = """Maya Patel
maya.patel42@example.com | +1-555-410-8821 | Seattle, WA
Links: https://linkedin.com/in/maya-patel ; https://github.com/mayapatel

SUMMARY
Machine Learning Engineer with experience in Python, SQL, NLP and production APIs.

SKILLS
Python, SQL, Pandas, scikit-learn, PyTorch, FastAPI, Streamlit, NLP

EXPERIENCE
Machine Learning Engineer - Clearwater AI - Seattle, WA
2021-06 to Present
- Built extraction APIs with FastAPI
- Improved review time by 24%

EDUCATION
M.S. Data Science, University of Washington, 2021
"""

text = uploaded.read().decode("utf-8") if uploaded else st.text_area("Resume text", default_text, height=330)

cols = st.columns(3)
for col, method in zip(cols, METHODS):
    with col:
        st.subheader(method.replace("_", " ").title())
        output = run_extractor(text, method)
        validation = validate_model_output(output.raw_output)
        st.metric("Latency ms", f"{output.latency_ms:.2f}")
        st.metric("Schema valid", "Yes" if validation.valid else "No")
        if validation.data:
            st.json(validation.data.model_dump(mode="json"))
        else:
            st.error(validation.error)

st.divider()
st.subheader("Raw Model Output")
method = st.selectbox("Method", METHODS, index=2)
st.code(json.dumps(json.loads(run_extractor(text, method).raw_output), indent=2), language="json")
