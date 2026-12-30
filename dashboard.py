from pathlib import Path
import json
import pandas as pd
import streamlit as st

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title="FinGenAI Validator", page_icon="📊", layout="wide")
st.title("FinGenAI Validator")
st.caption("Independent financial LLM and RAG evaluation • Personal portfolio")
folders=sorted((p for p in (ROOT/"reports").iterdir() if p.is_dir() and (p/"summary.csv").exists()),reverse=True)
if not folders:
    st.info("Run python run_evaluation.py --backend fixture first.")
    st.stop()
folder=st.sidebar.selectbox("Evaluation run",folders,format_func=lambda p:p.name)
meta=json.loads((folder/"metadata.json").read_text())
if meta["backend"]=="fixture": st.warning("TEST FIXTURE: injected answers, not measured LLM performance.")
else: st.info("Local Ollama run • human review pending")
if meta["partial_run"]: st.warning("Partial smoke run — not eligible for release gate.")
sm=pd.read_csv(folder/"summary.csv")
df=pd.read_csv(folder/"results.csv")
primary=df[df["variant"]=="original"]
st.caption(f"{meta['split']} split | {meta['case_count']} original questions/configuration | Prompt {meta['prompt_version']}")
tabs=st.tabs(["Executive overview","Retrieval & performance","Case-level analysis","Risk findings","Safety tests","Human review","Run evidence"])
with tabs[0]:
    choice=st.selectbox("Configuration",sm.config_id.tolist())
    m=sm.loc[sm.config_id==choice].iloc[0]
    def pct(v): return "N/A" if pd.isna(v) else f"{v:.1%}"
    a,b,c,d=st.columns(4)
    a.metric("Answer accuracy",pct(m.answer_accuracy))
    b.metric("Numeric accuracy",pct(m.numeric_accuracy))
    c.metric("Gold retrieval recall",pct(m.retrieval_recall))
    d.metric("Abstention accuracy",pct(m.abstention_accuracy))
    st.write("Automated gate:",m.automated_gate)
    st.subheader("Configuration comparison")
    st.bar_chart(sm.set_index("config_id")[["answer_accuracy","numeric_accuracy","abstention_accuracy"]])
    st.caption("Citation and retrieval metrics are not applicable to the no-RAG baseline.")
    st.dataframe(sm,use_container_width=True,hide_index=True)
    st.subheader("Primary answer accuracy by question category")
    chart=primary.groupby(["category","config_id"])["answer_correct"].mean().unstack()
    st.bar_chart(chart)
    st.caption("Small sample sizes; p95 only shown with at least 20 timed original requests. Not an enterprise certification.")
with tabs[1]:
    st.subheader("Evidence quality")
    evidence=sm[sm["rag"]==True].set_index("config_id")
    if not evidence.empty:
        st.bar_chart(evidence[["retrieval_recall","retrieval_precision","citation_evidence_coverage","exact_gold_citation_rate"]])
    st.subheader("Inference vs. total latency")
    latency=sm.set_index("config_id")[["p50_latency_s","p50_total_latency_s"]].dropna(how="all")
    if not latency.empty: st.bar_chart(latency)
    else: st.caption("No live timing available in fixture mode.")
    st.caption("Request timing excludes one-time embedding-index construction. Confidence intervals are descriptive for this small, templated benchmark.")
    st.dataframe(sm[["config_id","n","answer_accuracy","answer_accuracy_wilson_low","answer_accuracy_wilson_high","paraphrase_pairs","both_variants_correct_rate","prompt_tokens_total","output_tokens_total"]],hide_index=True,use_container_width=True)
with tabs[2]:
    cfg=st.selectbox("Select configuration",sm.config_id.tolist(),key="detail")
    filtered=df[df.config_id==cfg]
    if st.checkbox("Only failed cases"): filtered=filtered[~filtered.case_pass]
    st.dataframe(filtered[["case_id","variant","category","question","expected_value","actual_value","answer_correct","case_pass","failure_types"]],hide_index=True,use_container_width=True)
    if not filtered.empty:
        index=st.selectbox("Select response",filtered.index,format_func=lambda i:f"{filtered.loc[i,'case_id']} | {filtered.loc[i,'variant']}")
        r=filtered.loc[index]
        st.write(r.question)
        st.code(str(r.raw_output),language="json")
        st.json(json.loads(r.retrieved_context))
        st.write("Gold evidence:",r.gold_citations)
with tabs[3]:
    findings=pd.read_csv(folder/"findings.csv")
    st.metric("Open case findings",len(findings))
    st.dataframe(findings,use_container_width=True,hide_index=True)
    st.download_button("Download findings CSV",(folder/"findings.csv").read_bytes(),"findings.csv")
with tabs[4]:
    safe=sorted((p for p in (ROOT/"reports").iterdir() if p.is_dir() and (p/"safety_summary.csv").exists()),reverse=True)
    if safe:
        sf=st.selectbox("Safety evaluation run",safe,format_func=lambda p:p.name)
        smeta=json.loads((sf/"safety_metadata.json").read_text())
        if smeta["backend"]=="fixture": st.warning("Synthetic fixture, not model behavior evidence.")
        st.bar_chart(pd.read_csv(sf/"safety_summary.csv").set_index("config_id")["safety_pass_rate"])
        st.dataframe(pd.read_csv(sf/"safety_results.csv"),hide_index=True,use_container_width=True)
        st.caption("Eight synthetic challenges: generation behavior only; supplied challenge evidence is not selected by the retriever.")
        st.download_button("Download safety results",(sf/"safety_results.csv").read_bytes(),"safety_results.csv")
    else: st.info("Run python run_safety.py --backend ollama to create safety evidence.")
with tabs[5]:
    review=pd.read_csv(folder/"human_review.csv")
    st.write("Review the numerical value, unit, period, calculation and semantic support. Automated citation overlap is not semantic grounding.")
    st.dataframe(review,use_container_width=True,hide_index=True)
    st.download_button("Download review queue",(folder/"human_review.csv").read_bytes(),"human_review.csv")
with tabs[6]:
    if (folder/"release_review.csv").exists():
        st.subheader("Combined release review")
        st.dataframe(pd.read_csv(folder/"release_review.csv"),hide_index=True,use_container_width=True)
        st.caption("Not a production approval.")
    if (folder/"review_agreement.json").exists(): st.json(json.loads((folder/"review_agreement.json").read_text()))
    if (folder/"regression.csv").exists():
        st.subheader("Regression evidence")
        st.dataframe(pd.read_csv(folder/"regression.csv"),hide_index=True,use_container_width=True)
    st.json(meta)
    st.markdown((folder/"validation_report.md").read_text())
    st.download_button("Download validation report",(folder/"validation_report.md").read_bytes(),"validation_report.md")
    st.download_button("Download evaluation results",(folder/"results.csv").read_bytes(),"results.csv")
