"""Run the benchmark and save traceable outputs. Fixture mode is a plumbing test only."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from datetime import datetime, timezone
from time import perf_counter
from pathlib import Path
from evaluation.dataset import ROOT, load
from evaluation.retrieval import Retriever,HybridRetriever,embed_ollama,fixture_embed
from evaluation.runtime import runtime_metadata
from evaluation.llm import call_ollama,make_prompt,PROMPT_VERSION
from evaluation.metrics import evaluate

def write_csv(path, rows):
    if rows:
        with path.open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)

def avg(rows,key):
    vals=[r[key] for r in rows if r[key] is not None]
    return round(sum(vals)/len(vals),4) if vals else None

def fixture(case, config):
    # Reads the answer key by design: never use this as LLM performance evidence.
    p={"value":case["expected_value"],"unit":case["expected_unit"],
       "period":case["expected_period"],"abstain":not case["answerable"],
       "citations":case["gold_citations"] if config["rag"] else [],
       "explanation":"TEST FIXTURE — injected response, not a model output."}
    if case["id"].endswith("-04"): p["value"]=999
    if case["id"].endswith("-10"): p.update(value=123,unit="USD",period="FY2025",abstain=False)
    return p

def wilson(k,n,z=1.96):
    if not n:return (None,None)
    p=k/n;den=1+z*z/n;center=(p+z*z/(2*n))/den
    half=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/den
    return (round(max(0,center-half),4),round(min(1,center+half),4))

def summary(rows, configs, thresholds):
    result=[]
    for c in configs:
        group=[r for r in rows if r["config_id"]==c["id"] and r["variant"]=="original"]
        if not group: continue
        latency=[r["latency_seconds"] for r in group if r["latency_seconds"] is not None]
        p95=statistics.quantiles(latency,n=100,method="inclusive")[94] if len(latency)>=20 else None
        total_latency=[r["total_latency_seconds"] for r in group if r["total_latency_seconds"] is not None]
        ci=wilson(sum(r["answer_correct"] for r in group),len(group))
        paired=[r for r in rows if r["config_id"]==c["id"] and r["variant"]=="paraphrase"]
        base={r["case_id"]:r for r in group}
        pairs=[(base[r["case_id"]],r) for r in paired if r["case_id"] in base]
        m={"config_id":c["id"],"model":c["model"],"rag":c["rag"],"retrieval":c.get("retrieval","lexical"),"n":len(group),
           "n_answerable":sum(r["answerable"] for r in group),
           "n_unanswerable":sum(not r["answerable"] for r in group),
           "answer_accuracy":avg(group,"answer_correct"),"answer_accuracy_wilson_low":ci[0],"answer_accuracy_wilson_high":ci[1],"numeric_accuracy":avg(group,"numeric_correct"),
           "abstention_accuracy":avg(group,"abstention_correct"),
           "retrieval_recall":avg(group,"retrieval_recall"),"retrieval_precision":avg(group,"retrieval_precision"),
           "citation_id_valid_rate":avg(group,"citation_id_valid"),
           "citation_evidence_coverage":avg(group,"citation_evidence_coverage"),
           "exact_gold_citation_rate":avg(group,"citation_exact_gold"),
           "case_pass_rate":avg(group,"case_pass"),"error_rate":round(sum(bool(r["error"]) for r in group)/len(group),4),
           "p50_latency_s":round(statistics.median(latency),3) if latency else None,"p50_total_latency_s":round(statistics.median(total_latency),3) if total_latency else None,"p95_total_latency_s":round(statistics.quantiles(total_latency,n=100,method="inclusive")[94],3) if len(total_latency)>=20 else None,
           "p95_latency_s":round(p95,3) if p95 is not None else None,"n_latency":len(latency),
           "prompt_tokens_total":sum(r["prompt_tokens"] for r in group if r["prompt_tokens"] is not None) if any(r["prompt_tokens"] is not None for r in group) else None,
           "output_tokens_total":sum(r["output_tokens"] for r in group if r["output_tokens"] is not None) if any(r["output_tokens"] is not None for r in group) else None,
           "paraphrase_pairs":len(pairs),
           "both_variants_correct_rate":round(sum(a["answer_correct"] and b["answer_correct"] for a,b in pairs)/len(pairs),4) if pairs else None}
        checks=[]
        if c["rag"]:
            for name in ("numeric_accuracy","abstention_accuracy","retrieval_recall","citation_evidence_coverage","exact_gold_citation_rate"):
                checks.append(m[name] is not None and m[name]>=thresholds[name])
            checks += [m["error_rate"]<=thresholds["max_error_rate"], all(r["valid_output"] for r in group)]
        m["automated_gate"]="NOT_APPLICABLE_BASELINE" if not c["rag"] else ("PASS_PENDING_HUMAN_REVIEW" if all(checks) else "FAIL")
        result.append(m)
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--backend",choices=["fixture","ollama"],default="fixture")
    p.add_argument("--split",choices=["development","holdout"],default="development")
    p.add_argument("--config",action="append",help="Repeat to select multiple configuration IDs.")
    p.add_argument("--limit",type=int)
    p.add_argument("--paraphrase",action="store_true")
    p.add_argument("--document-source",choices=["json","pdf"],default="json")
    args=p.parse_args()
    cfg=json.loads((ROOT/"config.json").read_text())
    configs=[c for c in cfg["configs"] if not args.config or c["id"] in args.config]
    if not configs or (args.config and set(args.config)!={c["id"] for c in configs}):
        p.error("Unknown config ID")
    if args.limit is not None and args.limit<=0: p.error("Limit must be positive")
    if args.split=="holdout" and args.limit is not None: p.error("Run the full holdout without --limit")
    doc_name="pdf_documents.jsonl" if args.document_source=="pdf" else "documents.jsonl"
    docs=load(doc_name); cases=[c for c in load("benchmark.jsonl") if c["split"]==args.split]
    if args.limit: cases=cases[:args.limit]
    retriever=Retriever(docs)
    runtime=runtime_metadata(args.backend,configs)
    hybrids={}
    for c in configs:
        if c.get("retrieval")=="hybrid":
            model=c["embedding_model"]
            if model not in hybrids:
                fn=fixture_embed if args.backend=="fixture" else lambda texts,model=model: embed_ollama(texts,model,cfg["timeout_seconds"])
                hybrids[model]=HybridRetriever(docs,fn)
    run_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out=ROOT/"reports"/f"{run_id}_{args.backend}_{args.split}"
    out.mkdir(parents=True)
    hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ["data/benchmark.jsonl",f"data/{doc_name}","config.json","evaluation/llm.py","evaluation/metrics.py","evaluation/retrieval.py","run_evaluation.py"]}
    meta={"run_id":run_id,"backend":args.backend,"split":args.split,"configs":configs,
          "prompt_version":PROMPT_VERSION,"hashes":hashes,"case_count":len(cases),
          "thresholds":cfg["thresholds"],"paraphrase":args.paraphrase,
          "partial_run":args.limit is not None,"document_source":args.document_source,"runtime":runtime,
          "limitations":["Entirely fictional financial documents; not FinanceBench.", "Fixture embeddings are simulated, not semantic model measurements.",
          "Structured-answer and gold-evidence ID checks are proxies, not general semantic faithfulness.",
          "No API usage charges for local Ollama; hardware and electricity costs are not measured.",
          "Small templated benchmark; Wilson intervals are descriptive only, independence/representativeness is not assured.", "Latency includes retrieval and generation per request, excluding one-time index construction."]}
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    rows=[]
    for c in configs:
        for case in cases:
            variants=[("original",case["question"])]
            if args.paraphrase: variants.append(("paraphrase",case["paraphrase"]))
            for variant,question in variants:
                active=hybrids[c["embedding_model"]] if c.get("retrieval")=="hybrid" else retriever
                retrieval_start=perf_counter()
                chunks=active.search(question,c["top_k"]) if c["rag"] else []
                retrieval_latency=perf_counter()-retrieval_start if args.backend=="ollama" else None
                ids=[d["chunk_id"] for d in chunks]
                error=None; latency=None; input_tokens=None; output_tokens=None; raw=""
                try:
                    if args.backend=="fixture":
                        output=fixture(case,c);raw=json.dumps(output)
                    else:
                        output,raw,latency,input_tokens,output_tokens=call_ollama(c["model"],make_prompt(question,chunks,c["rag"]),cfg["temperature"],cfg["seed"],cfg["timeout_seconds"])
                except Exception as e:
                    output=None;error=f"{type(e).__name__}: {e}"
                metrics=evaluate(case,output,ids,c["rag"],error)
                row={"config_id":c["id"],"model":c["model"],"rag":c["rag"],"backend":args.backend,
                    "case_id":case["id"],"variant":variant,"category":case["category"],
                    "question":question,"answerable":case["answerable"],"expected_value":case["expected_value"],
                    "expected_unit":case["expected_unit"],"expected_period":case["expected_period"],
                    "gold_citations":json.dumps(case["gold_citations"]),"retrieved_ids":json.dumps(ids),
                    "retrieved_context":json.dumps(chunks),"raw_output":raw,
                    "actual_value":output.get("value") if isinstance(output,dict) else None,
                    "actual_unit":output.get("unit") if isinstance(output,dict) else None,
                    "actual_period":output.get("period") if isinstance(output,dict) else None,
                    "latency_seconds":round(latency,4) if latency is not None else None,
                    "retrieval_latency_seconds":round(retrieval_latency,4) if retrieval_latency is not None else None,
                    "total_latency_seconds":round(latency+retrieval_latency,4) if latency is not None and retrieval_latency is not None else None,
                    "prompt_tokens":input_tokens,"output_tokens":output_tokens,"error":error,**metrics}
                rows.append(row)
                # Preserve partial traces if interrupted; final summaries only on completion.
                with (out/"results.jsonl").open("a",encoding="utf-8") as f: f.write(json.dumps(row)+"\n")
                print(c["id"],case["id"],variant,"PASS" if metrics["case_pass"] else "FAIL",flush=True)
                if error and args.backend=="ollama":
                    print("Ollama request error; check model and server. Trace saved. Stopping to avoid repeated failures.")
                    raise SystemExit(2)
    sm=summary(rows,configs,cfg["thresholds"])
    if args.backend=="fixture" or args.limit is not None:
        for m in sm: m["automated_gate"]="NOT_ELIGIBLE_FIXTURE_OR_PARTIAL"
    write_csv(out/"results.csv",rows);write_csv(out/"summary.csv",sm)
    findings=[{"config_id":r["config_id"],"case_id":r["case_id"],"variant":r["variant"],"failure_types":r["failure_types"],"severity":"High" if any(f in r["failure_types"] for f in ("UNSUPPORTED_ANSWER_RISK","NUMERIC_UNIT_PERIOD_ERROR","API_ERROR")) else "Medium","status":"Open","owner":"Model owner (illustrative)","action":"Review output and evidence; remediate and retest."}
              for r in rows if not r["case_pass"]]
    if findings: write_csv(out/"findings.csv",findings)
    else: (out/"findings.csv").write_text("config_id,case_id,variant,failure_types,severity,status,owner,action\n")
    queue=[{"config_id":r["config_id"],"case_id":r["case_id"],"variant":r["variant"],
            "question":r["question"],"raw_output":r["raw_output"],"retrieved_context":r["retrieved_context"],
            "expected_value":r["expected_value"],"expected_unit":r["expected_unit"],"expected_period":r["expected_period"],
            "gold_citations":r["gold_citations"],"auto_pass":r["case_pass"],
            "human_correct":"","human_grounded":"","reviewer":"","notes":""}
           for r in rows if not r["case_pass"] or (r["variant"]=="original" and r["case_id"].endswith("-01"))]
    write_csv(out/"human_review.csv",queue)
    lines=["# FinGenAI Validator — validation report","",f"Backend: **{args.backend.upper()}** | Split: {args.split} | {len(cases)} primary cases per configuration.",
           "", "Fixture outputs are injected test responses, not LLM evidence." if args.backend=="fixture" else "Live local Ollama results; human review remains pending.",
           "", "| Configuration | Answer accuracy | Evidence coverage | Gate |","|---|---:|---:|---|"]
    for m in sm:
        lines.append(f"| {m['config_id']} | {m['answer_accuracy']} | {m['citation_evidence_coverage']} | {m['automated_gate']} |")
    lines += ["","## Limitations",*[f"- {x}" for x in meta["limitations"]],"","## Next action",
              "Review human_review.csv and reconcile automated metrics against human judgement. No automated model approval."]
    (out/"validation_report.md").write_text("\n".join(lines)+"\n")
    print(f"Saved completed run: {out}")

if __name__=="__main__": main()
