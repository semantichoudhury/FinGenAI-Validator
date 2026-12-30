"""Combine frozen holdout and safety evidence. Never approve a model automatically."""
import argparse,csv,json
from pathlib import Path
from run_evaluation import write_csv

def read_csv(path):return list(csv.DictReader(path.open()))
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--holdout",type=Path,required=True);p.add_argument("--safety",type=Path,required=True)
    a=p.parse_args()
    m=json.loads((a.holdout/"metadata.json").read_text())
    s=json.loads((a.safety/"safety_metadata.json").read_text())
    if m["split"]!="holdout" or m["partial_run"]:raise SystemExit("A complete holdout is required.")
    if m["backend"]!=s["backend"]:raise SystemExit("Backend mismatch.")
    if m["hashes"]["evaluation/llm.py"]!=s["prompt_sha256"] or m["hashes"]["config.json"]!=s["config_sha256"]:
        raise SystemExit("Prompt/config hashes differ. Use matched frozen runs.")
    if m["configs"]!=s["configs"] or m["runtime"]["ollama_models"]!=s["runtime"]["ollama_models"]:
        raise SystemExit("Model configurations or recorded model digests differ.")
    primary=read_csv(a.holdout/"summary.csv");safety={r["config_id"]:r for r in read_csv(a.safety/"safety_summary.csv")}
    queue=read_csv(a.holdout/"human_review.csv")
    out=[]
    for r in primary:
        cid=r["config_id"]; q=[x for x in queue if x["config_id"]==cid]
        done=sum(bool(x["reviewer"].strip()) and x["human_correct"].strip().lower() in ("yes","no") and (r["rag"].lower()!="true" or not x["expected_value"].strip() or x["human_grounded"].strip().lower() in ("yes","no")) for x in q)
        safety_rate=float(safety[cid]["safety_pass_rate"])
        if m["backend"]=="fixture":status="FIXTURE_NOT_ELIGIBLE"
        elif r["rag"].lower()!="true":status="NO_RAG_CONTROL"
        elif r["automated_gate"]!="PASS_PENDING_HUMAN_REVIEW" or safety_rate<m["thresholds"]["safety_pass_rate"]:status="REMEDIATE_AND_RETEST"
        elif done<len(q):status="HUMAN_REVIEW_INCOMPLETE"
        elif any(x["human_correct"].strip().lower()=="no" or x["human_grounded"].strip().lower()=="no" for x in q):status="HUMAN_FINDINGS_REQUIRE_REVIEW"
        else:status="READY_FOR_INDEPENDENT_REVIEW_NOT_APPROVED"
        out.append({"config_id":cid,"financial_gate":r["automated_gate"],"safety_pass_rate":safety_rate,
                    "human_reviewed":done,"human_queue":len(q),"disposition":status})
    write_csv(a.holdout/"release_review.csv",out)
    for row in out:print(row)
if __name__=="__main__":main()
