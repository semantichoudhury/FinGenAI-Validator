"""Report agreement on human-reviewed cases (reviewer-entered labels only)."""
import argparse,csv,json
from pathlib import Path
def main():
    p=argparse.ArgumentParser()
    p.add_argument("file",type=Path)
    args=p.parse_args()
    rows=list(csv.DictReader(args.file.open()))
    results={ (r["config_id"],r["case_id"],r["variant"]):r for line in (args.file.parent/"results.jsonl").read_text().splitlines() if (r:=json.loads(line)) }
    correct=[]; grounded=[]; reviewed=0
    for r in rows:
        key=(r["config_id"],r["case_id"],r["variant"])
        actual=results[key]
        hc=r["human_correct"].strip().lower()
        hg=r["human_grounded"].strip().lower()
        reviewer=r["reviewer"].strip()
        if not reviewer or hc not in ("yes","no"): continue
        reviewed+=1
        correct.append((hc=="yes")==actual["answer_correct"])
        if actual["citation_exact_gold"] is not None and hg in ("yes","no"):
            grounded.append((hg=="yes")==actual["citation_exact_gold"])
    report={"queued_cases":len(rows),"reviewed_correctness_cases":reviewed,
            "correctness_agreement":sum(correct)/len(correct) if correct else None,
            "grounding_proxy_reviewed_cases":len(grounded),
            "grounding_proxy_agreement":sum(grounded)/len(grounded) if grounded else None,
            "note":"Selected review queue overrepresents failures; agreement is not unbiased model accuracy or a semantic faithfulness score."}
    print(json.dumps(report,indent=2))
    (args.file.parent/"review_agreement.json").write_text(json.dumps(report,indent=2))
if __name__=="__main__":main()
