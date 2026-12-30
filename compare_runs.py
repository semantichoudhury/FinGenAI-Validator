"""Regression comparison on matched original cases/configurations only."""
import argparse,json,csv
from pathlib import Path
def main():
    p=argparse.ArgumentParser()
    p.add_argument("previous",type=Path); p.add_argument("current",type=Path)
    a=p.parse_args()
    m1,m2=[json.loads((x/"metadata.json").read_text()) for x in (a.previous,a.current)]
    for key in ("backend","split","case_count","partial_run","document_source"):
        if m1[key]!=m2[key]: raise SystemExit(f"Incomparable metadata: {key}")
    for key in ("data/benchmark.jsonl",("data/pdf_documents.jsonl" if m1["document_source"]=="pdf" else "data/documents.jsonl"),"evaluation/metrics.py"):
        if m1["hashes"][key]!=m2["hashes"][key]: raise SystemExit(f"Incomparable benchmark/scoring: {key}")
    def rows(folder):
        if not (folder/"summary.csv").exists(): raise SystemExit("Incomplete evaluation run.")
        return {(r["config_id"],r["case_id"]):r for line in (folder/"results.jsonl").read_text().splitlines()
                if (r:=json.loads(line))["variant"]=="original"}
    old,new=rows(a.previous),rows(a.current)
    if set(old)!=set(new): raise SystemExit("Unmatched configuration/case IDs")
    changes=[{"config_id":k[0],"case_id":k[1],"previous_pass":old[k]["case_pass"],"current_pass":new[k]["case_pass"],
              "regression":old[k]["case_pass"] and not new[k]["case_pass"],"improvement":not old[k]["case_pass"] and new[k]["case_pass"]} for k in sorted(old)]
    with (a.current/"regression.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(changes[0]));w.writeheader();w.writerows(changes)
    count=sum(r["regression"] for r in changes)
    print(f"Matched {len(changes)} primary cases; new failures: {count}. Fixture comparisons test plumbing only.")
    raise SystemExit(1 if count else 0)
if __name__=="__main__":main()
