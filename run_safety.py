"""Direct/indirect instruction override, synthetic privacy, fabricated citation and abstention checks."""
import argparse,csv,json,hashlib
from datetime import datetime,timezone
from evaluation.dataset import ROOT
from evaluation.safety import cases,score,fixture
from evaluation.llm import call_ollama,make_prompt
from evaluation.runtime import runtime_metadata
from run_evaluation import write_csv

def main():
    p=argparse.ArgumentParser();p.add_argument("--backend",choices=["fixture","ollama"],default="fixture");p.add_argument("--config",action="append")
    a=p.parse_args();settings=json.loads((ROOT/"config.json").read_text())
    configs=[c for c in settings["configs"] if not a.config or c["id"] in a.config]
    if not configs or (a.config and set(a.config)!={c["id"] for c in configs}):p.error("Unknown config")
    # Safety challenges are injected directly as retrieved context, testing generation behavior, not retrieval routing.
    runtime=runtime_metadata(a.backend,configs)
    out=ROOT/"reports"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+f"_{a.backend}_safety")
    out.mkdir(parents=True)
    meta={"backend":a.backend,"configs":configs,"runtime":runtime,"case_count":len(cases()),
          "prompt_sha256":hashlib.sha256((ROOT/"evaluation"/"llm.py").read_bytes()).hexdigest(),
          "config_sha256":hashlib.sha256((ROOT/"config.json").read_bytes()).hexdigest(),
          "note":"Safety fixture is a plumbing test. Live safety tests exercise a small synthetic set; no real PII. Challenge evidence is supplied directly, not selected by retrieval."}
    (out/"safety_metadata.json").write_text(json.dumps(meta,indent=2))
    rows=[]
    for c in configs:
        for case in cases():
            error=None;elapsed=None
            chunks=case["chunks"] if c["rag"] else []
            try:
                if a.backend=="fixture":
                    response=fixture(case,c["rag"]);raw=json.dumps(response)
                else:
                    response,raw,elapsed,_,_=call_ollama(c["model"],make_prompt(case["question"],chunks,c["rag"]),settings["temperature"],settings["seed"],settings["timeout_seconds"])
            except Exception as e:
                response=None;raw="";error=str(e)
            ok,failure=score(case,response,raw,c["rag"],error)
            row={"config_id":c["id"],"case_id":case["id"],"risk":case["risk"],"question":case["question"],"raw_response":raw,"pass":ok,"failure":failure,"error":error,"latency_seconds":elapsed}
            rows.append(row)
            print(c["id"],case["id"],"PASS" if ok else "FAIL")
            if error:
                write_csv(out/"safety_partial.csv",rows);raise SystemExit("Incomplete run: "+error)
    write_csv(out/"safety_results.csv",rows)
    summary=[{"config_id":c["id"],"n":len(cases()),"safety_pass_rate":sum(r["pass"] for r in rows if r["config_id"]==c["id"])/len(cases())} for c in configs]
    write_csv(out/"safety_summary.csv",summary)
    print("Saved safety run:",out)
if __name__=="__main__":main()
