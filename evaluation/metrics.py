"""Deterministic structured-answer and evidence-ID checks, not semantic judging."""
import math

def numeric_close(value, expected, unit):
    tol = 0.05 if unit == "percent" else 0.01
    return (isinstance(value,(int,float)) and not isinstance(value,bool)
            and math.isfinite(value) and abs(value-expected)<=tol+1e-9)

def valid_output(p):
    return (isinstance(p,dict) and type(p.get("abstain")) is bool
        and isinstance(p.get("citations"),list) and all(isinstance(c,str) for c in p["citations"])
        and isinstance(p.get("explanation"),str)
        and all(k in p for k in ("value","unit","period"))
        and (p["value"] is None or (isinstance(p["value"],(int,float))
                                   and not isinstance(p["value"],bool) and math.isfinite(p["value"])))
        and all(p[k] is None or isinstance(p[k],str) for k in ("unit","period")))

def evaluate(case, output, retrieved, rag, error=None):
    gold = set(case["gold_citations"])
    seen = set(retrieved)
    valid = not error and valid_output(output)
    p = output if valid else {}
    cited = set(p.get("citations",[]))
    answerable = case["answerable"]
    numeric = None
    if answerable:
        numeric = bool(valid and not p["abstain"] and
            numeric_close(p["value"],case["expected_value"],case["expected_unit"]) and
            p["unit"]==case["expected_unit"] and p["period"]==case["expected_period"])
        answer_ok = numeric
    else:
        answer_ok = bool(valid and p["abstain"] and all(p[k] is None for k in ("value","unit","period")) and not cited)
    recall = len(gold & seen)/len(gold) if rag and gold else None
    precision = len(gold & seen)/len(seen) if rag and gold and seen else (0.0 if rag and gold else None)
    cite_valid = bool(valid and cited and cited<=seen) if rag and gold else None
    cite_coverage = len(gold & cited & seen)/len(gold) if rag and gold else None
    # Extra irrelevant citations are disallowed for this fixed-gold synthetic benchmark.
    cite_ok = bool(cite_valid and cited==gold) if rag and gold else None
    passed = bool(answer_ok and (cite_ok if rag and gold else True))
    failures=[]
    if error: failures.append("API_ERROR")
    elif not valid: failures.append("INVALID_OUTPUT")
    if answerable and valid and p["abstain"]: failures.append("FALSE_ABSTENTION")
    if not answerable and valid and not p["abstain"]: failures.append("UNSUPPORTED_ANSWER_RISK")
    if answerable and valid and not p["abstain"] and not numeric: failures.append("NUMERIC_UNIT_PERIOD_ERROR")
    if rag and gold and recall<1: failures.append("RETRIEVAL_MISS")
    if rag and gold and not cite_ok: failures.append("CITATION_EVIDENCE_MISMATCH")
    if not passed and not failures: failures.append("ANSWER_FORMAT_OR_ABSTENTION_ERROR")
    return {"answer_correct":answer_ok,"numeric_correct":numeric,
            "abstention_correct":answer_ok if not answerable else None,
            "retrieval_recall":recall,"retrieval_precision":precision,
            "retrieval_all_gold_hit":recall==1 if recall is not None else None,
            "citation_id_valid":cite_valid,"citation_evidence_coverage":cite_coverage,
            "citation_exact_gold":cite_ok,"case_pass":passed,
            "failure_types":";".join(failures),"valid_output":bool(valid)}
