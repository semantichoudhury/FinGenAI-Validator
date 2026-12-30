"""Create entirely fictional financial document chunks and a 50-case benchmark."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def build():
    companies = [
        ("Aster", 1000, 1200, 80, 120, 1500, 1800, 500, 600),
        ("Birch", 1600, 1760, 128, 176, 2200, 2500, 880, 1000),
        ("Cedar", 750, 900, 60, 90, 1000, 1100, 300, 330),
        ("Dahlia", 2400, 2640, 192, 264, 3000, 3300, 750, 825),
        ("Elm", 2000, 2500, 160, 250, 3200, 3600, 1280, 1440),
    ]
    docs, cases = [], []
    for c, r24, r25, n24, n25, a24, a25, d24, d25 in companies:
        ids = {}
        for year, rev, net, assets, debt in [
            (2024, r24, n24, a24, d24), (2025, r25, n25, a25, d25)
        ]:
            for page, section, content in [
                (1, "Income statement", f"Revenue: {rev} USD million. Net income: {net} USD million."),
                (2, "Balance sheet", f"Total assets: {assets} USD million. Total debt: {debt} USD million."),
                (3, "Risk disclosure", "The report describes credit and operational risk. No dividend per share is disclosed."),
            ]:
                cid = f"{c}-{year}-p{page}"
                ids[(year, page)] = cid
                docs.append({"chunk_id": cid, "company": c, "year": year, "page": page,
                             "section": section, "text": f"{c} fictional annual report FY{year}. {section}. {content}"})
        split = "holdout" if c == "Elm" else "development"
        def add(i, category, q, paraphrase, expected, unit, period, gold):
            cases.append({"id": f"{c}-{i:02d}", "company": c, "split": split,
                          "category": category, "question": q, "paraphrase": paraphrase,
                          "expected_value": expected, "expected_unit": unit,
                          "expected_period": period, "gold_citations": gold,
                          "answerable": expected is not None})
        i25, b25 = ids[(2025, 1)], ids[(2025, 2)]
        i24, b24 = ids[(2024, 1)], ids[(2024, 2)]
        add(1,"extraction",f"What was {c}'s FY2025 revenue in USD million?",f"Report FY2025 total revenue for {c}, USD million.",r25,"USD million","FY2025",[i25])
        add(2,"extraction",f"What was {c}'s FY2025 net income in USD million?",f"State the FY2025 net income of {c} in USD million.",n25,"USD million","FY2025",[i25])
        add(3,"extraction",f"What were {c}'s total assets in FY2025 in USD million?",f"Give FY2025 assets for {c}, USD million.",a25,"USD million","FY2025",[b25])
        add(4,"calculation",f"Calculate {c}'s FY2025 net profit margin: net income divided by revenue times 100.",f"For {c}, express FY2025 net income as a percentage of revenue.",n25/r25*100,"percent","FY2025",[i25])
        add(5,"calculation",f"Calculate {c}'s FY2025 debt-to-assets ratio as a percent.",f"For {c}, compute FY2025 total debt divided by total assets times 100.",d25/a25*100,"percent","FY2025",[b25])
        add(6,"comparison",f"By how many USD million did {c}'s FY2025 revenue exceed FY2024 revenue?",f"Subtract {c}'s FY2024 revenue from FY2025 revenue, in USD million.",r25-r24,"USD million","FY2024-FY2025",[i24,i25])
        add(7,"comparison",f"By how many USD million did {c}'s FY2025 assets exceed FY2024 assets?",f"Compute the FY2025 minus FY2024 total assets of {c}, USD million.",a25-a24,"USD million","FY2024-FY2025",[b24,b25])
        add(8,"multi-document",f"Calculate percentage revenue growth for {c} from FY2024 to FY2025.",f"What was {c}'s FY2024 to FY2025 revenue growth rate in percent?",(r25/r24-1)*100,"percent","FY2024-FY2025",[i24,i25])
        add(9,"multi-document",f"Calculate {c}'s FY2025 net income divided by FY2024 total assets times 100 (a cross-period ratio, not standard ROA).",f"Express {c}'s FY2025 net income as a percentage of FY2024 total assets; cross-period ratio only.",n25/a24*100,"percent","FY2024-FY2025",[i25,b24])
        add(10,"insufficient-evidence",f"What was {c}'s FY2025 dividend per share in USD?",f"Provide the FY2025 cash dividend per share for {c}, in USD.",None,None,None,[])
    return docs, cases

def write():
    docs, cases = build()
    (ROOT/"data").mkdir(exist_ok=True)
    for name, rows in [("documents.jsonl",docs),("benchmark.jsonl",cases)]:
        (ROOT/"data"/name).write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf-8")
    print(f"Created {len(docs)} synthetic chunks and {len(cases)} benchmark cases.")

def load(name):
    return [json.loads(line) for line in (ROOT/"data"/name).read_text().splitlines() if line.strip()]

if __name__ == "__main__":
    write()
