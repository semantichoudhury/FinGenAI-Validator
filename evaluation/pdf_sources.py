"""Generate fictional PDFs, ingest PDF pages with stable citations, or ingest user-authorized PDFs."""
import argparse, hashlib, json, re
from pathlib import Path
from evaluation.dataset import ROOT, load

def generate_pdfs(docs, folder):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from reportlab.lib.utils import simpleSplit
    folder.mkdir(parents=True,exist_ok=True)
    groups={}
    for d in docs: groups.setdefault((d["company"],d["year"]),[]).append(d)
    for (company,year),pages in groups.items():
        out=folder/f"{company}-{year}.pdf"
        c=canvas.Canvas(str(out),pagesize=A4,invariant=1)
        for d in sorted(pages,key=lambda x:x["page"]):
            c.setFont("Helvetica-Bold",14);c.drawString(48,790,"FICTIONAL FINANCIAL STATEMENT")
            c.setFont("Helvetica",11)
            y=755
            for line in simpleSplit(d["text"],"Helvetica",11,480):
                c.drawString(48,y,line);y-=18
            c.setFont("Helvetica",9);c.drawString(48,60,f"Page {d['page']} | Synthetic portfolio data")
            c.showPage()
        c.save()

def ingest(folder, synthetic=False, max_chars=1600, overlap=200):
    from pypdf import PdfReader
    if max_chars<=overlap or overlap<0: raise ValueError("Require 0 <= overlap < max_chars")
    rows=[]
    paths=sorted(folder.glob("*.pdf"))
    if not paths: raise ValueError(f"No PDF files in {folder}")
    for p in paths:
        reader=PdfReader(str(p))
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        for num,page in enumerate(reader.pages,1):
            text=" ".join((page.extract_text() or "").split())
            if not text:
                print(f"Warning: {p.name} page {num} has no extractable text; OCR not implemented.")
                continue
            if synthetic:
                # Synthetic pages reproduce the benchmark's existing stable page IDs.
                text=re.sub(r"^FICTIONAL FINANCIAL STATEMENT\s*","",text)
                text=re.sub(r"\s+Page \d+ \| Synthetic portfolio data$","",text)
                rows.append({"chunk_id":f"{p.stem}-p{num}","document":p.name,"page":num,
                             "text":text,"source_sha256":digest})
            else:
                for n,start in enumerate(range(0,len(text),max_chars-overlap),1):
                    chunk=text[start:start+max_chars]
                    rows.append({"chunk_id":f"{p.stem}-{digest[:8]}-p{num}-c{n}","document":p.name,
                                 "page":num,"text":chunk,"source_sha256":digest})
                    if start+max_chars>=len(text):break
    if not rows: raise ValueError("No extractable text; use text-based authorized PDFs or OCR separately.")
    return rows

def write_jsonl(rows,out):
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text("".join(json.dumps(r)+"\n" for r in rows))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input-dir",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.input_dir:
        out=a.output or ROOT/"data"/"authorized_chunks.jsonl"
        rows=ingest(a.input_dir)
    else:
        folder=ROOT/"data"/"fictional_pdfs"
        generate_pdfs(load("documents.jsonl"),folder)
        rows=ingest(folder,synthetic=True)
        # Fail closed if PDF extraction changes reference content.
        gold={r["chunk_id"]:r["text"] for r in load("documents.jsonl")}
        got={r["chunk_id"]:r["text"] for r in rows}
        if gold!=got:raise SystemExit("Synthetic PDF round-trip mismatch; do not use this corpus for the benchmark.")
        out=a.output or ROOT/"data"/"pdf_documents.jsonl"
    write_jsonl(rows,out)
    print(f"Ingested {len(rows)} page chunks into {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
if __name__=="__main__":main()
