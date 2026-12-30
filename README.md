# FinGenAI Validator — enhanced V1

Independent financial LLM/RAG validation, model risk and regression testing. Personal portfolio project using completely fictional financial statements. No employer systems, data or proprietary thresholds.

## What is implemented

- 10 synthetic annual-report PDFs, 30 financial page chunks and 50 benchmark questions: 15 extraction, 10 calculation, 10 comparison, 10 multi-document, 5 insufficient evidence.
- PDF generation, exact text extraction round-trip checks, document/page citations and SHA-256 source identifiers. Optional ingestion of authorized text PDFs; scanned documents require OCR separately. Arbitrary PDF queries are unscored and must be manually verified.
- Four configurations: A 1B lexical RAG; B 3B lexical RAG; C 1B no-RAG; D 1B hybrid lexical + Ollama embedding RAG. Hybrid retrieval uses reciprocal rank fusion of lexical and cosine rankings over the small page corpus; no external vector database is required.
- Numeric, unit, period, retrieved source, citation and refusal validation; paraphrase robustness, failure taxonomy, findings severity, input/output tokens and generation/total latency.
- Eight synthetic safety challenges for instruction override, fabricated citations, incorrect units, unsupported/out-of-scope claims and private-marker leakage. Challenge context is supplied directly to the generator; it does not test retrieval routing and is not a comprehensive adversarial assessment.
- Human review and agreement, regression checks, combined release-review disposition (not approval), Streamlit dashboard, reproducibility metadata and GitHub Actions offline tests.

## Quick start

Place this folder in `AI_ML_Portfolio/FinGenAI-Validator`, beside the two existing repositories. Do not initialize Git in the portfolio parent folder.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m evaluation.dataset
python -m evaluation.pdf_sources
python -m unittest discover -s tests -v
python run_evaluation.py --backend fixture --document-source pdf --split development
python run_safety.py --backend fixture
streamlit run dashboard.py
```

Fixture mode injects answers using the answer key; fixture hybrid vectors are simulated. It tests plumbing only. Never report these as actual model results.

## Live Ollama evaluation

Start Ollama and run:

```bash
ollama pull llama3.2:1b
ollama pull llama3.2:3b
ollama pull embeddinggemma
ollama list
python run_evaluation.py --backend ollama --document-source pdf --config A_rag_1b --limit 3
python run_evaluation.py --backend ollama --document-source pdf --config D_hybrid_1b --limit 3
python run_evaluation.py --backend ollama --document-source pdf --split development
python run_evaluation.py --backend ollama --document-source pdf --split development --paraphrase
python run_evaluation.py --backend ollama --document-source pdf --split holdout --paraphrase
python run_safety.py --backend ollama
```

Run the holdout only once the configuration is frozen. Four companies/40 development questions; one separate company/10 holdout questions. The answer keys are accessible in the repository, so this is a simulated holdout rather than a sealed blind test. Small sample and repeated templates limit interpretation. For slower devices, use repeatable `--config` flags to select a subset of configurations; holdout and safety must use identical configurations and recorded model digests for the combined review. The no-RAG baseline is intentionally challenged by fictional entities and is not a general LLM capability benchmark.

## Review and regression

Every completed financial evaluation produces timestamped reports in `reports/`. Use the actual folder name, not the placeholders below.

```bash
python review_results.py reports/YOUR_HOLDOUT_FOLDER/human_review.csv
python compare_runs.py reports/BASELINE_DEVELOPMENT_FOLDER reports/CHALLENGER_DEVELOPMENT_FOLDER
python release_review.py --holdout reports/YOUR_HOLDOUT_FOLDER --safety reports/YOUR_SAFETY_FOLDER
```

For each review row enter yes/no for human correctness, yes/no for grounding when applicable, reviewer and notes. Review the full explanation against evidence, not just the numeric value. The release review verifies complete matching frozen runs, illustrative financial gate, safety threshold, review completion and recorded findings. It cannot approve a model and does not replace governance. Review-agreement rate is descriptive of the selected failure-heavy queue.

If an API error occurs, the evaluation stops and preserves partial traces. No completed summary should be represented as available. P95 timing is reported only where at least 20 timed original requests are available. Local API metering is not an energy, hardware or total-cost estimate. Wilson intervals are descriptive only given the clustered templates.

## Optional authorized PDF demo

```bash
python query_document.py --question "What was Aster's FY2025 revenue in USD million?"
python query_document.py --hybrid --question "What was Aster's FY2025 net profit margin?"
```

To try a different authorized public/own PDF, place it in `data/authorized_pdfs/`, then:

```bash
python -m evaluation.pdf_sources --input-dir data/authorized_pdfs --output data/authorized_chunks.jsonl
python query_document.py --corpus data/authorized_chunks.jsonl --question "YOUR NUMERIC FINANCIAL QUESTION"
```

Keep these inputs and outputs local. Do not publish employer data or source PDFs without authorization. The scored benchmark remains synthetic; a real PDF requires separate labeled answers before benchmarking.

## Dashboard evidence

The Streamlit dashboard has executive overview, retrieval and performance, case analysis, risk findings, safety tests, human review and run evidence. Capture real live-run screenshots and add a public evidence subset only after inspection. Reports and generated PDFs are gitignored by default. GitHub Actions runs offline tests; live LLM tests run on your own Mac, not on the hosted CI worker.

## Reference inspiration and attribution

This is original custom code, not copied upstream source. Financial evaluation design references:
- https://github.com/promptfoo/promptfoo/tree/main/examples/eval-rag-full
- https://huggingface.co/datasets/PatronusAI/financebench (not included; CC BY-NC 4.0, confirm allowed use)
- https://docs.ollama.com/api/generate
- https://docs.ollama.com/capabilities/embeddings
- https://pypdf.readthedocs.io/en/latest/user/extract-text.html

Record and retain upstream attribution/license/commit if you later adapt code. Actual live results should be added after completing evaluation; the bundle contains no live model scores. Evidence ID overlap is not full semantic grounding; human review is indispensable. The synthetic benchmark and safety tests do not establish production readiness or compliance.
