# FinGenAI Validator — validation report

Backend: **OLLAMA** | Split: holdout | 10 primary cases per configuration.

Live local Ollama results; human review remains pending.

| Configuration | Answer accuracy | Evidence coverage | Gate |
|---|---:|---:|---|
| A_rag_1b | 0.3 | 0.0 | FAIL |
| B_rag_3b | 0.6 | 0.8889 | FAIL |
| C_no_rag_1b | 0.0 | None | NOT_APPLICABLE_BASELINE |
| D_hybrid_1b | 0.3 | 0.0 | FAIL |

## Limitations
- Entirely fictional financial documents; not FinanceBench.
- Fixture embeddings are simulated, not semantic model measurements.
- Structured-answer and gold-evidence ID checks are proxies, not general semantic faithfulness.
- No API usage charges for local Ollama; hardware and electricity costs are not measured.
- Small templated benchmark; Wilson intervals are descriptive only, independence/representativeness is not assured.
- Latency includes retrieval and generation per request, excluding one-time index construction.

## Next action
Review human_review.csv and reconcile automated metrics against human judgement. No automated model approval.
