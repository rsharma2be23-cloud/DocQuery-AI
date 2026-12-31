# Local demo walkthrough

Use the offline CPU environment from the [README](../README.md#local-cpu-quickstart). The app uses synthetic Atlas and Vega reports created by the demo script. Each has a cover and a results page. The Atlas report also has a ruled comparison table. The script contains the complete fixture text, and the PDFs are generated locally under ignored storage. No hosted keys or private documents are needed.

## Verify the durable API

```bash
python -m evaluation.phase6.demo
```

The script opens the real private ASGI app in an in-process HTTP test client with a disposable data root. It verifies upload and publication, document filtering, page 2 evidence, comparison, extractive summary, structured cell arithmetic, a known missing-evidence case, workspace isolation, SSE status and final answer, operator stage counters, restart persistence and deletion. It enables the local layout-aware parser for table extraction. Console assertions signal failures.

## Walk through the browser

Create a separate Streamlit environment on Linux x86-64. Streamlit uses a Pillow pin that differs from the private API lock. Keep the model environment variables from the README after switching environments. Use synthetic or trusted inputs and keep the UI on loopback. [UI advisory audit](../evaluation/reports/phase6/ui-security-review.json)

```bash
python3.12 -m venv .phase1/ui
source .phase1/ui/bin/activate
python -m pip install -r requirements-ui.txt
python -m evaluation.phase6.demo --samples .phase1/6/sample
RAG_PDF=auto python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8616 --server.headless true --browser.gatherUsageStats false
```

On the prepared Windows workstation, use the existing compatible UI environment. Set `$env:RAG_PDF = "auto"` on a separate line before launching Streamlit. Open `http://127.0.0.1:8616`.

1. Upload `Atlas results.pdf` and `Vega results.pdf` from `.phase1/6/sample`. Choose **Build index** and wait for **Index ready**.
2. Ask **What accuracy did Atlas report?** Expand **Supporting passages** and check the report and page number.
3. Select **Compare**, keep both documents selected and ask **What accuracy did Atlas and Vega report?**
4. Choose **Summarize** and submit **summary** for cited lead sentences. Choose **Ask** and submit **difference Accuracy for Atlas vs Vega** for the structured result of seven percentage points.
5. Ask **What revenue did Atlas report?** The fixture has no revenue evidence. It should abstain on this example. The default guard still falsely accepted 166 of 300 public negatives in a separate study. [Reliability data](../evaluation/reports/phase5b/answerability.json)
6. Use **Clear conversation** to remove displayed turns. Upload and build a new collection to change the active set. Durable deletion, workspace management and operator telemetry are demonstrated by the API script.

The optional browser harness uses a disposable Chromium session with remote debugging bound to local port 9316 and the Streamlit page open at the exact URL above. Run `node evaluation/phase6/browser.mjs` with Node 22 from the project root. It drives generated fixture files, sends chat input using keyboard events and saves screenshots under `docs/screenshots`. Use a separate browser profile and close it when finished.

## Explain the project in two minutes

The PDF index stores page evidence separately from search scores. A query retrieves candidates using CPU MiniLM vectors and BM25S. Reciprocal rank fusion combines their rankings before a bounded cross-encoder reranks the result. The answer path checks source identity, verbatim text, conflicts and explicit premise mismatches. A single owner publishes immutable generations, so an answer uses a consistent snapshot while a new job runs.

The [dashboard](phase6-benchmarks.html) distinguishes serial retrieval, exact-cache hits, concurrent closed-loop requests and paced multi-workspace traffic. Benchmarks quantify ranking, answerability and operational behaviour with known limits. Public release remains blocked by missing-evidence errors and unresolved dependency advisories. [Architecture](ARCHITECTURE.md) · [Engineering report](FINAL_ENGINEERING_REPORT.md)
