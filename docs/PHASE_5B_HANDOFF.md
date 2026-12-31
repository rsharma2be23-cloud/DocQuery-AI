# Phase 5B handoff

[Release and benchmark report](PHASE_5B_RELIABILITY_REPORT.md) · [Runtime risk register](PHASE_5B_SECURITY.md) · [Machine-readable evidence](../evaluation/reports/phase5b/) · [Checkpoint](PHASE_5B_CHECKPOINT.md)

## Runtime profiles

|Profile|Configuration and scope|
|---|---|
|Private CPU reference|Use the [README](../README.md#local-cpu-quickstart). MiniLM L6 embeddings, embedded Chroma, BM25S, RRF, MiniLM L2 INT8 reranking and the extractive answer policy.|
|Optional CUDA|Use the pinned L4 checkpoint and isolated Torch environment in the [4Y handoff](PHASE_4Y_HANDOFF.md#reproduction-environment). Set `RAG_RANKER=L4-cuda` before startup. Check `/ready` and verify the active backend from the local reranker before measuring. An initialization error can fall back to L2 INT8 and emit `cuda_fallback`.|
|Optional multi-workspace residency|Set `RAG_LEXICAL_RESIDENCY=multi` for the tested CUDA host profile. Four 10k-passage workspaces completed a 65-second paced run at six offered requests/s. A separate burst still rejected 24 requests. Remove the setting and restart to restore the two-entry cache.|
|Experimental|The trained span reader runs only in the evaluation harness. The local Qwen decoder is a separate benchmark process. Neither is part of the private API answer route.|

Bind to loopback, require workspace bearer tokens, use trusted PDFs and keep host storage and model artifacts private. Run a single owner per data directory. Follow the [5A operator procedures](PHASE_5A_HANDOFF.md#operator-decisions-and-recovery) for telemetry, admission errors, restore and rollback. Stop the owner before copying its complete data volume. Validate answers and evidence IDs on the restored instance before switching. Public release remains blocked by the security findings and answerability results.

## Private PDF walkthrough

Start the service with the README settings. Load the same local `DOCQUERY_TOKENS` in a second shell and point `DOCQUERY_DEMO_PDF` to a trusted PDF whose first few pages contain a known answer.

```bash
token="$(python -c 'import json,os; print(json.loads(os.environ["DOCQUERY_TOKENS"])["demo"])')"
base=http://127.0.0.1:8000
curl --fail "$base/ready"
curl --fail -H "Authorization: Bearer $token" -H 'Content-Type: application/pdf' \
  -H 'X-Filename: demo.pdf' --data-binary "@$DOCQUERY_DEMO_PDF" "$base/v1/documents"
curl --fail -X POST -H "Authorization: Bearer $token" "$base/v1/index"
```

Poll `GET /v1/jobs/<id>` with the same authorization until the index job succeeds. Submit a JSON body such as `{"query":"What accuracy did Atlas report?"}` to `POST /v1/answer`, using a question appropriate to the uploaded PDF. Check `status`, `source`, page number and evidence ID. Retrieve the passage at `GET /v1/evidence/<id>` and compare it with the PDF. Use `DELETE /v1/documents/<id>`, wait for the deletion job, then confirm the former evidence is unavailable. The automated alternative is `python -m evaluation.phase5b.container --native`.

## Reproduce the evidence

Use a disposable checkout for benchmark writes. Preserve the published JSON and frozen Phase 4C inputs. Reuse the [prepared CPU environment](PHASE_4Y_HANDOFF.md#reproduction-environment) and cached public assets. Set `RAG_CACHE=off` and leave external providers disabled. Run `python -m evaluation.phase5b.challenge` and `python -m pytest -q tests -ra` in that environment. The security audit needs outbound access to public OSV and PyPI endpoints and transmits package pins only. Run `python -m evaluation.phase5b.audit`.

For the answerability experiment, use the 4Y CUDA overlay, the pinned MiniLM L4 assets, the local checkpoint at `.phase1/5b/span.pt` and the cached SQuAD 2.0 training archive at `.phase1/4c/squad-train.json`. Use `python -m evaluation.phase5b.answerability` to evaluate the saved model. The training command `python -m evaluation.phase5b.span` starts from the pinned model or resumes the local epoch checkpoint. Only use training when the saved model is unavailable or when reproducing training itself. The split manifest prevents accidental dataset drift.

For matched serving, use `RAG_RANKER=L4-cuda`, the existing four-tenant fixture inputs from Phase 4Y and the cached Qwen 1.5B Q4 decoder and executable. Run `python -m evaluation.phase5b.serving default` and `python -m evaluation.phase5b.serving scoped` in independent processes on the same host. The archived intermediate `multi` run used the same harness at `de599e9` before invalidation became generation-scoped. Its command was `python -m evaluation.phase5b.serving multi`. These runs create disposable workspace indexes under ignored `.phase1/5a`.

For native versus container CPU inference use Linux x86-64, Python 3.12, Docker and a free port 8000. Use a disposable Docker host with the fixture names available. Install the API lock, set the same offline and thread environment as the [Regression workflow](../.github/workflows/regression.yml), then run:

```bash
python -m evaluation.phase5b.assets
docker build --tag docquery-ci .
python -m evaluation.phase5b.container
```

The harness creates named containers and volumes for synthetic data. Inspect `real-model.json` for the measured lifecycle. The archival receipt distinguishes the real CPU retrieval model from the original mocked-model smoke test.

## Verified milestone ledger

|Milestone|Pushed commit|GitHub Actions|
|---|---|---|
|Answer reliability| `a57ee8f` | [Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52807854692) |
|Bounded lexical residency| `de599e9` | [Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52808573710) |
|Embedded storage controls and dependency review| `5b8819b` | [Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52808858564) |
|Real-model Docker harness| `a9dc54a` | [Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52809251245) |
|Robustness suite and container evidence| `e02b62d` | [Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52809678767) |
|Generation-scoped cache invalidation| `2982220` | [Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52810190638) |

Find the documentation closeout commit with `git log -1 --format=%H -- docs/PHASE_5B_HANDOFF.md`. Verify the published revision with `git ls-remote origin HEAD refs/heads/main` and open the Regression run for that commit. Both the offline and container jobs must succeed.
