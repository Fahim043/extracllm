# LegalDoc Mentor

Evidence-preserving document understanding, grounded legal-style drafting, and transparent improvement from operator edits.

LegalDoc Mentor is a local-first AI workflow for messy legal-style documents. It extracts text from PDFs, DOCX files, images, and scanned/noisy inputs; indexes source evidence in Qdrant; generates source-cited drafts with a local Ollama model; and learns reusable drafting preferences from operator edits without treating those edits as new source truth.

![LegalDoc Mentor workbench](docs/images/workbench-preview.svg)

## Highlights

- **Messy document processing:** native text extraction plus OCR fallback for scanned PDFs/images.
- **English + Bangla OCR:** Tesseract configured for `eng+ben`.
- **Context-rich structured fields:** dates, amounts, parties, obligations, and document types include page/source quotes.
- **Grounded retrieval:** Qdrant evidence chunks retain document ID, page number, confidence, and quality flags.
- **Local LLM drafting:** Ollama generates first-pass legal-style drafts from retrieved evidence only.
- **Citation audit:** drafts are checked for known, missing, and unknown evidence IDs.
- **Global edit learning:** operator edits become reusable style/structure/grounding preferences for future documents.
- **Reviewer-friendly UI:** one upload runs extraction, retrieval, and draft generation automatically.

## Demo UI

```bash
docker compose up -d qdrant
ollama serve
ollama pull qwen2.5:7b-instruct
uvicorn app.main:app --reload
```

Open:

```text
http://127.0.0.1:8000/app
```

The workbench is designed around the reviewer flow:

1. Upload a document.
2. The system extracts text and structured fields.
3. Evidence is indexed and retrieved.
4. A grounded editable draft appears automatically.
5. The operator edits the draft.
6. The edit-learning layer extracts reusable preferences.
7. Later documents inherit those preferences without inheriting old case facts.

## Architecture

![System architecture](docs/images/system-architecture.svg)

```mermaid
flowchart LR
  A["Messy legal-style input"] --> B["Document processor"]
  B --> C{"Native text usable?"}
  C -- yes --> D["Page text"]
  C -- no --> E["Render page image"]
  E --> F["Image quality assessment"]
  F --> G["OCR enhancement"]
  G --> H["Tesseract OCR eng+ben"]
  H --> D
  D --> I["Structured extraction with source quotes"]
  I --> J["Evidence chunking"]
  J --> K["Qdrant vector store"]
  K --> L["Hybrid retrieval"]
  L --> M["Grounded Ollama draft"]
  M --> N["Citation audit"]
```

## Edit Learning

The assessment asks for a real improvement loop, not a side-by-side diff. This project implements a transparent memory layer:

![Edit learning loop](docs/images/edit-learning-loop.svg)

```mermaid
sequenceDiagram
  participant Draft as Original Draft
  participant Human as Operator
  participant Diff as Diff Engine
  participant LLM as Pattern Extractor
  participant Memory as Global Preference Store
  participant Future as Future Draft Prompt

  Draft->>Human: source-cited first pass
  Human->>Diff: edited draft
  Diff->>LLM: original + edited + compact diff
  LLM->>Memory: reusable preference rules
  Memory->>Future: style/structure/caution/grounding guidance
```

The system learns operator drafting preferences, not legal facts.

Example learned preference:

```json
{
  "scope": "global",
  "category": "legal_caution",
  "rule": "Avoid definitive legal conclusions unless directly supported by cited evidence.",
  "applies_to": ["case_fact_summary"]
}
```

This means:

- edits on document A can improve drafts for document B,
- old facts from document A are not copied into document B,
- source evidence remains unchanged,
- learned memory is inspectable in `storage/edit_memory/preferences.json`.

## Bad Quality PDF Handling

The pipeline handles poor inputs with a conservative extraction path:

```mermaid
flowchart TD
  A["PDF page"] --> B["Try native text extraction"]
  B --> C{"Enough usable text?"}
  C -- yes --> D["Use native text with confidence 1.0"]
  C -- no --> E["Render page at OCR-friendly resolution"]
  E --> F["Measure resolution, blur, brightness, contrast"]
  F --> G["Enhance image: upscale, CLAHE, denoise, sharpen, threshold"]
  G --> H["Run Tesseract OCR eng+ben"]
  H --> I{"OCR confidence low?"}
  I -- yes --> J["Flag manual_review_required"]
  I -- no --> K["Ready for retrieval"]
  J --> K
```

For partially illegible scans, the system does not pretend certainty. It adds quality flags and unclear sections so drafts can place weak evidence under **Open Questions**.

## API Surface

| Endpoint | Purpose |
|---|---|
| `POST /documents/extract` | Upload PDF/DOCX/TXT/image, extract text and fields, then index evidence. |
| `POST /retrieval/query` | Retrieve evidence passages for a drafting task. |
| `POST /drafts/generate` | Generate a grounded draft from retrieved evidence. |
| `POST /drafts/{draft_id}/edit` | Capture an operator edit and update global preference memory. |
| `GET /edit-learning/preferences` | Inspect learned global preferences. |
| `GET /debug/llm` | Check local Ollama/model readiness. |
| `GET /debug/qdrant` | Check Qdrant connection and collections. |
| `GET /debug/ocr-languages` | Check OCR language availability. |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
docker compose up -d qdrant
ollama serve
ollama pull qwen2.5:7b-instruct
uvicorn app.main:app --reload
```

Useful environment variables:

```bash
export OLLAMA_MODEL=qwen2.5:7b-instruct
export OLLAMA_BASE_URL=http://127.0.0.1:11434
export QDRANT_URL=http://localhost:6333
export QDRANT_COLLECTION=legal_evidence_chunks
export OCR_LANGUAGES=eng+ben
export ENABLE_LLM_STRUCTURED_EXTRACTION=true
```

Embedding options:

```bash
# Better semantic retrieval
export EMBEDDING_BACKEND=sentence-transformers
export EMBEDDING_MODEL=intfloat/multilingual-e5-base

# Fast deterministic demo fallback
export EMBEDDING_BACKEND=hash
```

## Reviewer Demo

Run the full workflow:

```bash
python run_demo.py
```

The demo uses `samples/sample_lease_notice.txt` and writes artifacts to:

```text
storage/sample_outputs/
```

Generated artifacts:

| File | What it shows |
|---|---|
| `demo_extraction.json` | extracted pages, fields, source refs, quality summary |
| `demo_retrieval.json` | evidence returned for the drafting task |
| `demo_draft_before.md` | draft before edit learning |
| `demo_operator_edit.md` | simulated human edit |
| `demo_edit_learning.json` | extracted reusable edit patterns |
| `demo_draft_after.md` | draft generated after learned preferences |
| `evaluation_results.json` | before/after evaluation metrics |

## Evaluation Snapshot

Latest demo results:

| Metric | Before learning | After learning |
|---|---:|---:|
| Assertive legal phrase count | 1 | 0 |
| Open Questions section | yes | yes |
| Citation coverage | 88.24% | 93.33% |
| Cited non-heading lines | 15 / 17 | 14 / 15 |
| Unknown evidence IDs | 0 | 0 |

See [EVALUATION.md](EVALUATION.md) for the reproducible evaluation notes.

## Assessment Rubric Coverage

| PDF requirement | Implementation |
|---|---|
| Ingest and process messy documents | PDF/DOCX/TXT/images, native extraction, OCR fallback, image enhancement, quality flags |
| Extract usable text and structured fields | page text, parties, dates, amounts, obligations, document types, unclear sections, source quotes |
| Retrieve relevant evidence | Qdrant-backed retrieval with hybrid reranking |
| Inspect evidence support | evidence IDs, page numbers, source text, citation audit |
| Generate grounded draft output | source-cited case summaries, memos, and checklists via local Ollama |
| Avoid unsupported assumptions | prompt rules, citation audit, Open Questions handling |
| Capture operator edits | `POST /drafts/{draft_id}/edit` saves original and edited drafts |
| Learn reusable patterns | local pattern extraction plus deterministic fallback checks |
| Improve future drafts | global preference memory injected into later draft prompts |
| Documentation and evaluation | README, EVALUATION, sample inputs/outputs, tests |

## Project Structure

```text
app/
  document_processing/   OCR, extraction, structured field extraction
  retrieval/             chunking, embeddings, Qdrant, hybrid reranking
  drafting/              grounded draft generation and citation audit
  edit_learning/         diffing, pattern extraction, global preference memory
  llm/                   local Ollama client
  ui/                    reviewer workbench
samples/                 synthetic sample input
storage/sample_outputs/  reproducible demo artifacts
tests/                   focused regression tests
```

## Tests

```bash
python -m pytest -q
```

Current status:

```text
5 passed
```

The tests cover chunk metadata, multilingual detection, citation audit behavior, edit-pattern extraction, and cross-document reuse of global learned preferences.

## Assumptions And Tradeoffs

- This is a first-pass internal workflow, not a legal-advice engine.
- Legal correctness is not evaluated; source support and system design are.
- Operator edits teach drafting preferences, not document facts.
- OCR can flag bad scans for review but cannot recover truly unreadable handwriting.
- Bangla output is intentionally restrained to labels/summaries because local models can drift on long legal translations.
- The `hash` embedding backend is useful for deterministic demos; multilingual sentence-transformers is preferred for richer retrieval.

## Submission Notes

After pushing to GitHub:

1. Invite `github.com/tsensei`.
2. Invite `github.com/abubakarsiddik31`.
3. Email `talha@ideabuilders.studio` with the repo link and a short intro.

Suggested intro:

```text
Hi Talha,

I submitted my AI Engineer take-home assessment here:
https://github.com/Fahim043/extracllm

The project is a local-first legal document workflow with OCR, Qdrant retrieval,
grounded Ollama drafting, and a transparent cross-document edit-learning memory layer.

Best,
Fahim
```
