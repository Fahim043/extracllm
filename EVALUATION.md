# Evaluation

## Goal

The assessment asks for a practical evaluation showing document processing, retrieval grounding, draft quality, and improvement from operator edits. This evaluation uses the synthetic sample file at:

```text
samples/sample_lease_notice.txt
```

Run it with:

```bash
python run_demo.py
```

## What The Demo Exercises

1. Extract text and structured fields from the sample legal-style note.
2. Chunk and index the extracted text into Qdrant.
3. Retrieve evidence for a case fact summary task.
4. Generate a grounded bilingual draft with local Ollama.
5. Simulate an operator edit that adds caution and stronger citation behavior.
6. Extract reusable edit preferences.
7. Generate a second draft with learned preferences injected.

## Current Results

From `storage/sample_outputs/evaluation_results.json`:

| Metric | Before learning | After learning |
|---|---:|---:|
| Assertive legal phrase count | 1 | 0 |
| Open Questions section present | yes | yes |
| Citation coverage | 88.24% | 93.33% |
| Cited non-heading lines | 15 / 17 | 14 / 15 |
| Unknown citation IDs | 0 | 0 |

The learned preferences included:

- Use cautious language and open questions instead of definitive legal conclusions.
- Avoid definitive legal conclusions unless directly supported by cited evidence.
- Cite every factual paragraph and key bullet with evidence IDs.

## Grounding Checks

The generated draft is audited for:

- known evidence IDs used in the draft,
- evidence IDs that were retrieved but never cited,
- citations that do not match retrieved evidence,
- total citation count.

The latest post-learning draft cites only known evidence ID `[E1]` and has no unknown citations.

## Edit-Learning Check

The simulated operator edit changes phrasing from stronger default-style assertions toward cautious language:

```text
Before: tenant has defaulted / failed to pay
After: documents suggest a possible non-payment issue; records do not establish a final legal conclusion
```

The system stores this as reusable preference memory rather than treating the operator edit as new source truth.

Preference reuse is cross-document: learned rules are stored in global memory and injected into later drafts for new uploads. The retrieval evidence remains restricted to the current document, so the system learns drafting behavior without carrying old case facts forward.

## Limitations

- The demo sample is intentionally small so it is easy to inspect.
- Legal correctness is not evaluated; support from source evidence is.
- Bangla output is constrained to short summaries because local desktop models can over-translate or drift on long legal text.
- For larger corpora, use the sentence-transformers embedding backend instead of the fast hash backend.
