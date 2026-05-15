from app.drafting.generator import audit_citations
from app.edit_learning.pattern_extractor import fallback_patterns
from app.edit_learning.prompt_adapter import get_prompt_preferences
from app.edit_learning.schemas import StoredPreference
from app.retrieval.chunker import build_chunks_from_extraction, detect_language_hint
from app.retrieval.schemas import RetrievedEvidence


def test_bilingual_language_hint_detects_bangla():
    assert detect_language_hint("বাংলা নোট এবং English text") == "mixed"


def test_chunker_preserves_page_metadata():
    extraction = {
        "document_id": "doc_test",
        "filename": "sample.txt",
        "pages": [
            {
                "page_number": 1,
                "text": "Tenant: A\nLandlord: B\nRent is USD $1,000.00.",
                "extraction_method": "txt_text",
                "confidence": 1.0,
                "quality_flags": [],
            }
        ],
    }
    chunks = build_chunks_from_extraction(extraction)
    assert chunks[0].document_id == "doc_test"
    assert chunks[0].page_number == 1
    assert "Rent" in chunks[0].text


def test_edit_learning_fallback_extracts_reusable_caution_rule():
    original = "The tenant breached the lease."
    edited = "The documents suggest a possible non-payment issue, but do not establish a final legal conclusion."
    patterns = fallback_patterns(original, edited, "case_fact_summary")
    assert any(pattern.category == "legal_caution" for pattern in patterns)


def test_citation_audit_flags_unknown_citations():
    evidence = [
        RetrievedEvidence(
            evidence_id="E1",
            chunk_id="c1",
            document_id="doc",
            filename="sample.txt",
            page_number=1,
            text="Rent is due.",
            score=0.9,
            extraction_method="txt_text",
            page_confidence=1.0,
            quality_flags=[],
        )
    ]
    audit = audit_citations("Rent is due [E1]. Unknown point [E3].", evidence)
    assert audit.cited_evidence_ids == ["E1"]
    assert audit.unknown_citations == ["E3"]


def test_learned_preferences_are_reused_across_documents(monkeypatch):
    learned_from_doc_a = StoredPreference(
        id="pref_test",
        scope="global",
        category="legal_caution",
        rule="Prefer cautious language and open questions before legal conclusions.",
        confidence=0.91,
        times_observed=1,
        first_seen="2026-05-15T00:00:00+00:00",
        last_seen="2026-05-15T00:00:00+00:00",
        applies_to=["case_fact_summary"],
        source_document_ids=["doc_a"],
        examples=[],
    )

    monkeypatch.setattr(
        "app.edit_learning.prompt_adapter.load_preferences",
        lambda: [learned_from_doc_a],
    )

    prompt_block, selected = get_prompt_preferences(
        draft_type="case_fact_summary",
        query="Draft a summary for a new document with evidence and open questions.",
    )

    assert selected[0]["scope"] == "global"
    assert selected[0]["source_document_ids"] == ["doc_a"]
    assert "Prefer cautious language" in prompt_block
