const state = {
  documentId: null,
  draftId: null,
  latestEvidence: [],
};

const $ = (id) => document.getElementById(id);

function toast(message) {
  const node = $("toast");
  node.textContent = message;
  node.classList.add("visible");
  window.setTimeout(() => node.classList.remove("visible"), 2400);
}

function setBusy(button, busy, label) {
  if (!button) return;
  button.disabled = busy;
  if (busy) {
    if (!button.dataset.originalHtml) {
      button.dataset.originalHtml = button.innerHTML;
    }
    button.innerHTML = `<i data-lucide="loader-2"></i>${label}`;
  } else if (button.dataset.originalHtml) {
    button.innerHTML = button.dataset.originalHtml;
    delete button.dataset.originalHtml;
  }
  if (window.lucide) window.lucide.createIcons();
}

function setStatus(id, ok, text) {
  const node = $(id);
  node.textContent = text;
  node.classList.remove("ok", "warn", "bad");
  node.classList.add(ok === true ? "ok" : ok === "warn" ? "warn" : "bad");
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function shortText(value, limit = 220) {
  const text = String(value ?? "").replace(/\s+/g, " ").trim();
  return text.length > limit ? `${text.slice(0, limit - 3).trim()}...` : text;
}

async function jsonFetch(url, options = {}) {
  const response = await fetch(url, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || `Request failed: ${response.status}`);
  }
  return payload;
}

async function loadDiagnostics() {
  const [llm, qdrant, ocr, preferences] = await Promise.allSettled([
    jsonFetch("/debug/llm"),
    jsonFetch("/debug/qdrant"),
    jsonFetch("/debug/ocr-languages"),
    jsonFetch("/edit-learning/preferences"),
  ]);

  if (llm.status === "fulfilled") {
    const modelReady = llm.value.configured_model_available;
    setStatus("ollamaStatus", llm.value.ok && modelReady, modelReady ? "ready" : "model?");
  } else {
    setStatus("ollamaStatus", false, "offline");
  }

  if (qdrant.status === "fulfilled") {
    setStatus("qdrantStatus", qdrant.value.ok, qdrant.value.ok ? "ready" : "offline");
  } else {
    setStatus("qdrantStatus", false, "offline");
  }

  if (ocr.status === "fulfilled") {
    const missing = ocr.value.missing_configured_languages || [];
    setStatus("ocrStatus", missing.length ? "warn" : true, missing.length ? "partial" : "ready");
  } else {
    setStatus("ocrStatus", "warn", "unknown");
  }

  if (preferences.status === "fulfilled") {
    renderPreferences(preferences.value.global_preferences || []);
  }
}

function renderExtraction(result) {
  state.documentId = result.document_id;
  $("documentBadge").textContent = result.document_id;

  const summary = result.processing_summary || {};
  $("extractionSummary").className = "metric-grid";
  $("extractionSummary").innerHTML = `
    <div class="metric"><span>Pages</span><strong>${summary.total_pages ?? 0}</strong></div>
    <div class="metric"><span>Native text</span><strong>${summary.native_text_pages ?? 0}</strong></div>
    <div class="metric"><span>OCR pages</span><strong>${summary.ocr_pages ?? 0}</strong></div>
    <div class="metric"><span>Indexed chunks</span><strong>${result.retrieval_indexing?.chunks_created ?? 0}</strong></div>
  `;

  const structured = result.structured_data || {};
  const groups = [
    ["document_types", "Document type"],
    ["parties", "Parties"],
    ["dates", "Dates"],
    ["money_amounts", "Money"],
    ["addresses", "Addresses"],
    ["obligations", "Obligations"],
  ];

  $("structuredFields").innerHTML = groups
    .map(([key, label]) => {
      const values = structured[key] || [];
      if (!values.length) return "";
      return `
        <div class="field-group">
          <h4>${label}</h4>
          ${values
            .slice(0, 8)
            .map((item) => renderFieldCard(item))
            .join("")}
        </div>
      `;
    })
    .join("");
}

function renderFieldCard(item) {
  const source = item.source || {};
  const quote = source.quote || "No source quote captured.";
  const page = source.page_number ? `page ${source.page_number}` : "page unknown";
  const confidence = Number(item.confidence ?? source.confidence ?? 0);
  return `
    <article class="field-card">
      <div class="field-card-top">
        <strong>${escapeHtml(item.value)}</strong>
        <span>${escapeHtml(page)} · ${Number.isFinite(confidence) ? Math.round(confidence * 100) : 0}%</span>
      </div>
      <p>${escapeHtml(shortText(quote))}</p>
    </article>
  `;
}

function renderEvidence(evidence) {
  state.latestEvidence = evidence;
  $("evidenceBadge").textContent = `${evidence.length} passages`;
  if (!evidence.length) {
    $("evidenceList").className = "empty-state";
    $("evidenceList").textContent = "No matching evidence.";
    return;
  }

  $("evidenceList").className = "";
  $("evidenceList").innerHTML = evidence
    .map(
      (item) => `
        <div class="evidence-row">
          <div class="evidence-meta">
            <strong>${escapeHtml(item.evidence_id)}</strong>
            <span>${escapeHtml(item.filename)}</span>
            <span>page ${item.page_number}</span>
            <span>score ${Number(item.score).toFixed(3)}</span>
          </div>
          <p>${escapeHtml(item.text).slice(0, 620)}</p>
        </div>
      `,
    )
    .join("");
}

function renderDraft(result) {
  state.draftId = result.draft_id;
  $("draftBadge").textContent = result.draft_id;
  $("draftEditor").value = result.draft_markdown;
  renderEvidence(result.evidence || []);

  const audit = result.citation_audit || {};
  $("citationAudit").textContent =
    `Citations: ${audit.citation_count ?? 0} | cited evidence: ${(audit.cited_evidence_ids || []).join(", ") || "none"} | unknown: ${(audit.unknown_citations || []).join(", ") || "none"}`;
}

function renderLearning(result) {
  $("learningResult").className = "";
  $("learningResult").innerHTML = (result.learned_patterns || [])
    .map(
      (pattern) => `
        <div class="pattern-row">
          <strong>${escapeHtml(pattern.category)} · ${Number(pattern.confidence).toFixed(2)}</strong>
          <p>${escapeHtml(pattern.rule)}</p>
        </div>
      `,
    )
    .join("");
  loadDiagnostics();
}

function renderPreferences(preferences) {
  $("preferenceCount").textContent = preferences.length;
  $("preferenceList").innerHTML = preferences
    .map(
      (item) => `
        <div class="preference-row">
          <strong>${escapeHtml(item.category)} · global · seen ${item.times_observed}</strong>
          <p>${escapeHtml(item.rule)}</p>
        </div>
      `,
    )
    .join("");
}

async function handleUpload(event) {
  event.preventDefault();
  const file = $("fileInput").files[0];
  if (!file) {
    toast("Choose a file first.");
    return;
  }

  const button = event.submitter;
  setBusy(button, true, "Extracting");
  const form = new FormData();
  form.append("file", file);

  try {
    const result = await jsonFetch("/documents/extract", {
      method: "POST",
      body: form,
    });
    renderExtraction(result);
    toast("Extraction complete. Drafting now.");
    setBusy(button, true, "Drafting");
    await generateDraft(button);
  } catch (error) {
    toast(error.message);
  } finally {
    setBusy(button, false);
  }
}

async function generateDraft(button) {
  if (!state.documentId) {
    toast("Extract a document first.");
    return;
  }

  setBusy(button, true, "Drafting");
  try {
    const result = await jsonFetch("/drafts/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: $("queryInput").value,
        document_id: state.documentId,
        draft_type: $("draftType").value,
        language: $("languageMode").value,
        top_k: 8,
        use_learning: true,
      }),
    });
    renderDraft(result);
    toast("Draft generated.");
  } catch (error) {
    toast(error.message);
  } finally {
    setBusy(button, false);
  }
}

async function handleRegenerate() {
  await generateDraft($("regenerateButton"));
}

async function handleLearn() {
  if (!state.draftId) {
    toast("Generate a draft first.");
    return;
  }

  const button = $("learnButton");
  setBusy(button, true, "Learning");
  try {
    const result = await jsonFetch(`/drafts/${state.draftId}/edit`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        edited_text: $("draftEditor").value,
        draft_type: $("draftType").value,
      }),
    });
    renderLearning(result);
    toast("Preferences updated.");
  } catch (error) {
    toast(error.message);
  } finally {
    setBusy(button, false);
  }
}

function wireUi() {
  $("uploadForm").addEventListener("submit", handleUpload);
  $("regenerateButton").addEventListener("click", handleRegenerate);
  $("learnButton").addEventListener("click", handleLearn);
  $("refreshButton").addEventListener("click", loadDiagnostics);
  $("copyButton").addEventListener("click", async () => {
    await navigator.clipboard.writeText($("draftEditor").value);
    toast("Copied.");
  });
  $("fileInput").addEventListener("change", () => {
    const file = $("fileInput").files[0];
    $("fileLabel").textContent = file ? file.name : "Choose file / ফাইল";
  });
  if (window.lucide) window.lucide.createIcons();
}

window.addEventListener("DOMContentLoaded", () => {
  wireUi();
  loadDiagnostics();
});
