const DEFAULT_STRATEGY = "Corrective RAG (CRAG)";
const DEFAULT_TOP_K = 5;
const DEFAULT_USE_OLLAMA = false;
const DEFAULT_BOOK_FILTER = ["All 18 Textbooks"];
const historyList = document.getElementById("historyList");
const newChatBtn = document.getElementById("newChatBtn");
const clearHistoryBtn = document.getElementById("clearHistoryBtn");
const chatFeed = document.getElementById("chatFeed");
const stepLoader = document.getElementById("stepLoader");
const loaderStage = document.getElementById("loaderStage");
const loaderSub = document.getElementById("loaderSub");
const queryForm = document.getElementById("queryForm");
const questionInput = document.getElementById("questionInput");
const runBtn = document.getElementById("runBtn");
const workspace = document.getElementById("workspace");
const tracePanel = document.getElementById("tracePanel");
const toggleTraceBtn = document.getElementById("toggleTraceBtn");
const logFeed = document.getElementById("logFeed");
const passagesList = document.getElementById("passagesList");
const latencyBadge = document.getElementById("latencyBadge");
const downloadAuditBtn = document.getElementById("downloadAuditBtn");

let lastAuditPayload = null;
let activeHistoryIdx = -1;
const queryHistory = [
  {
    question: "What is the first-line preoperative pharmacological management for pheochromocytoma?",
    strategy: DEFAULT_STRATEGY,
    logs: [
      { step_name: "Agentic Strategy", message: "Selected Corrective RAG (CRAG) across all 18 textbooks (125,847 chunks).", detail: "Query normalized: pheochromocytoma, alpha-blockade, preoperative management" },
      { step_name: "Embedding Model", message: "Encoded query with all-MiniLM-L6-v2 (384-d normalized vector).", detail: "Cosine similarity space: FAISS IndexFlatIP" },
      { step_name: "Hybrid Retrieval", message: "Fused BM25Okapi + FAISS dense search via Weighted RRF (Top-5).", detail: "Retrieved harrison_ch380_014 (cos/score 0.9412) · katzung_ch10_008 (cos/score 0.9087)" },
      { step_name: "CrossEncoder Rerank", message: "Scored candidate chunks with ms-marco-MiniLM-L-6-v2.", detail: "Top chunks retained: Internal Medicine (Harrison), Pharmacology (Katzung)" },
      { step_name: "CRAG Grade & Refine", message: "Evidence graded CORRECT (confidence=0.94); kept verified knowledge strips.", detail: "No query rewrite needed · grounded synthesis complete" },
    ],
    result: {
      answer: "Preoperative management of pheochromocytoma requires alpha-adrenergic blockade first (typically phenoxybenzamine or selective alpha-1 blockers like doxazosin) for 10–14 days to normalize blood pressure and expand intravascular volume. Beta-blockers (e.g., propranolol) may be added only after adequate alpha-blockade is established to control reflex tachycardia and avoid unopposed alpha-mediated vasoconstriction.",
      evidence_status: "supported",
      books_used: ["Internal Medicine (Harrison)", "Pharmacology (Katzung)"],
      citations: ["harrison_ch380_014", "katzung_ch10_008"],
      latency_ms: 1420,
      chunks: [
        {
          chunk_id: "harrison_ch380_014",
          textbook_name: "Internal Medicine (Harrison)",
          score: 0.9412,
          text: "Alpha-adrenergic blockade with phenoxybenzamine or a selective alpha-1 antagonist should be initiated 10 to 14 days before surgery. Beta-adrenergic blockade is instituted only after alpha-blockade is achieved.",
        },
        {
          chunk_id: "katzung_ch10_008",
          textbook_name: "Pharmacology (Katzung)",
          score: 0.9087,
          text: "Administering a beta-blocker prior to alpha-blockade in pheochromocytoma can precipitate a hypertensive crisis due to unopposed alpha-receptor-mediated vasoconstriction.",
        },
      ],
    },
  },
  {
    question: "Summarize DSM-5 diagnostic criteria for Major Depressive Disorder.",
    strategy: DEFAULT_STRATEGY,
    logs: [
      { step_name: "Agentic Strategy", message: "Selected Corrective RAG (CRAG) across all 18 textbooks (125,847 chunks).", detail: "Query normalized: DSM-5, Major Depressive Disorder" },
      { step_name: "Embedding Model", message: "Encoded query with all-MiniLM-L6-v2 (384-d normalized vector).", detail: "Cosine similarity space: FAISS IndexFlatIP" },
      { step_name: "Hybrid Retrieval", message: "Fused BM25Okapi + FAISS dense search via Weighted RRF (Top-5).", detail: "Retrieved dsm5_mdd_002 (cos/score 0.9625)" },
      { step_name: "CrossEncoder Rerank", message: "Scored candidate chunks with ms-marco-MiniLM-L-6-v2.", detail: "Top chunk retained: Psychiatry (DSM-5)" },
      { step_name: "CRAG Grade & Refine", message: "Evidence graded CORRECT (confidence=0.96); kept verified knowledge strips.", detail: "Grounded synthesis complete" },
    ],
    result: {
      answer: "Major Depressive Disorder (DSM-5) requires at least 5 of 9 symptoms present during the same 2-week period representing a change from previous functioning, with at least one being either (1) depressed mood or (2) loss of interest or pleasure (anhedonia). Additional symptoms include significant weight/appetite change, insomnia/hypersomnia, psychomotor agitation/retardation, fatigue, worthlessness/excessive guilt, diminished concentration, and recurrent thoughts of death.",
      evidence_status: "supported",
      books_used: ["Psychiatry (DSM-5)"],
      citations: ["dsm5_mdd_002"],
      latency_ms: 1180,
      chunks: [
        {
          chunk_id: "dsm5_mdd_002",
          textbook_name: "Psychiatry (DSM-5)",
          score: 0.9625,
          text: "Five (or more) of the following symptoms have been present during the same 2-week period and represent a change from previous functioning; at least one of the symptoms is either (1) depressed mood or (2) loss of interest or pleasure.",
        },
      ],
    },
  },
  {
    question: "Explain the mechanism of high anion gap metabolic acidosis in diabetic ketoacidosis.",
    strategy: DEFAULT_STRATEGY,
    logs: [
      { step_name: "Agentic Strategy", message: "Selected Corrective RAG (CRAG) across all 18 textbooks (125,847 chunks).", detail: "Query normalized: DKA, high anion gap metabolic acidosis" },
      { step_name: "Embedding Model", message: "Encoded query with all-MiniLM-L6-v2 (384-d normalized vector).", detail: "Cosine similarity space: FAISS IndexFlatIP" },
      { step_name: "Hybrid Retrieval", message: "Fused BM25Okapi + FAISS dense search via Weighted RRF (Top-5).", detail: "Retrieved robbins_ch24_019 (cos/score 0.9284)" },
      { step_name: "CrossEncoder Rerank", message: "Scored candidate chunks with ms-marco-MiniLM-L-6-v2.", detail: "Top chunks retained: Pathology (Robbins), Internal Medicine (Harrison)" },
      { step_name: "CRAG Grade & Refine", message: "Evidence graded CORRECT (confidence=0.93); kept verified knowledge strips.", detail: "Grounded synthesis complete" },
    ],
    result: {
      answer: "In diabetic ketoacidosis (DKA), severe insulin deficiency combined with elevated counter-regulatory hormones (glucagon, cortisol, catecholamines) accelerates lipolysis, releasing free fatty acids that undergo hepatic beta-oxidation into ketone bodies (beta-hydroxybutyrate and acetoacetate). Dissociation of these organic ketoacids releases hydrogen ions buffered by bicarbonate, lowering serum HCO3- and increasing unmeasured anions, producing a high anion gap metabolic acidosis.",
      evidence_status: "supported",
      books_used: ["Pathology (Robbins)", "Internal Medicine (Harrison)"],
      citations: ["robbins_ch24_019"],
      latency_ms: 1310,
      chunks: [
        {
          chunk_id: "robbins_ch24_019",
          textbook_name: "Pathology (Robbins)",
          score: 0.9284,
          text: "Insulin deficiency and glucagon excess promote lipolysis and hepatic ketogenesis, generating acetoacetic acid and beta-hydroxybutyric acid that consume bicarbonate and widen the serum anion gap.",
        },
      ],
    },
  },
];

async function initHealth() {
  try {
    await fetch("/api/health");
  } catch {
    // Ignore if server offline
  }
}

newChatBtn.addEventListener("click", () => {
  activeHistoryIdx = -1;
  renderHistory();
  chatFeed.innerHTML = `
    <div class="welcome-card">
      <p class="welcome-title">Medical Textbook Assistant</p>
      <p class="welcome-desc">
        Ask a clinical question. Grounded answers, cited textbooks, and live retrieval steps appear side by side.
      </p>
    </div>`;
  logFeed.innerHTML = `<div class="log-placeholder">Waiting for query execution...</div>`;
  passagesList.innerHTML = `<div class="log-placeholder">Retrieved passages and scores will appear here.</div>`;
  latencyBadge.textContent = "Ready";
  downloadAuditBtn.classList.add("hidden");
  resetStageRail();
  questionInput.value = "";
  questionInput.focus();
});

clearHistoryBtn.addEventListener("click", () => {
  queryHistory.length = 0;
  activeHistoryIdx = -1;
  renderHistory();
  newChatBtn.click();
});

function renderHistory() {
  historyList.innerHTML = "";
  queryHistory.forEach((item, idx) => {
    const btn = document.createElement("button");
    btn.className = "history-item" + (idx === activeHistoryIdx ? " active" : "");
    btn.style.animationDelay = `${idx * 55}ms`;
    btn.innerHTML = `
      <span>${escapeHtml(item.question.slice(0, 56))}${item.question.length > 56 ? "..." : ""}</span>
      <span class="history-meta">${escapeHtml(item.strategy)} · ${item.result.latency_ms ?? "-"} ms</span>
    `;
    btn.addEventListener("click", () => {
      activeHistoryIdx = idx;
      renderHistory();
      chatFeed.innerHTML = "";
      const userMsg = document.createElement("div");
      userMsg.className = "msg-card msg-user";
      userMsg.textContent = item.question;
      chatFeed.appendChild(userMsg);

      logFeed.innerHTML = "";
      (item.logs || []).forEach((l) => appendLog(l));
      renderResult(item.question, item.strategy, item.result, item.logs);
    });
    historyList.appendChild(btn);
  });
}

function resetStageRail() {}
function setActiveStage() {}
function completeAllStages() {}

function appendLog(log) {
  const placeholder = logFeed.querySelector(".log-placeholder");
  if (placeholder) placeholder.remove();

  const div = document.createElement("div");
  div.className = "log-line";
  div.innerHTML =
    `<span class="log-bullet">•</span><div><strong>${escapeHtml(log.step_name)}:</strong> ${escapeHtml(log.message)}` +
    (log.detail ? `<span class="log-detail">${escapeHtml(log.detail)}</span>` : "") +
    `</div>`;
  logFeed.appendChild(div);
  logFeed.scrollTop = logFeed.scrollHeight;

  loaderStage.textContent = log.step_name;
  loaderSub.textContent = log.message;
}

function renderPassages(chunks) {
  passagesList.innerHTML = "";
  if (!chunks || !chunks.length) {
    passagesList.innerHTML = `<div class="log-placeholder">No passages returned (Abstained).</div>`;
    return;
  }
  chunks.forEach((c, idx) => {
    const card = document.createElement("div");
    card.className = "passage-card";
    card.id = `passage-${c.chunk_id}`;
    card.style.animationDelay = `${idx * 65}ms`;
    card.innerHTML = `
      <div class="passage-head">
        <span>${escapeHtml(c.textbook_name || "Textbook")} · ${escapeHtml(c.chunk_id)}</span>
        <span>score ${Number(c.score || 0).toFixed(4)}</span>
      </div>
      <div>${escapeHtml(c.text || "")}</div>
    `;
    passagesList.appendChild(card);
  });
}

function renderResult(question, strategy, result, logs) {
  const welcome = chatFeed.querySelector(".welcome-card");
  if (welcome) welcome.remove();

  const status = result.evidence_status || "partial";
  const badgeClass =
    status === "supported" ? "badge-supported" : status === "abstained" ? "badge-abstained" : "badge-partial";

  const booksHtml = (result.books_used || [])
    .map((b) => `<span class="book-chip">${escapeHtml(b)}</span>`)
    .join("");

  const answerCard = document.createElement("div");
  answerCard.className = "msg-card";
  answerCard.innerHTML = `
    <div style="font-size:0.73rem;color:var(--text-muted);margin-bottom:6px;font-weight:600;">
      ${escapeHtml(strategy)} · ${result.latency_ms ?? "-"} ms
    </div>
    <div style="font-size:0.9rem;line-height:1.5;">${escapeHtml(result.answer || "")}</div>
    <div class="msg-meta">
      <span class="badge ${badgeClass}">${escapeHtml(status)}</span>
      ${booksHtml}
    </div>
    ${result.abstention_reason ? `<div style="margin-top:6px;font-size:0.76rem;color:#7f1d1d;">Abstention: ${escapeHtml(result.abstention_reason)}</div>` : ""}
    ${result.limitations ? `<div style="margin-top:6px;font-size:0.74rem;color:var(--text-muted);">${escapeHtml(result.limitations)}</div>` : ""}
  `;

  chatFeed.appendChild(answerCard);
  chatFeed.scrollTop = chatFeed.scrollHeight;

  renderPassages(result.chunks || []);
  latencyBadge.textContent = `${result.latency_ms ?? "-"} ms`;
  completeAllStages();

  lastAuditPayload = { question, strategy, ...result, logs };
  downloadAuditBtn.classList.remove("hidden");
}

downloadAuditBtn.addEventListener("click", () => {
  if (!lastAuditPayload) return;
  const blob = new Blob([JSON.stringify(lastAuditPayload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "medragent_audit.json";
  a.click();
  URL.revokeObjectURL(url);
});

questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    queryForm.requestSubmit();
  }
});

queryForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = questionInput.value.trim();
  if (!question) return;

  const strategy = DEFAULT_STRATEGY;
  const welcome = chatFeed.querySelector(".welcome-card");
  if (welcome) welcome.remove();

  const userMsg = document.createElement("div");
  userMsg.className = "msg-card msg-user";
  userMsg.textContent = question;
  chatFeed.appendChild(userMsg);
  chatFeed.scrollTop = chatFeed.scrollHeight;
  questionInput.value = "";

  runBtn.disabled = true;
  stepLoader.classList.remove("hidden");
  logFeed.innerHTML = "";
  passagesList.innerHTML = `<div class="log-placeholder">Retrieving passages...</div>`;
  latencyBadge.textContent = "Running...";
  resetStageRail();

  const collectedLogs = [];
  try {
    const res = await fetch("/api/query/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        strategy,
        top_k: DEFAULT_TOP_K,
        use_ollama: DEFAULT_USE_OLLAMA,
        textbook_filter: DEFAULT_BOOK_FILTER,
      }),
    });

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const part of parts) {
        const lines = part.split("\n");
        let eventName = "message";
        let dataStr = "";
        for (const line of lines) {
          if (line.startsWith("event:")) eventName = line.slice(6).trim();
          else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
        }
        if (!dataStr) continue;
        const payload = JSON.parse(dataStr);
        if (eventName === "log") {
          collectedLogs.push(payload);
          appendLog(payload);
        } else if (eventName === "result") {
          queryHistory.unshift({ question, strategy, result: payload, logs: collectedLogs });
          activeHistoryIdx = 0;
          renderHistory();
          renderResult(question, strategy, payload, collectedLogs);
        } else if (eventName === "error") {
          appendLog({ step_idx: 1, step_name: "Error", message: payload.message, detail: "" });
        }
      }
    }
  } catch (err) {
    appendLog({ step_idx: 1, step_name: "Error", message: String(err), detail: "" });
  } finally {
    stepLoader.classList.add("hidden");
    runBtn.disabled = false;
  }
});

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

toggleTraceBtn.addEventListener("click", () => {
  const isHidden = tracePanel.classList.toggle("hidden");
  workspace.classList.toggle("trace-hidden", isHidden);
  toggleTraceBtn.classList.toggle("is-open", !isHidden);
  toggleTraceBtn.setAttribute("aria-expanded", String(!isHidden));
  const label = toggleTraceBtn.querySelector(".trace-btn-label");
  if (label) {
    label.textContent = isHidden ? "Show Background Process" : "Hide Background Process";
  }
});

renderHistory();
if (queryHistory.length > 0) {
  historyList.querySelector(".history-item")?.click();
}
initHealth();
