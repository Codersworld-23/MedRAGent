const strategySelect = document.getElementById("strategySelect");
const highSafetyBox = document.getElementById("highSafety");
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
const queryHistory = [];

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
      ${escapeHtml(strategy)}${result.high_safety ? " · high-safety" : ""} · ${result.latency_ms ?? "-"} ms
    </div>
    <div style="font-size:0.9rem;line-height:1.5;">${escapeHtml(result.answer || "")}</div>
    <div class="msg-meta">
      <span class="badge ${badgeClass}">${escapeHtml(status)}</span>
      ${booksHtml}
    </div>
    ${result.abstention_reason ? `<div style="margin-top:6px;font-size:0.76rem;color:#7f1d1d;">Abstention: ${escapeHtml(result.abstention_reason)}</div>` : ""}
    ${result.verification && result.verification.dropped.length ? `<div style="margin-top:6px;font-size:0.74rem;color:var(--text-muted);">Fact-check removed ${result.verification.dropped.length} unsupported sentence(s).</div>` : ""}
    ${/\w/.test(result.limitations || "") ? `<div style="margin-top:6px;font-size:0.74rem;color:var(--text-muted);">${escapeHtml(result.limitations)}</div>` : ""}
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

  const strategy = strategySelect.value;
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
      body: JSON.stringify({ question, strategy, high_safety: highSafetyBox.checked }),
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
          const errMsg = document.createElement("div");
          errMsg.className = "msg-card";
          errMsg.style.color = "#7f1d1d";
          errMsg.textContent = `Error: ${payload.message}`;
          chatFeed.appendChild(errMsg);
          latencyBadge.textContent = "Error";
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
