(() => {
  "use strict";

  const API_BASE = "/api/v1";
  const STORE_KEY = "aoi.chat.ui.v2";
  const MAX_THREADS = 60;
  const MAX_MESSAGES_PER_THREAD = 120;
  const MAX_REPLY_LENGTH = 30000;
  const AFFECT_LABELS = [
    ["wonder", "驚異"],
    ["awe_like", "認知的畏敬"],
    ["determination", "決意"],
    ["relief", "安堵"],
    ["epistemic_humility", "認識上の謙虚さ"],
    ["cognitive_tension", "認知的緊張"],
    ["empathic_resonance", "共感的反応"],
    ["care_motivation", "配慮動機"],
    ["interpersonal_caution", "対人慎重性"]
  ];

  const elements = {
    body: document.body,
    app: document.querySelector(".app"),
    sidebar: document.getElementById("sidebar"),
    scrim: document.getElementById("sidebar-scrim"),
    openSidebar: document.getElementById("open-sidebar"),
    closeSidebar: document.getElementById("close-sidebar"),
    newChatTop: document.getElementById("new-chat-top"),
    newChat: document.getElementById("new-chat"),
    historySearch: document.getElementById("history-search"),
    historyList: document.getElementById("history-list"),
    conversation: document.getElementById("conversation"),
    emptyState: document.getElementById("empty-state"),
    messageList: document.getElementById("message-list"),
    form: document.getElementById("chat-form"),
    input: document.getElementById("message-input"),
    send: document.getElementById("send-button"),
    notice: document.getElementById("composer-notice"),
    connection: document.getElementById("connection-state"),
    connectionLabel: document.getElementById("connection-label"),
    pathosCaption: document.getElementById("pathos-caption"),
    memoryConsentToggle: document.getElementById("memory-consent-toggle"),
    memoryConsentLabel: document.getElementById("memory-consent-label")
  };

  const state = {
    threads: loadThreads(),
    currentId: null,
    busy: false,
    online: false,
    memoryAccessEnabled: false,
    memoryConsentBusy: false
  };

  function makeId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID();
    }
    return "aoi-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 10);
  }

  function loadThreads() {
    try {
      const raw = localStorage.getItem(STORE_KEY) || localStorage.getItem("ego.chat.ui.v1");
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) return [];
      return parsed
        .filter((item) => item && typeof item.id === "string" && Array.isArray(item.messages))
        .slice(0, MAX_THREADS)
        .map((item) => ({
          id: item.id,
          title: typeof item.title === "string" ? item.title.slice(0, 100) : "新しい会話",
          updatedAt: Number.isFinite(item.updatedAt) ? item.updatedAt : Date.now(),
          conversationId: typeof item.conversationId === "string" ? item.conversationId : null,
          messages: item.messages
            .filter((message) => message && ["user", "assistant"].includes(message.role) && typeof message.content === "string")
            .slice(-MAX_MESSAGES_PER_THREAD)
            .map((message) => ({
              id: typeof message.id === "string" ? message.id : makeId(),
              role: message.role,
              content: message.content.slice(0, MAX_REPLY_LENGTH),
              affect: sanitizeAffect(message.affect),
              serverMessageId: typeof message.serverMessageId === "string" ? message.serverMessageId : null,
              feedback: message.feedback === -1 || message.feedback === 1 ? message.feedback : null,
              reasoning: sanitizeReasoning(message.reasoning)
            }))
        }))
        .sort((a, b) => b.updatedAt - a.updatedAt);
    } catch {
      return [];
    }
  }

  function saveThreads() {
    try {
      const compact = state.threads.slice(0, MAX_THREADS).map((thread) => ({
        id: thread.id,
        title: thread.title,
        updatedAt: thread.updatedAt,
        conversationId: thread.conversationId,
        messages: thread.messages.slice(-MAX_MESSAGES_PER_THREAD)
      }));
      localStorage.setItem(STORE_KEY, JSON.stringify(compact));
    } catch {
      showNotice("このブラウザーでは会話履歴を保存できません。現在のタブを閉じると履歴が失われる可能性があります。");
    }
  }

  function sanitizeAffect(affect) {
    if (!affect || typeof affect !== "object") return null;
    const clean = {};
    for (const [key] of AFFECT_LABELS) {
      const value = Number(affect[key]);
      if (Number.isFinite(value)) clean[key] = Math.max(0, Math.min(1, value));
    }
    return Object.keys(clean).length ? clean : null;
  }

  function sanitizeReasoning(value) {
    if (!value || typeof value !== "object") return null;
    const mode = value.mode === "deliberative" ? "deliberative" : value.mode === "direct" ? "direct" : null;
    if (!mode) return null;
    return {
      mode,
      complexityScore: Number.isInteger(value.complexity_score) ? Math.max(0, Math.min(10, value.complexity_score)) : 0,
      inferencePasses: Number.isInteger(value.inference_passes) ? Math.max(1, Math.min(12, value.inference_passes)) : 1,
      planValid: value.plan_valid === true,
      parallelAnalysis: value.parallel_analysis === true,
      analysisTracks: Number.isInteger(value.analysis_tracks) ? Math.max(0, Math.min(3, value.analysis_tracks)) : 0,
      reviewRounds: Number.isInteger(value.review_rounds) ? Math.max(0, Math.min(2, value.review_rounds)) : 0,
      reviewPerformed: value.review_performed === true,
      reviewValid: value.review_valid === true,
      revisionRounds: Number.isInteger(value.revision_rounds) ? Math.max(0, Math.min(2, value.revision_rounds)) : 0,
      revisionApplied: value.revision_applied === true,
      reviewStatus: typeof value.review_status === "string" ? value.review_status.slice(0, 40) : "unknown"
    };
  }

  function currentThread() {
    return state.threads.find((thread) => thread.id === state.currentId) || null;
  }

  function createThread() {
    const thread = {
      id: makeId(),
      conversationId: null,
      title: "新しい会話",
      updatedAt: Date.now(),
      messages: []
    };
    state.threads.unshift(thread);
    state.currentId = thread.id;
    saveThreads();
    render();
    closeSidebar();
    elements.input.focus();
    return thread;
  }

  function updateConnection(mode, label) {
    elements.connection.dataset.state = mode;
    elements.connectionLabel.textContent = label;
    state.online = mode === "online";
    elements.pathosCaption.textContent = mode === "online" ? "接続済み" : mode === "busy" ? "" : "待機中";
  }

  function showNotice(message) {
    elements.notice.textContent = message;
    elements.notice.hidden = !message;
  }

  function clearNotice() {
    elements.notice.textContent = "";
    elements.notice.hidden = true;
  }

  function isMobileLayout() {
    return window.matchMedia("(max-width: 640px)").matches;
  }

  function openSidebar() {
    if (isMobileLayout()) elements.body.classList.add("sidebar-open");
    else elements.app.classList.remove("sidebar-collapsed");
    elements.openSidebar.setAttribute("aria-expanded", "true");
  }

  function closeSidebar() {
    if (isMobileLayout()) elements.body.classList.remove("sidebar-open");
    else elements.app.classList.add("sidebar-collapsed");
    elements.openSidebar.setAttribute("aria-expanded", "false");
  }

  function setBusy(busy) {
    state.busy = busy;
    renderThinkingIndicator(busy);
    elements.input.disabled = busy;
    elements.send.disabled = busy || !elements.input.value.trim();
    if (busy) updateConnection("busy", "推論・レビュー中");
    else if (state.online) updateConnection("online", "Core 接続済み");
    else updateConnection("offline", "Core 未接続");
  }

  function renderThinkingIndicator(visible) {
    const existing = elements.messageList.querySelector(".thinking-row");
    if (!visible) {
      if (existing) existing.remove();
      return;
    }
    if (existing) return;
    elements.emptyState.hidden = true;
    elements.messageList.hidden = false;
    const row = document.createElement("div");
    row.className = "thinking-row";
    row.setAttribute("role", "status");
    row.setAttribute("aria-label", "AOIが応答を生成しています");
    const orb = document.createElement("span");
    orb.className = "thinking-dot";
    orb.setAttribute("aria-hidden", "true");
    row.append(orb);
    elements.messageList.append(row);
    requestAnimationFrame(() => { elements.conversation.scrollTop = elements.conversation.scrollHeight; });
  }

  function renderHistory() {
    const query = elements.historySearch ? elements.historySearch.value.trim().toLocaleLowerCase("ja") : "";
    elements.historyList.replaceChildren();
    const visible = state.threads
      .filter((thread) => !query || thread.title.toLocaleLowerCase("ja").includes(query))
      .sort((a, b) => b.updatedAt - a.updatedAt);

    if (!visible.length) {
      const empty = document.createElement("div");
      empty.className = "history-empty";
      empty.textContent = query ? "一致する会話はありません。" : "会話履歴はまだありません。";
      elements.historyList.append(empty);
      return;
    }

    for (const thread of visible) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "history-item";
      button.setAttribute("aria-current", thread.id === state.currentId ? "page" : "false");
      const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      icon.setAttribute("viewBox", "0 0 24 24");
      icon.setAttribute("aria-hidden", "true");
      const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("d", "M8 10h8M8 14h5M5 5.5A2.5 2.5 0 0 1 7.5 3h9A2.5 2.5 0 0 1 19 5.5v10a2.5 2.5 0 0 1-2.5 2.5H10l-5 3v-3.8A2.5 2.5 0 0 1 5 15.5z");
      icon.append(path);
      const title = document.createElement("span");
      title.textContent = thread.title;
      button.append(icon, title);
      button.addEventListener("click", () => {
        state.currentId = thread.id;
        render();
        closeSidebar();
      });
      elements.historyList.append(button);
    }
  }

  function createMessage(role, content, affect, message, conversationId) {
    const row = document.createElement("article");
    row.className = "message-row";
    row.dataset.role = role;

    const avatar = document.createElement("div");
    avatar.className = "message-avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = role === "assistant" ? "A" : "U";

    const body = document.createElement("div");
    body.className = "message-content";
    const speaker = document.createElement("div");
    speaker.className = "message-speaker";
    speaker.textContent = role === "assistant" ? "AOI" : "あなた";
    const text = document.createElement("div");
    text.className = "message-text";
    if (window.AOI && typeof window.AOI.renderMarkdown === "function" && role === "assistant") window.AOI.renderMarkdown(text, content);
    else text.textContent = content;
    body.append(speaker, text);

    const cleanAffect = sanitizeAffect(affect);
    const reasoning = role === "assistant" ? sanitizeReasoning(message.reasoning) : null;
    if (reasoning) {
      const strip = document.createElement("div");
      strip.className = "reasoning-strip";
      const labels = reasoning.mode === "deliberative"
        ? ["多段階推論", "モデル推論パス " + reasoning.inferencePasses + "回"]
        : ["直接推論"];
      if (reasoning.planValid) labels.push("タスク計画");
      if (reasoning.parallelAnalysis) labels.push("並列分析 " + reasoning.analysisTracks + "/3系統");
      if (reasoning.reviewRounds > 0) labels.push("反証監査 " + reasoning.reviewRounds + "回");
      if (reasoning.reviewPerformed && !reasoning.reviewValid) labels.push("監査形式不正");
      else if (reasoning.reviewStatus === "unavailable" || reasoning.reviewStatus === "unavailable_after_revision") labels.push("監査未完了");
      if (reasoning.revisionApplied) labels.push("修正 " + reasoning.revisionRounds + "回");
      if (reasoning.reviewStatus === "revision_limit_reached") labels.push("修正上限到達");
      for (const label of labels) {
        const chip = document.createElement("span");
        chip.className = "reasoning-chip";
        chip.textContent = label;
        strip.append(chip);
      }
      body.append(strip);
    }
    if (role === "assistant" && cleanAffect) {
      const strip = document.createElement("div");
      strip.className = "affect-strip";
      for (const [key, label] of AFFECT_LABELS) {
        if (typeof cleanAffect[key] !== "number") continue;
        const chip = document.createElement("span");
        chip.className = "affect-chip";
        const name = document.createElement("strong");
        name.textContent = label;
        const value = document.createTextNode(" " + cleanAffect[key].toFixed(2));
        chip.append(name, value);
        strip.append(chip);
      }
      if (strip.childElementCount) body.append(strip);
    }

    if (role === "assistant") {
      const copyBar = document.createElement("div");
      copyBar.className = "answer-actions";
      const copyButton = document.createElement("button");
      copyButton.type = "button";
      copyButton.className = "feedback-button copy-answer";
      copyButton.textContent = "コピー";
      copyButton.setAttribute("aria-label", "回答をコピー");
      copyButton.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(content);
          copyButton.textContent = "コピーしました";
          window.setTimeout(() => { copyButton.textContent = "コピー"; }, 1600);
        } catch {
          copyButton.textContent = "コピーできません";
          window.setTimeout(() => { copyButton.textContent = "コピー"; }, 1600);
        }
      });
      copyBar.append(copyButton);
      body.append(copyBar);
    }

    if (role === "assistant" && message.serverMessageId && conversationId) {
      const actions = document.createElement("div");
      actions.className = "feedback-actions";
      const prompt = document.createElement("span");
      prompt.className = "feedback-prompt";
      prompt.textContent = message.feedback === null ? "この回答は役に立ちましたか？" : "評価を記録しました";
      const positive = document.createElement("button");
      positive.type = "button";
      positive.className = "feedback-button";
      positive.textContent = "役に立った";
      positive.disabled = message.feedback !== null;
      positive.setAttribute("aria-label", "この回答は役に立った");
      positive.addEventListener("click", () => void sendFeedback(message.serverMessageId, 1));
      const negative = document.createElement("button");
      negative.type = "button";
      negative.className = "feedback-button";
      negative.textContent = "改善が必要";
      negative.disabled = message.feedback !== null;
      negative.setAttribute("aria-label", "この回答には改善が必要");
      negative.addEventListener("click", () => void sendFeedback(message.serverMessageId, -1));
      if (message.feedback === 1) positive.setAttribute("aria-pressed", "true");
      if (message.feedback === -1) negative.setAttribute("aria-pressed", "true");
      actions.append(prompt, positive, negative);
      body.append(actions);
    }

    row.append(avatar, body);
    return row;
  }

  function renderMessages() {
    const thread = currentThread();
    const hasMessages = Boolean(thread && thread.messages.length);
    elements.emptyState.hidden = hasMessages;
    elements.messageList.hidden = !hasMessages;
    elements.messageList.replaceChildren();
    if (!hasMessages) return;

    for (const message of thread.messages) {
      elements.messageList.append(createMessage(message.role, message.content, message.affect, message, thread.conversationId));
    }
    if (state.busy) renderThinkingIndicator(true);
    requestAnimationFrame(() => {
      elements.conversation.scrollTop = elements.conversation.scrollHeight;
    });
  }

  function render() {
    renderHistory();
    renderMessages();
  }

  function addMessage(role, content, affect = null, serverMessageId = null, targetThread = null, reasoning = null) {
    const thread = targetThread || currentThread() || createThread();
    const message = {
      id: makeId(),
      role,
      content: String(content).slice(0, MAX_REPLY_LENGTH),
      affect: sanitizeAffect(affect),
      serverMessageId: typeof serverMessageId === "string" ? serverMessageId : null,
      feedback: null,
      reasoning: sanitizeReasoning(reasoning)
    };
    thread.messages.push(message);
    thread.messages = thread.messages.slice(-MAX_MESSAGES_PER_THREAD);
    thread.updatedAt = Date.now();
    if (role === "user" && thread.title === "新しい会話") {
      thread.title = content.trim().replace(/\s+/g, " ").slice(0, 38) || "新しい会話";
    }
    state.threads.sort((a, b) => b.updatedAt - a.updatedAt);
    saveThreads();
    render();
    return message;
  }

  async function sendFeedback(messageId, rating) {
    const thread = currentThread();
    if (!thread || !thread.conversationId || state.busy) return;
    const message = thread.messages.find((item) => item.serverMessageId === messageId);
    if (!message || message.feedback !== null) return;

    try {
      const response = await fetch(API_BASE + "/feedback", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Accept": "application/json"
        },
        body: JSON.stringify({
          conversation_id: thread.conversationId,
          message_id: messageId,
          rating
        })
      });
      const payload = await response.json().catch(() => null);
      if (!response.ok) {
        throw new Error(payload && typeof payload.error === "string" ? payload.error : "評価を記録できませんでした。");
      }
      message.feedback = rating;
      saveThreads();
      renderMessages();
      clearNotice();
    } catch (error) {
      showNotice(error instanceof Error ? error.message : "評価を記録できませんでした。");
    }
  }

  function renderMemoryConsent(enabled) {
    state.memoryAccessEnabled = enabled === true;
    if (!elements.memoryConsentToggle || !elements.memoryConsentLabel) return;
    elements.memoryConsentToggle.dataset.enabled = String(state.memoryAccessEnabled);
    elements.memoryConsentToggle.setAttribute("aria-pressed", String(state.memoryAccessEnabled));
    elements.memoryConsentLabel.textContent = state.memoryAccessEnabled
      ? "長期記憶: オン"
      : "長期記憶: オフ";
    elements.memoryConsentToggle.title = state.memoryAccessEnabled
      ? "長期記憶の保存と参照を許可しています。この許可は最大8時間で失効し、いつでも停止できます。"
      : "長期記憶は停止中です。既存の記憶も許可を再有効化するまで参照しません。";
  }

  async function toggleMemoryConsent() {
    if (state.memoryConsentBusy || !elements.memoryConsentToggle) return;
    const enable = !state.memoryAccessEnabled;
    if (enable && !window.confirm(
      "長期記憶を有効にしますか？\n\n有効にすると、AOIは明示された内容をこの端末のローカル記憶へ保存し、後の会話で参照します。許可は最大8時間で失効し、いつでも停止できます。"
    )) return;

    state.memoryConsentBusy = true;
    elements.memoryConsentToggle.disabled = true;
    try {
      let challengeId = null;
      if (enable) {
        const challengeResponse = await fetch(API_BASE + "/memory/consent/challenge", {
          method: "POST",
          headers: { "Accept": "application/json" },
          cache: "no-store"
        });
        const challenge = await challengeResponse.json().catch(() => null);
        if (!challengeResponse.ok || !challenge || typeof challenge.challenge_id !== "string") {
          throw new Error(challenge && typeof challenge.error === "string"
            ? challenge.error
            : "記憶アクセスの確認を開始できませんでした。");
        }
        challengeId = challenge.challenge_id;
      }

      const response = await fetch(API_BASE + "/memory/consent", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Accept": "application/json"
        },
        body: JSON.stringify({ enabled: enable, challenge_id: challengeId })
      });
      const payload = await response.json().catch(() => null);
      if (!response.ok || !payload || payload.enabled !== enable) {
        throw new Error(payload && typeof payload.error === "string"
          ? payload.error
          : "長期記憶の許可状態を更新できませんでした。");
      }
      renderMemoryConsent(payload.enabled);
      showNotice(enable
        ? "長期記憶を有効にしました。許可はこのサーバー起動中の最大8時間有効です。"
        : "長期記憶を停止しました。以後は既存の個人記憶を参照せず、新しい内容も保存しません。");
    } catch (error) {
      showNotice(error instanceof Error ? error.message : "長期記憶の許可状態を更新できませんでした。");
    } finally {
      state.memoryConsentBusy = false;
      elements.memoryConsentToggle.disabled = false;
    }
  }

  async function checkHealth() {
    try {
      const response = await fetch(API_BASE + "/health", {
        method: "GET",
        headers: { "Accept": "application/json" },
        cache: "no-store"
      });
      if (!response.ok) throw new Error("health endpoint unavailable");
      const data = await response.json();
      if (!data || data.status !== "ok") throw new Error("core not ready");
      renderMemoryConsent(data.memory_access_enabled === true);
      if (data.inference_ready === false) {
        updateConnection("offline", "AOI独自LLM未準備");
        return false;
      }
      updateConnection("online", "AOI 接続済み");
      return true;
    } catch {
      updateConnection("offline", "Core 未接続");
      return false;
    }
  }

  async function sendMessage(rawText) {
    const content = rawText.trim();
    if (!content || state.busy) return;
    clearNotice();

    let thread = currentThread();
    if (!thread) thread = createThread();

    addMessage("user", content);
    elements.input.value = "";
    resizeInput();
    setBusy(true);

    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 660000);

    try {
      const response = await fetch(API_BASE + "/chat", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Accept": "application/json"
        },
        body: JSON.stringify({
          conversation_id: thread.conversationId,
          message: content
        }),
        signal: controller.signal
      });
      const payload = await response.json().catch(() => null);
      if (!response.ok) {
        const reason = payload && typeof payload.error === "string" ? payload.error : "HTTP " + response.status;
        throw new Error(reason);
      }
      if (!payload || typeof payload.reply !== "string" || !payload.reply.trim()) {
        throw new Error("Core response did not contain a valid reply.");
      }
      if (payload.reply.length > MAX_REPLY_LENGTH) {
        throw new Error("Core response exceeded the client message limit.");
      }

      const destination = state.threads.find((item) => item.id === thread.id);
      if (!destination) {
        throw new Error("The destination conversation no longer exists.");
      }
      if (typeof payload.conversation_id === "string") {
        destination.conversationId = payload.conversation_id;
      }
      addMessage("assistant", payload.reply, payload.affect, payload.message_id, destination, payload.reasoning);
      updateConnection("online", "AOI 接続済み");
      clearNotice();
    } catch (error) {
      const message = error && error.name === "AbortError"
        ? "AOIへの接続がタイムアウトしました。"
        : error instanceof Error && error.message
          ? error.message
          : "AOIから応答を取得できませんでした。APIサーバーと推論プロバイダーの設定を確認してください。";
      showNotice(message);
      updateConnection("offline", "Core 未接続");
    } finally {
      window.clearTimeout(timeout);
      setBusy(false);
      elements.input.focus();
    }
  }

  function resizeInput() {
    elements.input.style.height = "auto";
    elements.input.style.height = Math.min(elements.input.scrollHeight, 190) + "px";
    elements.send.disabled = state.busy || !elements.input.value.trim();
  }

  if (elements.memoryConsentToggle) {
    elements.memoryConsentToggle.addEventListener("click", () => void toggleMemoryConsent());
  }
  elements.newChat.addEventListener("click", createThread);
  if (elements.newChatTop) elements.newChatTop.addEventListener("click", createThread);
  elements.openSidebar.addEventListener("click", openSidebar);
  elements.closeSidebar.addEventListener("click", closeSidebar);
  elements.scrim.addEventListener("click", closeSidebar);
  if (elements.historySearch) elements.historySearch.addEventListener("input", renderHistory);
  elements.input.addEventListener("input", resizeInput);

  elements.input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!state.busy && elements.input.value.trim()) {
        elements.form.requestSubmit();
      }
    }
  });

  elements.form.addEventListener("submit", (event) => {
    event.preventDefault();
    void sendMessage(elements.input.value);
  });

  document.querySelectorAll("[data-prompt]").forEach((button) => {
    button.addEventListener("click", () => {
      elements.input.value = button.dataset.prompt || "";
      resizeInput();
      elements.input.focus();
    });
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeSidebar();
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      createThread();
    }
  });

  render();
  resizeInput();
  void checkHealth();
})();
