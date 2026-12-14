(() => {
  const launcher = document.getElementById("novaLauncher");
  const chatWindow = document.getElementById("novaWindow");
  const closeBtn = document.getElementById("novaCloseBtn");
  const resetBtn = document.getElementById("novaResetBtn");
  const unreadBadge = document.getElementById("novaUnreadBadge");
  const messagesEl = document.getElementById("novaMessages");
  const quickRepliesEl = document.getElementById("novaQuickReplies");
  const chatForm = document.getElementById("novaChatForm");
  const inputEl = document.getElementById("novaInput");

  let sessionId = `sess_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;

  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatReply(text) {
    const escaped = escapeHtml(text);
    return escaped
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\n/g, "<br>");
  }

  function scrollToBottom() {
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function setQuickReplies(replies) {
    quickRepliesEl.innerHTML = "";
    if (!Array.isArray(replies) || replies.length === 0) return;

    replies.forEach((label) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "quick-chip";
      btn.textContent = label;
      btn.addEventListener("click", () => {
        if (label.toLowerCase() === "open support ticket") {
          window.dispatchEvent(new CustomEvent("nova:open-ticket"));
          return;
        }
        sendMessage(label);
      });
      quickRepliesEl.appendChild(btn);
    });
  }

  function appendUserMessage(text) {
    const row = document.createElement("div");
    row.className = "msg-row user";

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.textContent = text;
    row.appendChild(bubble);

    messagesEl.appendChild(row);
    scrollToBottom();
  }

  async function submitFeedback(helpful, upBtn, downBtn) {
    upBtn.disabled = true;
    downBtn.disabled = true;
    (helpful ? upBtn : downBtn).classList.add("selected");

    try {
      await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ helpful }),
      });
      window.dispatchEvent(new CustomEvent("nova:chat-updated"));
    } catch {
      // Ignore transient telemetry errors in UI
    }
  }

  function appendBotMessage(data, showFeedback = true) {
    const row = document.createElement("div");
    row.className = "msg-row bot";

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.innerHTML = formatReply(data.reply || "");
    row.appendChild(bubble);

    if (data.order_card && data.order_card.found) {
      const card = document.createElement("div");
      card.className = "order-card";
      card.innerHTML = `
        <div class="order-card-head">
          <span>${escapeHtml(data.order_card.order_id)}</span>
          <span class="order-status-pill">${escapeHtml(data.order_card.status)}</span>
        </div>
        <div><strong>Item:</strong> ${escapeHtml(data.order_card.item)}</div>
        <div><strong>Carrier:</strong> ${escapeHtml(data.order_card.carrier)} (${escapeHtml(data.order_card.tracking)})</div>
        <div><strong>ETA:</strong> ${escapeHtml(data.order_card.eta)}</div>
      `;
      row.appendChild(card);
    }

    if (showFeedback) {
      const meta = document.createElement("div");
      meta.className = "msg-meta";
      const pct = Math.round((data.confidence || 0) * 100);
      const info = document.createElement("span");
      info.textContent = `${data.intent || "bot"} · ${pct}% · ${data.latency_ms ?? 0}ms`;
      meta.appendChild(info);

      const upBtn = document.createElement("button");
      upBtn.type = "button";
      upBtn.className = "fb-btn";
      upBtn.textContent = "👍";
      upBtn.title = "Helpful response";

      const downBtn = document.createElement("button");
      downBtn.type = "button";
      downBtn.className = "fb-btn";
      downBtn.textContent = "👎";
      downBtn.title = "Needs improvement";

      upBtn.addEventListener("click", () => submitFeedback(true, upBtn, downBtn));
      downBtn.addEventListener("click", () => submitFeedback(false, upBtn, downBtn));

      meta.appendChild(upBtn);
      meta.appendChild(downBtn);
      row.appendChild(meta);
    }

    messagesEl.appendChild(row);
    setQuickReplies(data.quick_replies || []);
    scrollToBottom();
  }

  function showWelcome() {
    messagesEl.innerHTML = "";
    appendBotMessage(
      {
        reply: "Hi! I'm **Nova**, NovaGear's AI shopping & support assistant. Ask me about products, pricing, order tracking (`ORD-1042`), shipping, or returns!",
        quick_replies: [
          "Browse bestsellers",
          "Track my order",
          "Shipping & delivery",
          "Any promo codes?",
        ],
      },
      false
    );
  }

  function openWidget() {
    chatWindow.classList.remove("hidden");
    unreadBadge.classList.add("hidden");
    launcher.setAttribute("aria-expanded", "true");
    inputEl.focus();
  }

  function closeWidget() {
    chatWindow.classList.add("hidden");
    launcher.setAttribute("aria-expanded", "false");
  }

  async function sendMessage(rawText) {
    const text = rawText.trim();
    if (!text) return;

    appendUserMessage(text);
    inputEl.value = "";

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, session_id: sessionId }),
      });
      const data = await res.json();
      if (!res.ok) {
        appendBotMessage({ reply: data.error || "Unable to process message right now." }, false);
        return;
      }

      appendBotMessage(data, true);
      if (data.action === "open_ticket_modal") {
        // Keep quick reply available without blocking chat read
      }
      window.dispatchEvent(new CustomEvent("nova:chat-updated"));
    } catch {
      appendBotMessage({ reply: "Connection error. Please verify the server is running." }, false);
    }
  }

  launcher.addEventListener("click", () => {
    if (chatWindow.classList.contains("hidden")) {
      openWidget();
    } else {
      closeWidget();
    }
  });

  closeBtn.addEventListener("click", closeWidget);

  resetBtn.addEventListener("click", () => {
    sessionId = `sess_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    showWelcome();
  });

  chatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    sendMessage(inputEl.value);
  });

  window.NovaChatbot = {
    open: openWidget,
    close: closeWidget,
    openAndSend(promptText) {
      openWidget();
      sendMessage(promptText);
    },
  };

  showWelcome();
})();
