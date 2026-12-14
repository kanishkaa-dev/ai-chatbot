(() => {
  const cartCountEl = document.getElementById("cartCount");
  const headerChatBtn = document.getElementById("headerChatBtn");
  const heroOpenChat = document.getElementById("heroOpenChat");
  const runBenchmarkBtn = document.getElementById("runBenchmarkBtn");
  const refreshMetricsBtn = document.getElementById("refreshMetricsBtn");
  const metricTraining = document.getElementById("metricTraining");
  const metricEvalAcc = document.getElementById("metricEvalAcc");
  const metricTotalQueries = document.getElementById("metricTotalQueries");
  const metricLatency = document.getElementById("metricLatency");
  const metricCsat = document.getElementById("metricCsat");
  const intentTableBody = document.getElementById("intentTableBody");
  const telemetryLogs = document.getElementById("telemetryLogs");

  const ticketModal = document.getElementById("ticketModal");
  const closeTicketModal = document.getElementById("closeTicketModal");
  const cancelTicketBtn = document.getElementById("cancelTicketBtn");
  const ticketForm = document.getElementById("ticketForm");
  const ticketStatus = document.getElementById("ticketStatus");

  let cartCount = 0;

  function openTicketModal() {
    ticketStatus.textContent = "";
    ticketModal.classList.remove("hidden");
  }

  function hideTicketModal() {
    ticketModal.classList.add("hidden");
  }

  document.querySelectorAll("[data-chat-prompt]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const prompt = btn.getAttribute("data-chat-prompt");
      if (prompt && window.NovaChatbot) {
        window.NovaChatbot.openAndSend(prompt);
      }
    });
  });

  document.querySelectorAll(".add-cart-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      cartCount += 1;
      cartCountEl.textContent = String(cartCount);
      const original = btn.textContent;
      btn.textContent = "Added ✓";
      setTimeout(() => {
        btn.textContent = original;
      }, 900);
    });
  });

  headerChatBtn?.addEventListener("click", () => window.NovaChatbot?.open());
  heroOpenChat?.addEventListener("click", () => window.NovaChatbot?.open());

  window.addEventListener("nova:open-ticket", openTicketModal);
  closeTicketModal?.addEventListener("click", hideTicketModal);
  cancelTicketBtn?.addEventListener("click", hideTicketModal);

  ticketForm?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const formData = new FormData(ticketForm);
    const payload = {
      name: formData.get("name"),
      email: formData.get("email"),
      issue: formData.get("issue"),
    };

    try {
      const res = await fetch("/api/tickets", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        ticketStatus.textContent = data.error || "Could not submit ticket.";
        return;
      }
      ticketStatus.textContent = data.message;
      ticketForm.reset();
    } catch {
      ticketStatus.textContent = "Network error while submitting ticket.";
    }
  });

  async function loadIntents() {
    try {
      const res = await fetch("/api/intents");
      const data = await res.json();
      intentTableBody.innerHTML = "";
      (data.intents || []).forEach((item) => {
        const tr = document.createElement("tr");
        const tdTag = document.createElement("td");
        tdTag.innerHTML = `<code>${item.tag}</code>`;
        const tdCat = document.createElement("td");
        tdCat.textContent = item.category;
        const tdCnt = document.createElement("td");
        tdCnt.textContent = String(item.pattern_count);
        const tdSample = document.createElement("td");
        tdSample.textContent = item.sample_patterns?.[0] || "";
        tr.append(tdTag, tdCat, tdCnt, tdSample);
        intentTableBody.appendChild(tr);
      });
    } catch {
      intentTableBody.innerHTML = "<tr><td colspan='4'>Failed to load intents.</td></tr>";
    }
  }

  async function refreshMetrics() {
    try {
      const res = await fetch("/api/metrics");
      const data = await res.json();
      const training = data.training || {};
      const analytics = data.analytics || {};

      metricTraining.textContent = `${training.num_intents ?? 0} / ${training.num_patterns ?? 0}`;
      metricTotalQueries.textContent = String(analytics.total_queries ?? 0);
      metricLatency.textContent = `${analytics.avg_latency_ms ?? 0} ms`;
      metricCsat.textContent = `${analytics.csat_pct ?? 100}%`;

      const logs = analytics.recent_logs || [];
      if (logs.length === 0) {
        telemetryLogs.innerHTML = "<p class='muted'>Send a message in the chatbot widget to inspect live intent confidence and latency.</p>";
        return;
      }

      telemetryLogs.innerHTML = "";
      logs.forEach((entry) => {
        const div = document.createElement("div");
        div.className = "telemetry-item";
        const pct = Math.round((entry.confidence || 0) * 100);

        const top = document.createElement("div");
        top.className = "telemetry-top";
        const querySpan = document.createElement("span");
        querySpan.textContent = entry.query;
        const intentSpan = document.createElement("span");
        intentSpan.textContent = entry.intent;
        top.append(querySpan, intentSpan);

        const meta = document.createElement("div");
        meta.className = "telemetry-meta";
        meta.textContent = `Confidence: ${pct}% · Latency: ${entry.latency_ms} ms · ${entry.timestamp}`;

        div.append(top, meta);
        telemetryLogs.appendChild(div);
      });
    } catch {
      // Ignore transient dashboard refresh failures
    }
  }

  runBenchmarkBtn?.addEventListener("click", async () => {
    runBenchmarkBtn.disabled = true;
    runBenchmarkBtn.textContent = "Running Benchmark...";
    try {
      const res = await fetch("/api/evaluate", { method: "POST" });
      const report = await res.json();
      const accPct = Math.round((report.accuracy || 0) * 1000) / 10;
      metricEvalAcc.textContent = `${accPct}% (${report.correct}/${report.total_cases})`;
      metricLatency.textContent = `${report.avg_latency_ms} ms`;
    } catch {
      metricEvalAcc.textContent = "Error";
    } finally {
      runBenchmarkBtn.disabled = false;
      runBenchmarkBtn.textContent = "Run 30-Case Accuracy Benchmark";
    }
  });

  refreshMetricsBtn?.addEventListener("click", refreshMetrics);
  window.addEventListener("nova:chat-updated", refreshMetrics);

  loadIntents();
  refreshMetrics();
})();
