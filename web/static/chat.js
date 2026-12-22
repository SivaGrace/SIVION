(() => {
  const STORAGE_KEY = "sivion_chats_v1";

  const form = document.getElementById("form");
  const input = document.getElementById("input");
  const sendBtn = document.getElementById("send");
  const stopBtn = document.getElementById("stop");
  const messagesEl = document.getElementById("messages");
  const emptyEl = document.getElementById("empty");
  const newChatBtn = document.getElementById("new-chat");
  const historyEl = document.getElementById("chat-history");
  const sidebarEl = document.getElementById("sidebar");
  const backdropEl = document.getElementById("sidebar-backdrop");
  const toggleSidebarBtn = document.getElementById("toggle-sidebar");

  let controller = null;
  let chats = loadChats();
  let activeChatId = chats[0]?.id || createChatId();

  function isMobile() {
    return window.innerWidth <= 768;
  }

  function createChatId() {
    return "chat_" + Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 10);
  }

  function loadChats() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function saveChats() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(chats.slice(0, 40)));
    } catch {
      // Ignore storage quota errors
    }
  }

  function getActiveChat() {
    return chats.find((c) => c.id === activeChatId) || null;
  }

  function ensureActiveChat(firstPrompt) {
    let chat = getActiveChat();
    if (!chat) {
      chat = {
        id: activeChatId,
        title: (firstPrompt || "New chat").slice(0, 42),
        messages: [],
      };
      chats.unshift(chat);
      saveChats();
    } else if (!chat.title && firstPrompt) {
      chat.title = firstPrompt.slice(0, 42);
      saveChats();
    }
    return chat;
  }

  function deleteChat(id) {
    chats = chats.filter((c) => c.id !== id);
    saveChats();
    if (activeChatId === id) {
      activeChatId = chats[0]?.id || createChatId();
    }
    renderHistory();
    renderConversation();
  }

  function setSidebarCollapsed(collapsed) {
    if (!sidebarEl) return;
    sidebarEl.classList.toggle("collapsed", collapsed);
    if (backdropEl) {
      backdropEl.classList.toggle("open", isMobile() && !collapsed);
    }
  }

  function renderHistory() {
    if (!historyEl) return;
    historyEl.innerHTML = "";
    chats.forEach((chat) => {
      const row = document.createElement("div");
      row.style.display = "flex";
      row.style.alignItems = "center";
      row.style.gap = "4px";

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "history-item" + (chat.id === activeChatId ? " active" : "");
      btn.style.flex = "1";
      btn.textContent = chat.title || "Untitled chat";
      btn.addEventListener("click", () => {
        activeChatId = chat.id;
        renderConversation();
        renderHistory();
        if (isMobile()) {
          setSidebarCollapsed(true);
        }
      });

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "icon-btn";
      delBtn.style.width = "26px";
      delBtn.style.height = "26px";
      delBtn.style.border = "none";
      delBtn.style.background = "transparent";
      delBtn.style.opacity = "0.55";
      delBtn.title = "Delete chat";
      delBtn.ariaLabel = "Delete chat";
      delBtn.textContent = "×";
      delBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        deleteChat(chat.id);
      });

      row.appendChild(btn);
      row.appendChild(delBtn);
      historyEl.appendChild(row);
    });
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatInline(text) {
    let out = escapeHtml(text);
    out = out.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_m, label, url) => {
      return `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`;
    });
    out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
    out = out.replace(/\*\*\*([^*]+)\*\*\*/g, "<strong><em>$1</em></strong>");
    out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    out = out.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,!?:;]|$)/g, "$1<em>$2</em>");
    return out;
  }

  function renderAssistantHtml(rawText) {
    const text = (rawText || "").replace(/\r\n/g, "\n").trim();
    if (!text) return "";

    const lines = text.split("\n");
    const html = [];
    let inUl = false;
    let inOl = false;
    let inCode = false;
    let codeLines = [];

    const closeLists = () => {
      if (inUl) {
        html.push("</ul>");
        inUl = false;
      }
      if (inOl) {
        html.push("</ol>");
        inOl = false;
      }
    };

    for (const line of lines) {
      if (line.trim().startsWith("```")) {
        closeLists();
        if (!inCode) {
          inCode = true;
          codeLines = [];
        } else {
          html.push(`<pre><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
          inCode = false;
        }
        continue;
      }

      if (inCode) {
        codeLines.push(line);
        continue;
      }

      const trimmed = line.trim();

      if (!trimmed || /^(\*{3,}|-{3,}|_{3,})$/.test(trimmed)) {
        closeLists();
        continue;
      }

      const headingMatch = trimmed.match(/^(#{1,3})\s+(.*)$/);
      if (headingMatch) {
        closeLists();
        const level = headingMatch[1].length + 2;
        html.push(`<h${level} class="md-heading">${formatInline(headingMatch[2])}</h${level}>`);
        continue;
      }

      const ulMatch = trimmed.match(/^[-*•]\s+(.*)$/);
      if (ulMatch) {
        if (inOl) {
          html.push("</ol>");
          inOl = false;
        }
        if (!inUl) {
          html.push('<ul class="md-list">');
          inUl = true;
        }
        html.push(`<li>${formatInline(ulMatch[1])}</li>`);
        continue;
      }

      const olMatch = trimmed.match(/^\d+[.)]\s+(.*)$/);
      if (olMatch) {
        if (inUl) {
          html.push("</ul>");
          inUl = false;
        }
        if (!inOl) {
          html.push('<ol class="md-list">');
          inOl = true;
        }
        html.push(`<li>${formatInline(olMatch[1])}</li>`);
        continue;
      }

      closeLists();
      html.push(`<p class="md-p">${formatInline(trimmed)}</p>`);
    }

    closeLists();
    if (inCode) {
      html.push(`<pre><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
    }
    return html.join("");
  }

  function attachSources(bubble, sources) {
    if (!Array.isArray(sources) || !sources.length) return;
    const existing = bubble.querySelector(".sources");
    if (existing) existing.remove();

    const wrap = document.createElement("div");
    wrap.className = "sources";
    sources.forEach((s) => {
      if (!s) return;
      const url = typeof s === "string" ? s : s.url;
      const label = typeof s === "string" ? s : (s.title || s.url);
      if (!url) return;
      const a = document.createElement("a");
      a.href = url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = label;
      wrap.appendChild(a);
    });
    if (wrap.childElementCount) {
      bubble.appendChild(wrap);
    }
  }

  function setBubbleText(bubble, text, role = "assistant") {
    const existingSources = bubble.querySelector(".sources");
    if (role === "assistant") {
      bubble.innerHTML = renderAssistantHtml(text);
    } else {
      bubble.textContent = text;
    }
    if (existingSources) {
      bubble.appendChild(existingSources);
    }
  }

  function setStatusPill(text) {
    let pill = messagesEl.querySelector(".status.live-status");
    if (!text) {
      if (pill) pill.remove();
      return;
    }
    if (!pill) {
      pill = document.createElement("div");
      pill.className = "status live-status";
      messagesEl.appendChild(pill);
    }
    pill.textContent = text;
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function appendBubble(role, text, sources = []) {
    if (emptyEl) emptyEl.style.display = "none";
    const div = document.createElement("div");
    div.className = `msg ${role}`;
    setBubbleText(div, text, role);
    attachSources(div, sources);
    messagesEl.appendChild(div);
    messagesEl.scrollTop = messagesEl.scrollHeight;
    return div;
  }

  function renderConversation() {
    Array.from(messagesEl.querySelectorAll(".msg, .status")).forEach((el) => el.remove());
    const chat = getActiveChat();
    if (!chat || !chat.messages.length) {
      if (emptyEl) emptyEl.style.display = "";
      return;
    }
    if (emptyEl) emptyEl.style.display = "none";
    chat.messages.forEach((m) => appendBubble(m.role, m.text, m.sources || []));
  }

  function autoResize() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 120) + "px";
  }

  function setBusy(busy) {
    const isBusy = Boolean(busy);
    if (sendBtn) {
      sendBtn.hidden = isBusy;
      sendBtn.disabled = isBusy;
      sendBtn.style.display = isBusy ? "none" : "inline-flex";
    }
    if (stopBtn) {
      stopBtn.hidden = !isBusy;
      stopBtn.disabled = !isBusy;
      stopBtn.style.display = isBusy ? "inline-flex" : "none";
    }
    if (input) {
      input.disabled = isBusy;
    }
  }

  newChatBtn?.addEventListener("click", () => {
    activeChatId = createChatId();
    renderConversation();
    renderHistory();
    if (isMobile()) setSidebarCollapsed(true);
    input.focus();
  });

  toggleSidebarBtn?.addEventListener("click", () => {
    setSidebarCollapsed(!sidebarEl?.classList.contains("collapsed"));
  });

  backdropEl?.addEventListener("click", () => {
    setSidebarCollapsed(true);
  });

  window.addEventListener("resize", () => {
    if (isMobile()) {
      setSidebarCollapsed(true);
    } else if (backdropEl) {
      backdropEl.classList.remove("open");
    }
  });

  setSidebarCollapsed(isMobile());
  setBusy(false);

  input.addEventListener("input", autoResize);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      form.requestSubmit();
    }
  });

  stopBtn?.addEventListener("click", () => {
    if (controller) controller.abort();
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const prompt = input.value.trim();
    if (!prompt) return;

    const chat = ensureActiveChat(prompt);
    chat.messages.push({ role: "user", text: prompt });
    saveChats();
    renderHistory();

    appendBubble("user", prompt);
    input.value = "";
    autoResize();

    const assistantBubble = appendBubble("assistant", "...");
    setBusy(true);
    controller = new AbortController();

    let fullText = "";
    let sources = [];

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: prompt, session_id: activeChatId }),
        signal: controller.signal,
      });

      if (!res.ok) {
        let errDetail = `Request failed (${res.status})`;
        try {
          const errJson = await res.json();
          if (errJson?.detail) errDetail = errJson.detail;
        } catch {
          // Ignore non-JSON error body
        }
        throw new Error(errDetail);
      }

      if (!res.body) {
        throw new Error("Empty response stream.");
      }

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
          for (const line of lines) {
            const trimmed = line.trim();
            if (!trimmed.startsWith("data:")) continue;
            const payloadStr = trimmed.slice(5).trim();
            if (!payloadStr || payloadStr === "[DONE]") continue;

            const evt = JSON.parse(payloadStr);
            const evType = evt.type || "";

            if (evType === "error") {
              throw new Error(evt.text || evt.message || "Chat error");
            }

            if (evType === "status") {
              setStatusPill(evt.text || "");
              continue;
            }

            if (evType === "sources") {
              sources = Array.isArray(evt.sources) ? evt.sources : [];
              attachSources(assistantBubble, sources);
              continue;
            }

            if (evType === "token" || evType === "delta" || evType === "text" || evType === "chunk") {
              const chunk = evt.text ?? evt.delta ?? evt.token ?? "";
              if (chunk) {
                setStatusPill("");
                fullText += chunk;
                setBubbleText(assistantBubble, fullText, "assistant");
                messagesEl.scrollTop = messagesEl.scrollHeight;
              }
              continue;
            }

            if (evType === "done") {
              setStatusPill("");
            }
          }
        }
      }

      setStatusPill("");

      if (!fullText) {
        fullText = "No response received.";
        setBubbleText(assistantBubble, fullText, "assistant");
      }

      attachSources(assistantBubble, sources);
      chat.messages.push({ role: "assistant", text: fullText, sources });
      saveChats();
    } catch (err) {
      setStatusPill("");
      if (err.name === "AbortError") {
        const finalText = fullText ? `${fullText}\n\n[Stopped]` : "Stopped.";
        setBubbleText(assistantBubble, finalText, "assistant");
        chat.messages.push({ role: "assistant", text: finalText, sources: [] });
        saveChats();
      } else {
        const msg = err?.message || "Error connecting to SIVION.";
        setBubbleText(assistantBubble, msg, "assistant");
      }
    } finally {
      setBusy(false);
      controller = null;
      messagesEl.scrollTop = messagesEl.scrollHeight;
    }
  });

  renderHistory();
  renderConversation();
})();
