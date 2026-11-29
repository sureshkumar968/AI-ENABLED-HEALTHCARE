from __future__ import annotations

from flask import Flask, jsonify, render_template_string, request

from project2_chatbot import chat, predict_ecg, prediction_context, save_audit


app = Flask(__name__)

PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ECG GenAI Chatbot</title>
  <style>
    :root {
      color-scheme: light;
      --ink: #18212f;
      --muted: #617083;
      --line: #d8e0ea;
      --panel: #ffffff;
      --bg: #eef3f8;
      --accent: #0f766e;
      --accent-2: #b42318;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Arial, Helvetica, sans-serif;
      background: var(--bg);
      color: var(--ink);
    }
    .app {
      min-height: 100vh;
      display: grid;
      grid-template-columns: minmax(260px, 340px) minmax(0, 1fr);
    }
    aside {
      background: #f8fbfd;
      border-right: 1px solid var(--line);
      padding: 22px;
    }
    main {
      display: grid;
      grid-template-rows: auto 1fr auto;
      min-width: 0;
    }
    header {
      padding: 18px 24px;
      background: var(--panel);
      border-bottom: 1px solid var(--line);
    }
    h1 {
      margin: 0;
      font-size: 22px;
      letter-spacing: 0;
    }
    .sub {
      margin-top: 4px;
      color: var(--muted);
      font-size: 14px;
    }
    .panel-title {
      margin: 0 0 12px;
      font-size: 15px;
      font-weight: 700;
    }
    .prediction {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      margin-bottom: 14px;
    }
    .metric {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      padding: 9px 0;
      border-bottom: 1px solid #edf1f5;
      font-size: 14px;
    }
    .metric:last-child { border-bottom: 0; }
    .metric span:first-child { color: var(--muted); }
    button {
      border: 0;
      border-radius: 7px;
      background: var(--accent);
      color: white;
      cursor: pointer;
      font-size: 14px;
      font-weight: 700;
      min-height: 42px;
      padding: 0 14px;
    }
    button.secondary {
      width: 100%;
      background: #25415f;
    }
    button:disabled { opacity: .6; cursor: wait; }
    .chat {
      overflow-y: auto;
      padding: 24px;
    }
    .message {
      max-width: 820px;
      margin: 0 0 14px;
      padding: 14px 16px;
      border: 1px solid var(--line);
      border-radius: 8px;
      white-space: pre-wrap;
      line-height: 1.45;
      background: var(--panel);
    }
    .message.user {
      margin-left: auto;
      background: #e8f6f3;
      border-color: #c5e7df;
    }
    .message.bot.blocked { border-color: #f0b8b3; }
    form {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 12px;
      padding: 18px 24px 24px;
      background: var(--panel);
      border-top: 1px solid var(--line);
    }
    textarea {
      resize: none;
      min-height: 48px;
      max-height: 150px;
      padding: 13px 14px;
      border: 1px solid var(--line);
      border-radius: 8px;
      font: inherit;
    }
    .hint {
      margin-top: 14px;
      font-size: 13px;
      color: var(--muted);
      line-height: 1.4;
    }
    @media (max-width: 760px) {
      .app { grid-template-columns: 1fr; }
      aside { border-right: 0; border-bottom: 1px solid var(--line); }
      form { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class="app">
    <aside>
      <p class="panel-title">ECG Prediction</p>
      <div class="prediction">
        <div class="metric"><span>Class</span><strong id="pred-class">...</strong></div>
        <div class="metric"><span>Description</span><strong id="pred-desc">...</strong></div>
        <div class="metric"><span>Confidence</span><strong id="pred-conf">...</strong></div>
        <div class="metric"><span>Risk</span><strong id="pred-risk">...</strong></div>
        <div class="metric"><span>Runtime</span><strong id="pred-mode">...</strong></div>
      </div>
      <button class="secondary" id="predict-btn" type="button">Auto Predict Sample ECG</button>
      <p class="hint">The chatbot runs locally on CPU. It uses the bundled ONNX ECG model when available and falls back to a deterministic demo prediction if the model cannot load.</p>
    </aside>
    <main>
      <header>
        <h1>ECG GenAI Triage Assistant</h1>
        <div class="sub">Local RAG-style ECG education chatbot for Project 2</div>
      </header>
      <section class="chat" id="chat">
        <div class="message bot">Ask about MIT-BIH classes, ventricular beats, SHAP, Grad-CAM, or what the current ECG prediction means.</div>
      </section>
      <form id="chat-form">
        <textarea id="message" placeholder="Type your ECG question..." required></textarea>
        <button id="send-btn" type="submit">Send</button>
      </form>
    </main>
  </div>

  <script>
    const chatEl = document.getElementById("chat");
    const form = document.getElementById("chat-form");
    const messageEl = document.getElementById("message");
    const sendBtn = document.getElementById("send-btn");
    const predictBtn = document.getElementById("predict-btn");
    let prediction = null;
    const history = [];

    function addMessage(text, role, status) {
      const node = document.createElement("div");
      node.className = `message ${role} ${status === "BLOCKED" || status === "EMERGENCY" ? "blocked" : ""}`;
      node.textContent = text;
      chatEl.appendChild(node);
      chatEl.scrollTop = chatEl.scrollHeight;
    }

    function updatePrediction(pred) {
      prediction = pred;
      document.getElementById("pred-class").textContent = pred.class;
      document.getElementById("pred-desc").textContent = pred.desc;
      document.getElementById("pred-conf").textContent = Number(pred.confidence).toFixed(3);
      document.getElementById("pred-risk").textContent = pred.risk;
      document.getElementById("pred-mode").textContent = `${pred.mode} / ${pred.latency_ms} ms`;
    }

    async function autoPredict() {
      predictBtn.disabled = true;
      try {
        const response = await fetch("/api/predict", { method: "POST" });
        updatePrediction(await response.json());
      } finally {
        predictBtn.disabled = false;
      }
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const message = messageEl.value.trim();
      if (!message) return;
      addMessage(message, "user");
      messageEl.value = "";
      sendBtn.disabled = true;
      try {
        const response = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message, history, prediction })
        });
        const data = await response.json();
        const suffix = data.sources && data.sources.length ? `\\n\\nSources: ${data.sources.join(", ")}\\nStatus: ${data.status}` : `\\n\\nStatus: ${data.status}`;
        addMessage(data.answer + suffix, "bot", data.status);
        history.push({ user: message, bot: data.answer });
      } catch (error) {
        addMessage("The local server could not answer that request. Check the terminal for details.", "bot", "BLOCKED");
      } finally {
        sendBtn.disabled = false;
        messageEl.focus();
      }
    });

    predictBtn.addEventListener("click", autoPredict);
    autoPredict();
  </script>
</body>
</html>
"""


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.post("/api/predict")
def api_predict():
    return jsonify(predict_ecg())


@app.post("/api/chat")
def api_chat():
    data = request.get_json(force=True) or {}
    message = str(data.get("message", "")).strip()
    history = data.get("history") if isinstance(data.get("history"), list) else []
    prediction = data.get("prediction") if isinstance(data.get("prediction"), dict) else None
    pred_ctx = prediction_context(prediction) if prediction else ""
    result = chat(message, history=history, pred_ctx=pred_ctx)
    save_audit(message, str(result["status"]))
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
