"use strict";

const $ = (selector) => document.querySelector(selector);
const field = $("#question");
const thread = $("#thread");
const dialog = $("dialog");
const notice = $("#notice");
let busy = false;

function element(tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

function update() {
  $("#count").textContent = field.value.length + " / 512";
  $("#ask").disabled = busy || !field.value.trim() || field.value.length > 512;
  $("#clear").disabled = busy;
}

// Inline code, **bold** and *emphasis*, as text nodes only: never parsed as HTML.
// Emphasis must hug its text, so "2 * 3 * 4" stays literal.
const INLINE = /`([^`]+)`|\*\*(\S(?:.*?\S)?)\*\*|\*([^\s*](?:[^*]*?[^\s*])?)\*/g;

function format(parent, text) {
  let last = 0;
  for (const match of text.matchAll(INLINE)) {
    parent.append(text.slice(last, match.index));
    const [, code, bold, em] = match;
    if (code !== undefined) parent.append(element("code", code));
    else {
      const node = document.createElement(bold !== undefined ? "strong" : "em");
      format(node, bold !== undefined ? bold : em);
      parent.append(node);
    }
    last = match.index + match[0].length;
  }
  parent.append(text.slice(last));
}

function listItem(line) {
  // "* item" or "- item"; "**bold" is not a list marker.
  const marker = line.match(/^\s*[*-]\s+/);
  return marker ? [true, line.slice(marker[0].length)] : [false, line];
}

function preview(source, number) {
  $("#source-number").textContent = "Source " + number;
  const title = $("#source-title");
  title.replaceChildren();
  format(title, source.heading || "FastAPI tutorial");
  $("#ref").textContent = source.ref;
  const passage = $("#passage");
  passage.replaceChildren();
  for (const [i, line] of source.text.split("\n").entries()) {
    const p = document.createElement("p");
    const [item, rest] = listItem(line);
    format(p, rest);
    if (item) p.classList.add("item");
    if (i === source.line_index) p.classList.add("selected");
    passage.append(p);
  }
  $("dialog a").href = source.url;
  dialog.showModal();
  passage.querySelector(".selected")?.scrollIntoView({ block: "center" });
}

function render(turn, result) {
  const labels = {
    answer: "From the tutorial",
    decline: "Outside the available docs",
    clarify: "More detail needed",
  };
  turn.append(element("h2", labels[result.action]));
  if (result.action !== "answer") {
    turn.append(element("p", result.text));
    if (result.action === "clarify") {
      const edit = element("button", "Edit question");
      edit.dataset.edit = "";
      edit.addEventListener("click", () => {
        field.value = turn.querySelector(".question").textContent;
        update();
        field.focus();
      });
      turn.append(edit);
    }
    return;
  }
  for (const line of result.text.split("\n")) {
    const match = line.match(/ \[(\d+)\]$/);
    const quote = match ? line.slice(0, match.index) : line;
    const p = document.createElement("p");
    format(p, listItem(quote)[1]);
    const source = match && result.sources[Number(match[1]) - 1];
    if (source) {
      const button = element("button", "Source " + match[1]);
      button.dataset.source = source.ref;
      button.setAttribute("aria-haspopup", "dialog");
      button.addEventListener("click", () => preview(source, match[1]));
      p.append(" ", button);
    }
    turn.append(p);
  }
}

function addFeedback(turn, responseId) {
  const group = element("div", "", "feedback");
  group.setAttribute("role", "group");
  group.setAttribute("aria-label", "Rate this response");
  const status = element("span", "Ratings stay on this server.");
  status.setAttribute("role", "status");
  const reason = document.createElement("select");
  reason.setAttribute("aria-label", "Why was this unhelpful?");
  reason.hidden = true;
  for (const [value, label] of Object.entries({
    "": "Reason (optional)",
    incorrect: "Incorrect information",
    incomplete: "Missing information",
    wrong_source: "Wrong source",
    wrong_action: "Wrong response type",
    unclear: "Hard to understand",
  })) {
    const option = element("option", label);
    option.value = value;
    reason.append(option);
  }
  const buttons = ["helpful", "unhelpful"].map((value) => {
    const button = element(
      "button",
      value === "helpful" ? "Helpful" : "Not helpful",
    );
    button.dataset.rating = value;
    button.setAttribute("aria-pressed", "false");
    button.addEventListener("click", () => save(value));
    return button;
  });
  let saved = null;
  let expired = false;
  reason.addEventListener("change", () => save("unhelpful"));
  async function save(rating) {
    const why = rating === "unhelpful" ? reason.value || null : null;
    if (expired || reason.disabled) return;
    for (const control of [...buttons, reason]) control.disabled = true;
    status.textContent = "Saving…";
    try {
      const response = await fetch("/v1/feedback", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ response_id: responseId, rating, reason: why }),
      });
      const result = await response.json();
      if (!response.ok) {
        expired = result.error?.code === "unknown_response";
        throw new Error("Unable to save");
      }
      saved = { rating, reason: why };
      for (const button of buttons)
        button.setAttribute(
          "aria-pressed",
          String(button.dataset.rating === rating),
        );
      reason.hidden = rating !== "unhelpful";
      status.textContent = "Rating saved";
    } catch {
      status.textContent = expired
        ? "Rating window expired. Ask again to rate a new response."
        : "Save unconfirmed. Please try again.";
    } finally {
      reason.value = saved?.reason || "";
      for (const control of [...buttons, reason]) control.disabled = expired;
    }
  }
  group.append(...buttons, reason, status);
  turn.append(group);
}

function showChat(open) {
  document.body.classList.toggle("chat", open);
  $("#examples").hidden = $("#intro").hidden = open;
  $("#clear").hidden = !open;
  field.placeholder = open
    ? "Ask another FastAPI question"
    : "How do I handle file uploads?";
}

async function ask(question, retryTurn) {
  question = question.trim();
  if (busy || !question || question.length > 512) return;
  busy = true;
  showChat(true);
  if (!retryTurn) field.value = "";
  update();
  const turn = retryTurn || document.createElement("article");
  turn.replaceChildren(element("p", question, "question"));
  if (!retryTurn) thread.append(turn);
  const waiting = element("h2", "Checking the tutorial…");
  turn.append(waiting);
  turn.scrollIntoView({ block: "start" });
  try {
    const response = await fetch("/v1/answers", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error?.code || "request_failed");
    waiting.remove();
    render(turn, data);
    const responseId = response.headers.get("X-Request-ID");
    if (responseId) addFeedback(turn, responseId);
  } catch (error) {
    waiting.remove();
    const messages = {
      busy: "The worker is busy. Wait a moment and retry.",
      timeout:
        "This took too long. Allow the worker to finish before retrying.",
      invalid_request: "Check your question and send it again.",
      not_ready: "The index is loading. Try again shortly.",
    };
    turn.append(
      element("h2", "Unable to answer"),
      element(
        "p",
        messages[error.message] || "Check the local service and try again.",
      ),
    );
    const retry = element("button", "Retry");
    retry.dataset.retry = "";
    retry.addEventListener("click", () => ask(question, turn));
    turn.append(retry);
  } finally {
    busy = false;
    update();
    notice.textContent =
      "Each question is answered independently. Check the sources before relying on an answer.";
    turn.scrollIntoView({ block: "start" });
  }
}

$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  ask(field.value);
});
field.addEventListener("input", update);
field.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    ask(field.value);
  }
});
for (const button of document.querySelectorAll("#examples button")) {
  button.addEventListener("click", () =>
    ask(button.textContent.replace(/↗\s*$/, "")),
  );
}
$("#clear").addEventListener("click", () => {
  thread.replaceChildren();
  field.value = "";
  notice.textContent = "";
  showChat(false);
  update();
  field.focus();
});
$("#close").addEventListener("click", () => dialog.close());
fetch("/ready")
  .then((response) => {
    if (!response.ok) throw new Error();
    return response.json();
  })
  .then((info) => {
    $("#version").textContent = "v" + info.version;
  })
  .catch(() => {
    if (!thread.childElementCount)
      notice.textContent =
        "Service unavailable. Check the local server and reload.";
  });
update();
