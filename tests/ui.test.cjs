const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { JSDOM } = require("jsdom");
const tick = () => new Promise((resolve) => setImmediate(resolve));
const source = {
  line_index: 1,
  heading: "Response status code / About HTTP",
  ref: "response-status-code:60-60",
  url: "https://github.com/fastapi/fastapi/blob/test/status.md#L60-L60",
  text: "A nearby line.\nNo body with `204`.\n<img src=x onerror=alert(1)>",
};
const answer = {
  action: "answer",
  text: "No body with `204`. [1]",
  sources: [source],
};
async function mount(reply, rate = () => ({})) {
  const { window: w } = new JSDOM(fs.readFileSync("src/fastapi_docs_qa/webui/index.html", "utf8"), {
    url: "http://localhost",
    runScripts: "outside-only",
  });
  const calls = [];
  const votes = [];
  w.HTMLDialogElement.prototype.showModal = function () {
    this.open = true;
  };
  w.HTMLDialogElement.prototype.close = function () {
    this.open = false;
  };
  w.HTMLElement.prototype.scrollIntoView = () => {};
  w.fetch = async (url, options) => {
    if (url === "/ready")
      return {
        ok: true,
        json: async () => ({ version: "0.115.12", engine: "clause-fusion" }),
      };
    if (url === "/v1/feedback") {
      assert.equal(options.method, "PUT");
      const vote = JSON.parse(options.body);
      votes.push(vote);
      const data = await rate(vote);
      return { ok: !data.error, json: async () => data };
    }
    assert.equal(url, "/v1/answers");
    calls.push(JSON.parse(options.body));
    const data = await reply();
    return {
      ok: !data.error,
      status: data.error ? 503 : 200,
      headers: { get: () => String(calls.length).padStart(32, "0") },
      json: async () => data,
    };
  };
  w.eval(fs.readFileSync("src/fastapi_docs_qa/webui/app.js", "utf8"));
  await tick();
  const $ = (s) => w.document.querySelector(s);
  function type(value) {
    $("#question").value = value;
    $("#question").dispatchEvent(new w.Event("input"));
  }
  function send() {
    $("#question").dispatchEvent(
      new w.KeyboardEvent("keydown", { key: "Enter", cancelable: true }),
    );
  }
  return { $, type, send, calls, votes, w };
}
test("keyboard submission, safe rendering, source preview and clear", async () => {
  const { $, type, send, calls } = await mount(() => answer);
  type("   ");
  send();
  assert.equal(calls.length, 0);
  type("  <img src=x>  ");
  send();
  await tick();
  assert.deepEqual(calls, [{ question: "<img src=x>" }]);
  assert.equal($("#thread img"), null);
  assert.equal($("#thread code").textContent, "204");
  $("#thread button[data-source]").click();
  assert.ok($("dialog").open);
  assert.equal($("dialog img"), null);
  assert.match($("dialog").textContent, /nearby line/);
  assert.equal($("dialog a").href, source.url);
  $("#close").click();
  $("#clear").click();
  assert.equal($("#thread").children.length, 0);
  assert.equal($("#intro").hidden, false);
});
test("suggestions submit once, recovery after busy request", async () => {
  let tries = 0;
  const { $, calls } = await mount(() =>
    ++tries === 1 ? { error: { code: "busy" } } : answer,
  );
  $("#examples button").click();
  await tick();
  assert.equal(calls.length, 1);
  $("#thread button[data-retry]").click();
  await tick();
  assert.deepEqual(calls[0], calls[1]);
  assert.ok($("#thread button[data-source]"));
});
test("nonanswers have no citations and requests are independent", async () => {
  const replies = [
    { action: "clarify", text: "Which field?", sources: [] },
    { action: "decline", text: "No evidence.", sources: [] },
  ];
  const { $, type, send, calls } = await mount(() => replies.shift());
  for (const q of ["First", "Second"]) {
    type(q);
    send();
    send();
    await tick();
  }
  assert.deepEqual(calls, [{ question: "First" }, { question: "Second" }]);
  assert.match($("#thread").textContent, /Which field\?/);
  assert.match($("#thread").textContent, /No evidence/);
  assert.equal($("#thread button[data-source]"), null);
});
test("highlights only the cited occurrence and edits a clarification", async () => {
  const duplicate = { ...source, line_index: 1, text: "Repeated\nRepeated" };
  const replies = [
    { action: "clarify", text: "Which field?", sources: [] },
    { action: "answer", text: "Repeated [1]", sources: [duplicate] },
  ];
  const { $, type, send } = await mount(() => replies.shift());
  type("What about this field?");
  send();
  await tick();
  $("#thread button[data-edit]").click();
  assert.equal($("#question").value, "What about this field?");
  type("Which body field is required?");
  send();
  await tick();
  $("#thread button[data-source]").click();
  assert.equal($("#passage").querySelectorAll(".selected").length, 1);
  assert.ok($("#passage p:nth-child(2)").classList.contains("selected"));
});

test("rates a specific turn, updates its reason and clears it on a positive edit", async () => {
  const { $, type, send, votes } = await mount(() => answer);
  for (const q of ["First", "Second"]) {
    type(q);
    send();
    await tick();
  }
  const negative = $("article button[data-rating=unhelpful]");
  negative.click();
  negative.click();
  await tick();
  assert.equal(negative.getAttribute("aria-pressed"), "true");
  assert.deepEqual(votes, [
    { response_id: "1".padStart(32, "0"), rating: "unhelpful", reason: null },
  ]);
  const reason = $("article select");
  reason.value = "wrong_source";
  reason.dispatchEvent(new reason.ownerDocument.defaultView.Event("change"));
  await tick();
  assert.equal(votes[1].reason, "wrong_source");
  $("article button[data-rating=helpful]").click();
  await tick();
  assert.equal(votes[2].reason, null);
  assert.equal(votes[2].rating, "helpful");
  assert.equal(reason.hidden, true);
  assert.equal(
    $("article:nth-child(2) button[data-rating=helpful]").getAttribute(
      "aria-pressed",
    ),
    "false",
  );
});

test("feedback retries only after user action and reports expired responses", async () => {
  let n = 0;
  const { $, type, send, votes } = await mount(
    () => ({ action: "decline", text: "No evidence.", sources: [] }),
    () =>
      ++n === 1
        ? { error: { code: "busy" } }
        : { error: { code: "unknown_response" } },
  );
  type("What happened?");
  send();
  await tick();
  const button = $("[data-rating=helpful]");
  button.click();
  await tick();
  assert.match($(".feedback").textContent, /try again/i);
  assert.equal(button.getAttribute("aria-pressed"), "false");
  assert.equal(votes.length, 1);
  button.click();
  await tick();
  assert.match($(".feedback").textContent, /expired/i);
  assert.equal(button.disabled, true);
});
test("limited Markdown renders safely in answers, previews and headings", async () => {
  const rich = {
    line_index: 0,
    heading: "Raise an `HTTPException`",
    ref: "response-status-code:60-60",
    url: source.url,
    text: [
      "* A list item with *emphasis*.",
      "- Dash item",
      "**bold *x* inside**",
      "Math 2 * 3 * 4 and snake_case_name stay literal.",
      "*<img src=x onerror=alert(1)>*",
    ].join("\n"),
  };
  const reply = {
    action: "answer",
    text: "* Use *path operation* with **`300 - 399`** codes. [1]",
    sources: [rich],
  };
  const { $, type, send, w } = await mount(() => reply);
  type("Which codes?");
  send();
  await tick();
  const first = $("#thread article p");
  assert.equal($("#thread em").textContent, "path operation");
  assert.equal($("#thread strong code").textContent, "300 - 399");
  assert.doesNotMatch(first.textContent, /[*`]/);
  $("#thread button[data-source]").click();
  assert.equal($("#source-title code").textContent, "HTTPException");
  assert.doesNotMatch($("#source-title").textContent, /`/);
  const lines = [...w.document.querySelectorAll("#passage p")];
  assert.ok(lines[0].classList.contains("item") && lines[0].classList.contains("selected"));
  assert.equal(lines[0].querySelector("em").textContent, "emphasis");
  assert.doesNotMatch(lines[0].textContent, /\*/);
  assert.ok(lines[1].classList.contains("item"));
  assert.equal(lines[1].textContent, "Dash item");
  assert.equal(lines[2].querySelector("strong em").textContent, "x");
  assert.equal(lines[3].querySelector("em"), null);
  assert.match(lines[3].textContent, /2 \* 3 \* 4 and snake_case_name/);
  assert.equal($("dialog img"), null);
  assert.equal(lines[4].querySelector("em").textContent, "<img src=x onerror=alert(1)>");
});
