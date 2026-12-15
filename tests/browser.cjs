// Run against a running service with npm run test:browser.
// QA_BASE_URL (default http://127.0.0.1:8000), QA_WIDTHS (default 1280,390,320)
// and QA_SHOTS (screenshot subfolder, default "local") select the target.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { chromium } = require("playwright-core");

const BASE = (process.env.QA_BASE_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
const HEIGHTS = { 1280: 800, 390: 844, 320: 640 };
const WIDTHS = (process.env.QA_WIDTHS || "1280,390,320").split(",").map(Number);
const SHOTS = "output/playwright/" + (process.env.QA_SHOTS || "local");

async function tabTo(page, test, name) {
  for (let i = 0; i < 40; i++) {
    await page.keyboard.press("Tab");
    if (await page.evaluate(test)) return;
  }
  assert.fail("Tab never reached " + name);
}

async function keyboard(page, inspect) {
  // Keyboard only: reach the question, ask, open a source, close it.
  await page.goto(BASE + "/");
  await page.getByText("v0.115.12", { exact: true }).waitFor();
  await tabTo(page, () => document.activeElement?.id === "question", "question");
  const border = () =>
    page.evaluate(() => getComputedStyle(document.querySelector("form")).borderColor);
  const focused = await border();
  await page.evaluate(() => document.activeElement.blur());
  const idle = await border();
  assert.notEqual(focused, idle, "question focus changes the form border");
  await page.locator("#question").focus();
  await page.keyboard.type("What happens when I raise HTTPException inside a helper?");
  await page.keyboard.press("Enter");
  // The first heading is a loading placeholder; wait for the cited answer itself.
  await page.locator("[data-source]").first().waitFor({ timeout: 30000 });
  await tabTo(
    page,
    () => document.activeElement?.hasAttribute("data-source"),
    "a source button",
  );
  assert.ok(
    await page.evaluate(() => {
      const el = document.activeElement;
      const style = getComputedStyle(el);
      return el.matches(":focus-visible") && style.outlineStyle !== "none";
    }),
    "source button shows a focus outline",
  );
  await page.evaluate(() => (window.__opener = document.activeElement));
  await page.keyboard.press("Enter");
  const dialog = page.getByRole("dialog");
  await dialog.waitFor();
  assert.ok(
    await page.evaluate(() => document.querySelector("dialog").contains(document.activeElement)),
    "focus moves into the preview",
  );
  await inspect("keyboard-preview");
  await page.keyboard.press("Escape");
  assert.equal(await dialog.isVisible(), false);
  assert.ok(
    await page.evaluate(() => document.activeElement === window.__opener),
    "focus returns to the source button",
  );
}

async function check(browser, width, height) {
  const page = await browser.newPage({ viewport: { width, height } });
  const errors = [];
  page.on("pageerror", (e) => errors.push("page: " + e.message));
  page.on("console", (m) => m.type() === "error" && errors.push("console: " + m.text()));
  page.on("requestfailed", (r) => errors.push("request: " + r.url()));
  page.on("response", (r) => r.status() >= 400 && errors.push(r.status() + " " + r.url()));
  const folder = SHOTS;
  fs.mkdirSync(folder, { recursive: true });
  await page.goto(BASE + "/");
  await page.getByText("v0.115.12", { exact: true }).waitFor();
  async function inspect(name) {
    assert.ok(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= window.innerWidth,
      ),
      name,
    );
    await page.screenshot({
      path: folder + "/" + name + "-" + width + ".png",
      fullPage: true,
    });
  }
  await inspect("home");
  await page.locator("#examples button").first().click();
  await page.locator("[data-source]").first().click();
  const dialog = page.getByRole("dialog");
  assert.equal(await dialog.locator(".selected").count(), 1);
  assert.match(
    await dialog.locator("a").getAttribute("href"),
    /^https:\/\/github.com\/fastapi\/fastapi\/blob\//,
  );
  await inspect("preview");
  await page.keyboard.press("Escape");
  assert.equal(await dialog.isVisible(), false);
  // Keep browser smoke tests out of real feedback counts.
  await page.route("**/v1/feedback", async (route) => {
    const { rating, reason } = route.request().postDataJSON();
    await route.fulfill({ json: { rating, reason } });
  });
  await page.getByRole("button", { name: "Not helpful", exact: true }).click();
  await page.getByRole("combobox").selectOption("incomplete");
  await page.getByText("Rating saved", { exact: true }).waitFor();
  await inspect("feedback");
  await page.locator("#question").fill("How do I disable the docs?");
  await page.keyboard.press("Enter");
  await page.locator("[data-edit]").click();
  assert.equal(
    await page.locator("#question").inputValue(),
    "How do I disable the docs?",
  );
  await inspect("chat");
  await page.locator("#clear").click();
  assert.equal(await page.locator("#thread article").count(), 0);
  await keyboard(page, inspect);
  assert.deepEqual(errors, []);
  await page.close();
}

(async () => {
  const browser = await chromium.launch();
  try {
    for (const w of WIDTHS) {
      await check(browser, w, HEIGHTS[w] || 800);
      console.log("PASS browser " + w + "px");
    }
  } finally {
    await browser.close();
  }
})().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
