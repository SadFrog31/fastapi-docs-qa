// Run against the local BM25 service with npm run test:browser.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { chromium } = require("playwright-core");

async function check(browser, width, height) {
  const page = await browser.newPage({ viewport: { width, height } });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const folder = "output/playwright";
  fs.mkdirSync(folder, { recursive: true });
  await page.goto("http://127.0.0.1:8000/");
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
  assert.deepEqual(errors, []);
  await page.close();
}

(async () => {
  const browser = await chromium.launch();
  try {
    for (const [w, h] of [
      [1440, 900],
      [390, 844],
      [320, 640],
    ])
      await check(browser, w, h);
  } finally {
    await browser.close();
  }
})().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
