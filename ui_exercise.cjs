/** Optional exercise. Map the final citation marker to an array entry.
 * Return the cited source object or null for a missing or invalid marker.
 * Accept only positive integers without leading zeros at the end of the line.
 */
function sourceForLine(line, sources) {
  throw new Error("Implement sourceForLine");
}
if (require.main === module) {
  const assert = require("node:assert/strict");
  const sources = [{ ref: "body:3-3" }, { ref: "body:9-9" }];
  assert.equal(sourceForLine("Use `list[int]`. [2]", sources), sources[1]);
  assert.equal(sourceForLine("Values [1] and [2] [1]", sources), sources[0]);
  for (const line of [
    "No reference",
    "Example [3]",
    "Value [0]",
    "Value [01]",
    "Value [1] then text",
  ]) {
    assert.equal(sourceForLine(line, sources), null);
  }
}
