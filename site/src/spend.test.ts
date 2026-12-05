// Run with: npm test   (Node's built-in test runner; Node >= 22 strips the types)
import assert from "node:assert/strict";
import { test } from "node:test";
import { capUsed, cumulativeSpend } from "./spend.ts";

test("the spend compared with every cap is the total over all phases", () => {
  const totals = { dev_smoke: { spent_usd: 0.022 }, pilot: { spent_usd: 0.5 }, main: { spent_usd: 0 } };
  const total = cumulativeSpend({ totals });
  assert.ok(Math.abs(total - 0.522) < 1e-12);
  // the pilot cap (2.00) is used by dev_smoke + pilot together, the dev_smoke cap (0.25) is already exceeded
  assert.ok(Math.abs(capUsed(total, 2.0) - 0.261) < 1e-12);
  assert.ok(capUsed(total, 0.25) > 2);
  assert.equal(capUsed(total, null), 0);
  assert.equal(cumulativeSpend({ totals: {} }), 0);
});
