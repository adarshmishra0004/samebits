// The caps in configs/api_budget.yaml limit the CUMULATIVE spend of the ledger, all phases together (the pilot cap of
// $2.00 includes whatever dev_smoke spent). So every cap is compared with this total, never with its own phase's spend.
export function cumulativeSpend(L: { totals: Record<string, { spent_usd: number }> }): number {
  return Object.values(L.totals).reduce((a, t) => a + t.spent_usd, 0);
}

/** Fraction of a cap that the cumulative spend has used (0 when there is no cap). */
export function capUsed(total: number, cap: number | null | undefined): number {
  return cap ? total / cap : 0;
}
