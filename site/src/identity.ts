// The fixed visual identity (PLAN.md §4): the same colours in figures, dashboard and video.
//   GGUF = blue, MLX = orange, reference = gray, noise band = light gray, calibrated variants = same hue, dashed.
// The hex values must match the CSS variables in style.css. The three series colours pass the dataviz validator for
// CVD separation and contrast on the light surface (the gray is intentionally neutral, so it fails the chroma-floor
// check by design: it must read as "not a quantization").
import type { Config } from "./types";

export const COLOR = {
  gguf: "#1d6fd8",
  mlx: "#e8710a",
  ref: "#6b7280",
  band: "#e5e7eb",
} as const;

export type Series = "gguf" | "mlx" | "ref";

export const SERIES_LABEL: Record<Series, string> = { gguf: "GGUF", mlx: "MLX", ref: "Reference" };

/** Reference-tier configs are gray whichever runtime they run on. */
export function seriesOf(c: Pick<Config, "runtime" | "tier">): Series {
  return c.tier === "ref" ? "ref" : c.runtime;
}

export function colorOf(c: Pick<Config, "runtime" | "tier">): string {
  return COLOR[seriesOf(c)];
}

export function configLabel(c: Pick<Config, "runtime" | "quant">): string {
  return `${c.runtime === "gguf" ? "GGUF" : "MLX"} ${c.quant}`;
}
