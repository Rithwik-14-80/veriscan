/**
 * Centralized Dark Mint-Obsidian palette tokens for Canvas, Recharts, SVG, and jsPDF.
 * Must stay synchronized with CSS custom properties in src/index.css.
 */
export const THEME_COLORS = {
  bgBase: "#070B09",
  bgSurface: "#0F1613",
  bgSurfaceHover: "#141E1A",
  borderSubtle: "#1C2A24",
  borderActive: "#2A4238",
  accentPrimary: "#34D399",
  accentPrimaryHover: "#2BB885",
  accentPrimaryMuted: "rgba(52, 211, 153, 0.14)",
  accentSecondary: "#22D3EE",
  accentSecondaryMuted: "rgba(34, 211, 238, 0.12)",
  statusAuthentic: "#34D399",
  statusWarning: "#FBBF24",
  statusDanger: "#F43F5E",
  textPrimary: "#F1F5F9",
  textSecondary: "#8A9A93",
  textMuted: "#72877D",
};

export const CANVAS_RGB = {
  accentPrimary: "52, 211, 153",
  accentSecondary: "34, 211, 238",
  vertexHighlight: "52, 211, 153",
};

export const CHART_COLORS = {
  gridStroke: "rgba(28, 42, 36, 0.85)",
  axisStroke: "#1C2A24",
  tickText: "#72877D",
  lineStroke: "#22D3EE",
  areaStart: "#34D399",
  areaEnd: "#22D3EE",
};

export const PDF_VERDICT_PALETTE = {
  authentic: {
    fill: [236, 253, 245],
    border: [52, 211, 153],
    text: [4, 120, 87],
  },
  warning: {
    fill: [255, 251, 235],
    border: [251, 191, 36],
    text: [180, 83, 9],
  },
  danger: {
    fill: [255, 241, 242],
    border: [244, 63, 94],
    text: [190, 18, 60],
  },
};
