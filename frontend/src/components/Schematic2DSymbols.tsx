import React from "react";
import { COMPONENT_REGISTRY, isLensKind, isPolarizationKind } from "../domain/registry";
import type { InstrumentKind, InstrumentNodeDTO } from "../domain/types";

/**
 * ISO 128-inspired 4-tier screen-space stroke weight hierarchy (px).
 * Kept constant in screen space so engineering drawings stay razor-sharp at every zoom level.
 */
export const SWISS_STROKE = {
  hairline: 0.9,
  base: 1.3,
  emphasis: 2.0,
  alert: 2.4,
} as const;

export interface SwissPalette {
  isDark: boolean;
  surround: string;
  bench: string;
  benchBorder: string;
  benchBorderActive: string;
  minorGrid: string;
  subGrid: string;
  majorGrid: string;
  holeDot: string;
  rulerTick: string;
  rulerText: string;
  origin: string;
  bodyFill: string;
  bodyFillSubtle: string;
  stroke: string;
  strokeFixed: string;
  accent: string;
  accentText: string;
  accentSoft: string;
  accentHover: string;
  glassStroke: string;
  glassFillOpacity: number;
  mirrorFace: string;
  mirrorBack: string;
  slmFace: string;
  slmFill: string;
  camSensor: string;
  polAccent: string;
  wpAccent: string;
  apAccent: string;
  bsAccent: string;
  danger: string;
  warn: string;
  ok: string;
  okSoft: string;
  pin: string;
  footprintBg: string;
  footprintStroke: string;
  labelBg: string;
  labelBorder: string;
  labelText: string;
  labelMuted: string;
  dimText: string;
  dimMuted: string;
  dimLine: string;
  portFill: string;
  haloStroke: string;
  coaxDefault: string;
  coaxDisabled: string;
  beamEnvelopeOpacity: number;
}

export function getSwissPalette(isDark: boolean): SwissPalette {
  return isDark
    ? {
        isDark: true,
        surround: "#0a0e14",
        bench: "#101620",
        benchBorder: "#2c394d",
        benchBorderActive: "#38bdf8",
        minorGrid: "#151e2c",
        subGrid: "#121a26",
        majorGrid: "#1f2b3e",
        holeDot: "#2e3d54",
        rulerTick: "#4a5d78",
        rulerText: "#6f839e",
        origin: "#475569",
        bodyFill: "#17202e",
        bodyFillSubtle: "#121a26",
        stroke: "#b8c6d9",
        strokeFixed: "#eef4fb",
        accent: "#38bdf8",
        accentText: "#7dd3fc",
        accentSoft: "rgba(56, 189, 248, 0.14)",
        accentHover: "rgba(56, 189, 248, 0.24)",
        glassStroke: "#38bdf8",
        glassFillOpacity: 0.10,
        mirrorFace: "#fbbf24",
        mirrorBack: "#64748b",
        slmFace: "#a78bfa",
        slmFill: "rgba(167, 139, 250, 0.15)",
        camSensor: "#34d399",
        polAccent: "#f472b6",
        wpAccent: "#a78bfa",
        apAccent: "#2dd4bf",
        bsAccent: "#38bdf8",
        danger: "#f87171",
        warn: "#fbbf24",
        ok: "#4ade80",
        okSoft: "rgba(74, 222, 128, 0.14)",
        pin: "#2dd4bf",
        footprintBg: "rgba(20, 28, 39, 0.52)",
        footprintStroke: "#2b384c",
        labelBg: "rgba(13, 19, 29, 0.80)",
        labelBorder: "#2c394d",
        labelText: "#e2ebf6",
        labelMuted: "#8496ae",
        dimText: "#cbd5e1",
        dimMuted: "#64748b",
        dimLine: "#475569",
        portFill: "#101620",
        haloStroke: "#101620",
        coaxDefault: "#5a6e87",
        coaxDisabled: "#2c384a",
        beamEnvelopeOpacity: 0.17,
      }
    : {
        isDark: false,
        surround: "#eaedf2",
        bench: "#fcfdff",
        benchBorder: "#b4c2d1",
        benchBorderActive: "#2563eb",
        minorGrid: "#f1f4f8",
        subGrid: "#f6f8fb",
        majorGrid: "#e2e8f0",
        holeDot: "#cbd5e1",
        rulerTick: "#94a3b8",
        rulerText: "#64748b",
        origin: "#94a3b8",
        bodyFill: "#f1f5f9",
        bodyFillSubtle: "#e2e8f0",
        stroke: "#334155",
        strokeFixed: "#0f172a",
        accent: "#2563eb",
        accentText: "#1d4ed8",
        accentSoft: "rgba(37, 99, 235, 0.11)",
        accentHover: "#dbeafe",
        glassStroke: "#0284c7",
        glassFillOpacity: 0.09,
        mirrorFace: "#d97706",
        mirrorBack: "#64748b",
        slmFace: "#7c3aed",
        slmFill: "rgba(124, 58, 237, 0.12)",
        camSensor: "#16a34a",
        polAccent: "#db2777",
        wpAccent: "#7c3aed",
        apAccent: "#0d9488",
        bsAccent: "#0284c7",
        danger: "#dc2626",
        warn: "#b45309",
        ok: "#15803d",
        okSoft: "rgba(21, 128, 61, 0.10)",
        pin: "#0d9488",
        footprintBg: "rgba(248, 250, 252, 0.60)",
        footprintStroke: "#cbd5e1",
        labelBg: "rgba(255, 255, 255, 0.86)",
        labelBorder: "#cbd5e1",
        labelText: "#0f172a",
        labelMuted: "#64748b",
        dimText: "#334155",
        dimMuted: "#94a3b8",
        dimLine: "#94a3b8",
        portFill: "#ffffff",
        haloStroke: "#ffffff",
        coaxDefault: "#64748b",
        coaxDisabled: "#cbd5e1",
        beamEnvelopeOpacity: 0.11,
      };
}

/** Measure approximate screen px width for mixed CJK + Latin/Mono label pills. */
export function estimateTextWidthPx(text: string, fontSize: number): number {
  let units = 0;
  for (const ch of text) {
    units += ch.charCodeAt(0) > 0x2e7f ? 1.02 : 0.60;
  }
  return units * fontSize;
}

export interface SwissSymbolParams {
  kind: InstrumentKind;
  apR: number;
  focalLengthMm?: number;
  geometryMode?: "transmissive" | "reflective";
  stroke: string;
  beamColor: string;
  scale: number;
  pal: SwissPalette;
}

/**
 * Pure Swiss ISO 10110 / Technical CAD optical symbol renderer.
 * Uses physical aperture scale clamped gently for tiny zoom levels and fixed screen-space lineweights.
 */
export function renderSwissSymbol({
  kind,
  apR,
  focalLengthMm,
  geometryMode,
  stroke,
  beamColor,
  scale,
  pal,
}: SwissSymbolParams): React.ReactNode {
  const s = scale;
  const rPx = Math.max(8, apR * s);
  const bodyLen = (mm: number, minPx: number) => Math.max(minPx, mm * s);

  if (kind === "laser") {
    const w = bodyLen(42, 22);
    const h = bodyLen(18, 11);
    const noseW = Math.max(3, 3 * s);
    return (
      <g>
        <rect
          x={-w - noseW}
          y={-h / 2}
          width={w}
          height={h}
          rx={2}
          fill={pal.bodyFill}
          stroke={stroke}
          strokeWidth={SWISS_STROKE.base}
        />
        <line
          x1={-w * 0.78 - noseW}
          y1={0}
          x2={-noseW - Math.max(5, 8 * s)}
          y2={0}
          stroke={beamColor}
          strokeWidth={SWISS_STROKE.base}
          strokeLinecap="round"
        />
        <path
          d={`M ${-noseW - Math.max(8, 12 * s)} ${-Math.max(2.5, 3 * s)} L ${-noseW - Math.max(3, 5 * s)} 0 L ${-noseW - Math.max(8, 12 * s)} ${Math.max(2.5, 3 * s)}`}
          fill="none"
          stroke={beamColor}
          strokeWidth={SWISS_STROKE.base}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <rect
          x={-noseW}
          y={-h * 0.28}
          width={noseW}
          height={h * 0.56}
          rx={0.5}
          fill={pal.bodyFillSubtle}
          stroke={stroke}
          strokeWidth={SWISS_STROKE.hairline}
        />
        <line
          x1={0}
          y1={-h * 0.24}
          x2={0}
          y2={h * 0.24}
          stroke={beamColor}
          strokeWidth={SWISS_STROKE.emphasis}
          strokeLinecap="round"
        />
      </g>
    );
  }

  if (isLensKind(kind)) {
    const diverging = (focalLengthMm ?? 100) < 0;
    const bulge = Math.min(8, Math.max(3.5, rPx * 0.32));
    const arrow = Math.min(5, Math.max(2.8, rPx * 0.22));
    return (
      <g>
        {diverging ? (
          <>
            <path
              d={`M ${-bulge * 0.8} ${-rPx} Q ${-bulge * 0.18} 0 ${-bulge * 0.8} ${rPx} L ${bulge * 0.8} ${rPx} Q ${bulge * 0.18} 0 ${bulge * 0.8} ${-rPx} Z`}
              fill={pal.glassStroke}
              fillOpacity={pal.glassFillOpacity}
              stroke={pal.glassStroke}
              strokeWidth={SWISS_STROKE.base}
              strokeLinejoin="round"
            />
            {/* ISO inward arrowheads for negative / diverging lens */}
            <path
              d={`M ${-arrow} ${-rPx - 0.5} L 0 ${-rPx + arrow * 0.95} L ${arrow} ${-rPx - 0.5}`}
              fill="none"
              stroke={stroke}
              strokeWidth={SWISS_STROKE.base}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            <path
              d={`M ${-arrow} ${rPx + 0.5} L 0 ${rPx - arrow * 0.95} L ${arrow} ${rPx + 0.5}`}
              fill="none"
              stroke={stroke}
              strokeWidth={SWISS_STROKE.base}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </>
        ) : (
          <>
            <path
              d={`M 0 ${-rPx} Q ${bulge} 0 0 ${rPx} Q ${-bulge} 0 0 ${-rPx} Z`}
              fill={pal.glassStroke}
              fillOpacity={pal.glassFillOpacity}
              stroke={pal.glassStroke}
              strokeWidth={SWISS_STROKE.base}
              strokeLinejoin="round"
            />
            {/* ISO outward arrowheads for positive / converging lens */}
            <path
              d={`M ${-arrow} ${-rPx + arrow} L 0 ${-rPx} L ${arrow} ${-rPx + arrow}`}
              fill="none"
              stroke={stroke}
              strokeWidth={SWISS_STROKE.base}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            <path
              d={`M ${-arrow} ${rPx - arrow} L 0 ${rPx} L ${arrow} ${rPx - arrow}`}
              fill="none"
              stroke={stroke}
              strokeWidth={SWISS_STROKE.base}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </>
        )}
        {/* Principal plane hairline */}
        <line
          x1={0}
          y1={-rPx}
          x2={0}
          y2={rPx}
          stroke={stroke}
          strokeWidth={SWISS_STROKE.hairline}
          strokeDasharray="3 2"
        />
        {kind === "collimator" && (
          <path
            d={`M ${bulge * 0.85} ${-rPx * 0.36} h ${Math.max(5, 6 * s)} M ${bulge * 0.85} ${rPx * 0.36} h ${Math.max(5, 6 * s)}`}
            fill="none"
            stroke={pal.glassStroke}
            strokeWidth={SWISS_STROKE.base}
            strokeLinecap="round"
          />
        )}
        {kind === "collector" && (
          <path
            d={`M ${bulge * 0.85} ${-rPx * 0.38} L ${bulge * 0.85 + Math.max(5, 6 * s)} 0 L ${bulge * 0.85} ${rPx * 0.38}`}
            fill="none"
            stroke={pal.glassStroke}
            strokeWidth={SWISS_STROKE.base}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        )}
      </g>
    );
  }

  if (kind === "camera") {
    const w = bodyLen(20, 14);
    const h = bodyLen(20, 14);
    const collar = Math.max(2.5, 3 * s);
    const gridHalf = Math.max(3, h * 0.25);
    const gridCx = collar + w * 0.5;
    return (
      <g>
        {/* C-mount front collar */}
        <rect
          x={-1}
          y={-h * 0.34}
          width={collar + 1}
          height={h * 0.68}
          rx={1}
          fill={pal.bodyFillSubtle}
          stroke={stroke}
          strokeWidth={SWISS_STROKE.hairline}
        />
        {/* Camera housing */}
        <rect
          x={collar}
          y={-h / 2}
          width={w}
          height={h}
          rx={2.5}
          fill={pal.bodyFill}
          stroke={stroke}
          strokeWidth={SWISS_STROKE.base}
        />
        {/* Active CMOS sensor plane on x = 0 */}
        <line
          x1={0}
          y1={-Math.min(h * 0.32, Math.max(4, apR * s))}
          x2={0}
          y2={Math.min(h * 0.32, Math.max(4, apR * s))}
          stroke={pal.camSensor}
          strokeWidth={SWISS_STROKE.emphasis}
          strokeLinecap="round"
        />
        {/* Crisp 2x2 sensor pixel motif */}
        <rect
          x={gridCx - gridHalf}
          y={-gridHalf}
          width={gridHalf * 2}
          height={gridHalf * 2}
          rx={1}
          fill="none"
          stroke={pal.camSensor}
          strokeOpacity={0.78}
          strokeWidth={SWISS_STROKE.hairline}
        />
        <line
          x1={gridCx}
          y1={-gridHalf}
          x2={gridCx}
          y2={gridHalf}
          stroke={pal.camSensor}
          strokeOpacity={0.5}
          strokeWidth={0.75}
        />
        <line
          x1={gridCx - gridHalf}
          y1={0}
          x2={gridCx + gridHalf}
          y2={0}
          stroke={pal.camSensor}
          strokeOpacity={0.5}
          strokeWidth={0.75}
        />
      </g>
    );
  }

  if (kind === "mirror") {
    const backW = Math.max(3, 3.2 * s);
    const hatchLen = Math.max(2.5, 3 * s);
    return (
      <g>
        <rect
          x={0.5}
          y={-rPx}
          width={backW}
          height={rPx * 2}
          rx={0.8}
          fill={pal.bodyFill}
          stroke={pal.mirrorBack}
          strokeWidth={SWISS_STROKE.hairline}
        />
        <line
          x1={0}
          y1={-rPx}
          x2={0}
          y2={rPx}
          stroke={pal.mirrorFace}
          strokeWidth={SWISS_STROKE.emphasis}
          strokeLinecap="round"
        />
        {[-0.72, -0.36, 0, 0.36, 0.72].map((frac, idx) => (
          <line
            key={idx}
            x1={backW + 0.5}
            y1={frac * rPx}
            x2={backW + 0.5 + hatchLen}
            y2={(frac - 0.16) * rPx}
            stroke={pal.mirrorBack}
            strokeWidth={SWISS_STROKE.hairline}
          />
        ))}
      </g>
    );
  }

  if (kind === "slm") {
    if (geometryMode === "reflective") {
      const bodyW = Math.max(5, 5.5 * s);
      return (
        <g>
          <rect
            x={1}
            y={-rPx}
            width={bodyW}
            height={rPx * 2}
            rx={1.5}
            fill={pal.bodyFill}
            stroke={stroke}
            strokeWidth={SWISS_STROKE.base}
          />
          <line
            x1={0}
            y1={-rPx + 1}
            x2={0}
            y2={rPx - 1}
            stroke={pal.slmFace}
            strokeWidth={SWISS_STROKE.emphasis}
            strokeLinecap="round"
          />
          {[-0.6, -0.2, 0.2, 0.6].map((frac, idx) => (
            <line
              key={idx}
              x1={2.5}
              y1={frac * rPx}
              x2={bodyW - 0.5}
              y2={frac * rPx}
              stroke={pal.slmFace}
              strokeOpacity={0.75}
              strokeWidth={SWISS_STROKE.hairline}
            />
          ))}
        </g>
      );
    }
    const w = Math.max(6, 7 * s);
    return (
      <g>
        <rect
          x={-w / 2}
          y={-rPx}
          width={w}
          height={rPx * 2}
          rx={1.5}
          fill={pal.slmFill}
          stroke={pal.slmFace}
          strokeWidth={SWISS_STROKE.base}
        />
        {[-0.55, 0, 0.55].map((frac, idx) => (
          <line
            key={idx}
            x1={-w * 0.32}
            y1={frac * rPx}
            x2={w * 0.32}
            y2={frac * rPx}
            stroke={pal.slmFace}
            strokeOpacity={0.7}
            strokeWidth={SWISS_STROKE.hairline}
          />
        ))}
      </g>
    );
  }

  if (kind === "beamsplitter") {
    const w = Math.max(4.5, 5 * s);
    return (
      <g>
        <rect
          x={-w / 2}
          y={-rPx}
          width={w}
          height={rPx * 2}
          rx={1}
          fill={pal.bsAccent}
          fillOpacity={pal.glassFillOpacity}
          stroke={pal.bsAccent}
          strokeWidth={SWISS_STROKE.base}
        />
        <line
          x1={0}
          y1={-rPx}
          x2={0}
          y2={rPx}
          stroke={pal.bsAccent}
          strokeDasharray="3 2"
          strokeWidth={SWISS_STROKE.base}
        />
      </g>
    );
  }

  if (isPolarizationKind(kind)) {
    const c = kind === "polarizer" ? pal.polAccent : pal.wpAccent;
    const w = Math.max(6, 7 * s);
    return (
      <g>
        <rect
          x={-w / 2}
          y={-rPx}
          width={w}
          height={rPx * 2}
          rx={1.2}
          fill={c}
          fillOpacity={0.11}
          stroke={c}
          strokeWidth={SWISS_STROKE.base}
        />
        {kind === "polarizer" ? (
          [-0.52, 0, 0.52].map((o) => (
            <line
              key={o}
              x1={-w * 0.32}
              y1={(o + 0.14) * rPx}
              x2={w * 0.32}
              y2={(o - 0.14) * rPx}
              stroke={c}
              strokeWidth={SWISS_STROKE.base}
            />
          ))
        ) : (
          <text
            x={0}
            y={0.5}
            textAnchor="middle"
            dominantBaseline="central"
            fontSize={Math.max(8, Math.min(11, rPx * 0.55))}
            fontWeight={600}
            fill={c}
          >
            {kind === "half_wave_plate" ? "½" : "¼"}
          </text>
        )}
      </g>
    );
  }

  if (kind === "aperture") {
    const gap = Math.max(4, apR * s);
    const outer = Math.max(gap + 8, (apR + 8) * s);
    return (
      <g>
        <line
          x1={0}
          y1={-outer}
          x2={0}
          y2={-gap}
          stroke={pal.apAccent}
          strokeWidth={SWISS_STROKE.alert}
          strokeLinecap="butt"
        />
        <line
          x1={0}
          y1={gap}
          x2={0}
          y2={outer}
          stroke={pal.apAccent}
          strokeWidth={SWISS_STROKE.alert}
          strokeLinecap="butt"
        />
        <path
          d={`M -3.5 ${-gap} L 3.5 ${-gap} M -3.5 ${gap} L 3.5 ${gap}`}
          stroke={pal.apAccent}
          strokeWidth={SWISS_STROKE.base}
        />
      </g>
    );
  }

  return null;
}

export function getSecondaryNodeTag(node: InstrumentNodeDTO, hasPin: boolean, deviationMm: number): string {
  const meta = COMPONENT_REGISTRY[node.kind];
  const parts: string[] = [];
  if (isPolarizationKind(node.kind)) parts.push(meta.shortTag);
  if (isLensKind(node.kind)) {
    const fl = node.params.focal_length_mm ?? meta.defaultParams.focal_length_mm;
    if (Number.isFinite(fl)) {
      parts.push(`f=${fl > 0 ? `+${fl}` : fl}`);
    }
  }
  if (node.kind === "slm" && node.geometry_mode === "reflective") {
    parts.push("R");
  }
  if (node.fixed) parts.push("固");
  else if (hasPin) parts.push("定");
  if (deviationMm > 1e-3) parts.push(`Δ${deviationMm.toFixed(2)}`);
  return parts.join(" · ");
}
