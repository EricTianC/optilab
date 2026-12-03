import React from "react";
import type { InstrumentKind } from "../domain/types";

interface IconProps {
  size?: number;
  color?: string;
}

const baseProps = (size: number, color: string) => ({
  width: size,
  height: size,
  viewBox: "0 0 16 16",
  fill: "none",
  stroke: color,
  strokeWidth: 1.5,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
  "aria-hidden": true as const,
  style: { flexShrink: 0, display: "block" },
});

export const IconSelect: React.FC<IconProps> = ({ size = 14, color = "currentColor" }) => (
  <svg {...baseProps(size, color)}>
    <path d="M3.5 2.5l8.5 5-3.8 1.2-1.7 3.8-3-10z" />
  </svg>
);

export const IconCoaxial: React.FC<IconProps> = ({ size = 14, color = "currentColor" }) => (
  <svg {...baseProps(size, color)}>
    <path d="M2 8h12" />
    <circle cx="4.5" cy="8" r="1.6" fill="currentColor" stroke="none" />
    <circle cx="11.5" cy="8" r="1.6" fill="currentColor" stroke="none" />
    <path d="M4.5 3.5v9M11.5 3.5v9" strokeDasharray="1.5 2" />
  </svg>
);

export const IconDimension: React.FC<IconProps> = ({ size = 14, color = "currentColor" }) => (
  <svg {...baseProps(size, color)}>
    <path d="M2.5 4v8M13.5 4v8M2.5 8h11" />
    <path d="M5 6.2L2.5 8 5 9.8M11 6.2L13.5 8 11 9.8" />
  </svg>
);

export const IconReflect: React.FC<IconProps> = ({ size = 14, color = "currentColor" }) => (
  <svg {...baseProps(size, color)}>
    <path d="M2 5l6 6 6-6" />
    <path d="M4.5 13h7" strokeWidth={2} />
    <path d="M11.5 5H14v2.5" />
  </svg>
);

export const IconSun: React.FC<IconProps> = ({ size = 14, color = "currentColor" }) => (
  <svg {...baseProps(size, color)}>
    <circle cx="8" cy="8" r="2.75" />
    <path d="M8 1.75v1.5M8 12.75v1.5M1.75 8h1.5M12.75 8h1.5M3.6 3.6l1.05 1.05M11.35 11.35l1.05 1.05M12.4 3.6l-1.05 1.05M4.65 11.35L3.6 12.4" />
  </svg>
);

export const IconMoon: React.FC<IconProps> = ({ size = 14, color = "currentColor" }) => (
  <svg {...baseProps(size, color)}>
    <path d="M13 9.7A5.4 5.4 0 0 1 6.3 3a5.5 5.5 0 1 0 6.7 6.7z" />
  </svg>
);

export const IconUndo: React.FC<IconProps> = ({ size = 14, color = "currentColor" }) => (
  <svg {...baseProps(size, color)}>
    <path d="M5.5 4.5L2.5 7.5l3 3" />
    <path d="M3 7.5h6.5a3.5 3.5 0 1 1 0 7H7.5" />
  </svg>
);

export const IconRedo: React.FC<IconProps> = ({ size = 14, color = "currentColor" }) => (
  <svg {...baseProps(size, color)}>
    <path d="M10.5 4.5l3 3-3 3" />
    <path d="M13 7.5H6.5a3.5 3.5 0 1 0 0 7h2" />
  </svg>
);

export const IconPlus: React.FC<IconProps> = ({ size = 14, color = "currentColor" }) => (
  <svg {...baseProps(size, color)}>
    <path d="M8 3.2v9.6M3.2 8h9.6" />
  </svg>
);

export const IconFolder: React.FC<IconProps> = ({ size = 14, color = "currentColor" }) => (
  <svg {...baseProps(size, color)}>
    <path d="M2 4.5a1 1 0 0 1 1-1h3.2l1.3 1.5H13a1 1 0 0 1 1 1v5.8a1 1 0 0 1-1 1H3a1 1 0 0 1-1-1V4.5z" />
  </svg>
);

export const IconFitView: React.FC<IconProps> = ({ size = 14, color = "currentColor" }) => (
  <svg {...baseProps(size, color)}>
    <path d="M2.5 5.5v-3h3M10.5 2.5h3v3M13.5 10.5v3h-3M5.5 13.5h-3v-3" />
  </svg>
);

export const ComponentIcon: React.FC<{ kind: InstrumentKind; size?: number; color?: string }> = ({
  kind,
  size = 14,
  color = "currentColor",
}) => {
  const p = baseProps(size, color);
  switch (kind) {
    case "laser":
      return (
        <svg {...p}>
          <rect x="1.8" y="5" width="7.2" height="6" rx="1" />
          <path d="M9 8h5.2M12.2 6l2 2-2 2" />
        </svg>
      );
    case "lens":
    case "collimator":
    case "collector":
      return (
        <svg {...p}>
          <path d="M8 2c2.4 2.2 2.4 9.8 0 12C5.6 11.8 5.6 4.2 8 2z" />
          {kind === "collimator" && <path d="M2 8h2.2M11.8 6h2.2M11.8 10h2.2" />}
          {kind === "collector" && <path d="M2 6h2.2M2 10h2.2M11.8 8h2.2" />}
        </svg>
      );
    case "mirror":
      return (
        <svg {...p}>
          <path d="M4.5 12.5l7-9" strokeWidth={2} />
          <path d="M8 10.5l2 1.5M9.8 8.2l2 1.5M11.5 5.8l2 1.5" strokeWidth={1.1} />
        </svg>
      );
    case "slm":
      return (
        <svg {...p}>
          <rect x="3" y="2.5" width="10" height="11" rx="1.2" />
          <path d="M6.3 2.5v11M9.7 2.5v11M3 6.2h10M3 9.8h10" strokeWidth={1} />
        </svg>
      );
    case "camera":
      return (
        <svg {...p}>
          <rect x="4" y="4" width="9.5" height="8" rx="1.3" />
          <path d="M4 6.2L1.8 5v6L4 9.8" />
          <circle cx="8.8" cy="8" r="1.8" />
        </svg>
      );
    case "beamsplitter":
      return (
        <svg {...p}>
          <rect x="3" y="3" width="10" height="10" rx="1" />
          <path d="M3.5 12.5l9-9" strokeDasharray="2 1.5" />
        </svg>
      );
    case "aperture":
      return (
        <svg {...p}>
          <path d="M8 1.8v3.7M8 10.5v3.7M6 5.5h4M6 10.5h4" />
        </svg>
      );
    case "polarizer":
      return (
        <svg {...p}>
          <circle cx="8" cy="8" r="5.5" />
          <path d="M8 4.2v7.6M6.3 5.8L8 4.2l1.7 1.6M6.3 10.2L8 11.8l1.7-1.6" />
        </svg>
      );
    case "half_wave_plate":
    case "quarter_wave_plate":
      return (
        <svg {...p}>
          <rect x="4.5" y="2.2" width="7" height="11.6" rx="1.2" />
          <path d={kind === "half_wave_plate" ? "M6.2 8h3.6M8 6.2v3.6" : "M6 8c1-2 3-2 4 0"} />
        </svg>
      );
  }
};
