// Hand geometry: measures a hand and turns it into a strict, unambiguous pose code.

export type Pt = { x: number; y: number };

export type Side = "left" | "right";

/** MediaPipe 21-point hand skeleton. */
export const HAND_BONES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

export const FINGERS = [
  { name: "Index", tip: 8, pip: 6, mcp: 5 },
  { name: "Middle", tip: 12, pip: 10, mcp: 9 },
  { name: "Ring", tip: 16, pip: 14, mcp: 13 },
  { name: "Pinky", tip: 20, pip: 18, mcp: 17 },
] as const;

export function dist(a: Pt, b: Pt) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

export function palmCenter(lm: Pt[]): Pt {
  const ids = [0, 5, 9, 13, 17];
  let x = 0, y = 0;
  for (const i of ids) { x += lm[i].x; y += lm[i].y; }
  return { x: x / ids.length, y: y / ids.length };
}

/** Overall hand scale: wrist to middle knuckle. */
export function handScale(lm: Pt[]) {
  return dist(lm[0], lm[9]);
}

/** Width across the knuckles — this sets the vertical width of the virtual guitar. */
export function knuckleSpan(lm: Pt[]) {
  return dist(lm[5], lm[17]);
}

/**
 * Per-finger extension, 0 = fully curled, 1 = fully straight.
 * Uses tip-to-knuckle length divided by the fixed pip-to-knuckle length, which
 * keeps working even when the hand is tilted or partly turned to the camera.
 */
export function fingerExtension(lm: Pt[]): number[] {
  return FINGERS.map(({ tip, pip, mcp }) => {
    const base = Math.max(1e-6, dist(lm[pip], lm[mcp]));
    const ratio = dist(lm[tip], lm[mcp]) / base;
    // straight finger -> ratio near 2, folded finger -> near 0.7
    return clamp((ratio - 1.05) / 0.5, 0, 1);
  });
}

export function clamp(v: number, lo: number, hi: number) {
  return v < lo ? lo : v > hi ? hi : v;
}

export type HandMetrics = {
  palm: Pt;
  scale: number;
  span: number;
  ext: number[];      // 4 values, 0 curled .. 1 straight
  sig: string;        // 4 bits, 1 = curled, 0 = straight
  clarity: number;    // 0..1, how far every finger is from the "maybe" zone
  extendedCount: number;
};

export function analyzeHand(lm: Pt[]): HandMetrics {
  const ext = fingerExtension(lm);
  const bits = ext.map((e) => (e < 0.5 ? "1" : "0"));
  const clarity =
    FINGERS.reduce((s, _f, i) => s + Math.min(1, Math.abs(ext[i] - 0.5) * 2.4), 0) / 4;
  return {
    palm: palmCenter(lm),
    scale: handScale(lm),
    span: knuckleSpan(lm),
    ext,
    sig: bits.join(""),
    clarity: clamp(clarity, 0, 1),
    extendedCount: ext.filter((e) => e > 0.5).length,
  };
}

/** Only deliberate pick and thumb grips are allowed to make sound. */
export type StrumKind = "pick" | "thumb" | "none";

export function strumIntent(lm: Pt[], m: HandMetrics): { kind: StrumKind; point: Pt } {
  const scale = Math.max(m.scale, 1);
  const pinchRatio = dist(lm[4], lm[8]) / scale;
  const curledFingers = m.ext.slice(1).filter((extension) => extension < 0.62).length;

  // Highest priority: a deliberate thumb-index pinch; follow the pick tip.
  if (pinchRatio < 0.32 && curledFingers >= 2) {
    return {
      kind: "pick",
      point: { x: (lm[4].x + lm[8].x) / 2, y: (lm[4].y + lm[8].y) / 2 },
    };
  }

  // Second priority: thumb out, all four fingers curled; follow the thumb tip.
  const thumbReach = dist(lm[4], lm[5]) / scale;
  const otherFingersCurled = m.ext.every((extension) => extension < 0.46);
  if (thumbReach > 0.72 && otherFingersCurled) {
    return { kind: "thumb", point: lm[4] };
  }

  return { kind: "none", point: m.palm };
}

/** A fully open, settled hand — used to release the locked neck. */
export function isRelaxedHand(m: HandMetrics) {
  return m.ext.every((e) => e > 0.55) && m.clarity > 0.55;
}

/**
 * A pose counts as a real chord only when it is crisp, still and deliberate.
 * Returns a rejection reason so the UI can tell the player what to fix.
 */
export function poseRejection(m: HandMetrics, speed: number): string | null {
  if (m.clarity < 0.56) return "unclear";
  const curled = m.sig.split("").filter((b) => b === "1").length;
  // A chord needs at least two fingers down, or a fully open hand.
  if (curled !== 0 && curled < 2) return "too few fingers";
  if (speed > m.scale * 3.2) return "moving";
  return null;
}
