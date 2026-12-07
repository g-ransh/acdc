// Hand geometry: measures a hand and turns it into a strict, unambiguous pose code.

export type Pt = { x: number; y: number; z?: number };

export type Side = "left" | "right";

/** Guitarist handedness: "right" frets with left hand, "left" frets with right hand. */
export type Handedness = "right" | "left";

export function fretSideFor(handedness: Handedness): Side {
  return handedness === "right" ? "left" : "right";
}

export function strumSideFor(handedness: Handedness): Side {
  return handedness === "right" ? "right" : "left";
}

export function handednessFromFretSide(fretSide: Side): Handedness {
  return fretSide === "left" ? "right" : "left";
}

export type FingerCurl = "EXTENDED" | "PARTIAL" | "CURLED";
export type ThumbState = "EXTENDED" | "CURLED";
export type FingerStates = [FingerCurl, FingerCurl, FingerCurl, FingerCurl]; // [Index, Middle, Ring, Pinky]

export function subtract(a: Pt, b: Pt): { x: number; y: number; z: number } {
  return {
    x: a.x - b.x,
    y: a.y - b.y,
    z: (a.z ?? 0) - (b.z ?? 0),
  };
}

export function dot(a: { x: number; y: number; z: number }, b: { x: number; y: number; z: number }): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

export function normalize(v: { x: number; y: number; z: number }): { x: number; y: number; z: number } {
  const len = Math.hypot(v.x, v.y, v.z);
  if (len < 1e-8) return { x: 0, y: 0, z: 0 };
  return { x: v.x / len, y: v.y / len, z: v.z / len };
}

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

/**
 * Computes the anatomical palm anchor point along the wrist (0) -> MCP cluster
 * center (5, 9, 13, 17) vector. Derived from One Euro-filtered landmarks.
 * Default ratio 0.40 places the guitar neck at the proximal upper palm.
 */
export function computePalmAnchor(landmarks: readonly Pt[], palmOffsetRatio = 0.40): Pt {
  const ratio = clamp(palmOffsetRatio, 0, 1);
  const mcpCenter = {
    x: (landmarks[5].x + landmarks[9].x + landmarks[13].x + landmarks[17].x) / 4,
    y: (landmarks[5].y + landmarks[9].y + landmarks[13].y + landmarks[17].y) / 4,
  };
  const wrist = landmarks[0];
  const palmVec = {
    x: mcpCenter.x - wrist.x,
    y: mcpCenter.y - wrist.y,
  };
  return {
    x: wrist.x + palmVec.x * ratio,
    y: wrist.y + palmVec.y * ratio,
  };
}

/** Overall hand scale: wrist to middle knuckle. */
export function handScale(lm: Pt[]) {
  return dist(lm[0], lm[9]);
}

/** Width across the knuckles. */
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
  sig: string;        // 4 bits, 1 = curled, 0 = straight (raw, no hysteresis)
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

/*
 * Tier 1 helper — per-finger Schmitt trigger. A finger only changes state when
 * it moves clearly past the curled/straight boundary, so micro-jitter and
 * partial finger movement can never flip the pose code on their own.
 */
export const CHORD_CURL_ENTER = 0.42; // extension below this -> finger is down
export const CHORD_CURL_EXIT = 0.58;  // extension above this -> finger is up

export function smoothFingerState(prev: boolean[] | undefined, ext: number[]): boolean[] {
  return ext.map((e, i) => {
    const last = prev ? prev[i] : e < 0.5;
    if (e < CHORD_CURL_ENTER) return true;
    if (e > CHORD_CURL_EXIT) return false;
    return last;
  });
}

export function signatureOf(down: boolean[]): string {
  return down.map((d) => (d ? "1" : "0")).join("");
}

// ── Section C: PIP Joint-Angle Finger State Classifier ──────────────────────
const MCP_INDICES = [5, 9, 13, 17] as const;
const PIP_INDICES = [6, 10, 14, 18] as const;
const DIP_INDICES = [7, 11, 15, 19] as const;

export const CURL_EXTENDED_DEG = 155;
export const CURL_CURLED_DEG = 95;
const CURL_HYSTERESIS_DEG = 7;

/**
 * Interior PIP joint angle in degrees (180° = fully straight, < 95° = curled).
 * Uses vectors radiating from the PIP vertex (MCP−PIP and DIP−PIP) so straight
 * fingers return ~180° and bent fingers drop toward 0°. Supports both 2D and 3D landmarks.
 */
export function getFingerCurlAngle(landmarks: readonly Pt[], fingerIndex: number): number {
  const mcpIdx = MCP_INDICES[fingerIndex];
  const pipIdx = PIP_INDICES[fingerIndex];
  const dipIdx = DIP_INDICES[fingerIndex];

  const v1 = normalize(subtract(landmarks[mcpIdx], landmarks[pipIdx]));
  const v2 = normalize(subtract(landmarks[dipIdx], landmarks[pipIdx]));
  return Math.acos(clamp(dot(v1, v2), -1, 1)) * (180 / Math.PI);
}

/** Classifies a single finger's curl at the PIP joint: EXTENDED, PARTIAL, or CURLED. */
export function getFingerCurl(landmarks: readonly Pt[], fingerIndex: number): FingerCurl {
  const angle = getFingerCurlAngle(landmarks, fingerIndex);
  if (angle > CURL_EXTENDED_DEG) return "EXTENDED";
  if (angle < CURL_CURLED_DEG) return "CURLED";
  return "PARTIAL";
}

/**
 * Classifies all 4 fingers [Index, Middle, Ring, Pinky] with ±7° Schmitt
 * hysteresis when `prev` is provided so micro-jitter near 95° / 155° does not
 * repeatedly flip states and reset the 140ms chord hold timer.
 */
export function classifyFingerCurls(
  landmarks: readonly Pt[],
  prev?: FingerStates,
): { curls: FingerStates; angles: [number, number, number, number] } {
  const angles: [number, number, number, number] = [
    getFingerCurlAngle(landmarks, 0),
    getFingerCurlAngle(landmarks, 1),
    getFingerCurlAngle(landmarks, 2),
    getFingerCurlAngle(landmarks, 3),
  ];

  const curls = angles.map((angle, i): FingerCurl => {
    const last = prev?.[i];
    if (last === "EXTENDED") {
      if (angle < CURL_CURLED_DEG - CURL_HYSTERESIS_DEG) return "CURLED";
      if (angle < CURL_EXTENDED_DEG - CURL_HYSTERESIS_DEG) return "PARTIAL";
      return "EXTENDED";
    }
    if (last === "CURLED") {
      if (angle > CURL_EXTENDED_DEG + CURL_HYSTERESIS_DEG) return "EXTENDED";
      if (angle > CURL_CURLED_DEG + CURL_HYSTERESIS_DEG) return "PARTIAL";
      return "CURLED";
    }
    if (last === "PARTIAL") {
      if (angle > CURL_EXTENDED_DEG + CURL_HYSTERESIS_DEG * 0.5) return "EXTENDED";
      if (angle < CURL_CURLED_DEG - CURL_HYSTERESIS_DEG * 0.5) return "CURLED";
      return "PARTIAL";
    }
    if (angle > CURL_EXTENDED_DEG) return "EXTENDED";
    if (angle < CURL_CURLED_DEG) return "CURLED";
    return "PARTIAL";
  }) as FingerStates;

  return { curls, angles };
}

/**
 * Measures thumb lateral abduction angle relative to the radial palm axis
 * (CMC→Index MCP), verified outward from the pinky knuckle so a thumb folded
 * *across* the palm is always classified as "CURLED" regardless of handedness.
 */
export function getThumbState(landmarks: readonly Pt[]): ThumbState {
  const thumbVec = normalize(subtract(landmarks[4], landmarks[1]));
  const palmRadial = normalize(subtract(landmarks[5], landmarks[1]));
  const abductionDeg = Math.acos(clamp(dot(thumbVec, palmRadial), -1, 1)) * (180 / Math.PI);

  const span = Math.max(1e-6, dist(landmarks[5], landmarks[17]));
  const scale = Math.max(1e-6, dist(landmarks[0], landmarks[9]));
  const tipToPinky = dist(landmarks[4], landmarks[17]);
  const tipToIndex = dist(landmarks[4], landmarks[5]);

  // Also check thumb IP straightness so a sharply hooked thumb reads as CURLED.
  const ipV1 = normalize(subtract(landmarks[2], landmarks[3]));
  const ipV2 = normalize(subtract(landmarks[4], landmarks[3]));
  const ipDeg = Math.acos(clamp(dot(ipV1, ipV2), -1, 1)) * (180 / Math.PI);

  const outsidePalm = tipToPinky > span * 1.12 && tipToIndex > scale * 0.36;
  return outsidePalm && abductionDeg >= 26 && ipDeg >= 125 ? "EXTENDED" : "CURLED";
}

/** True when the fret hand is oriented flat / wrist facing down (for palm mute). */
export function isWristFacingDown(landmarks: readonly Pt[], m: HandMetrics): boolean {
  const scale = Math.max(m.scale, 1);
  // In screen coordinates (+y downward), a flat or downward-angled palm has
  // middle MCP level with or below the wrist (not held straight upward).
  const flatOrDown = landmarks[9].y >= landmarks[0].y - scale * 0.45;
  const fingerTipsBelowWrist =
    (landmarks[8].y + landmarks[12].y + landmarks[16].y + landmarks[20].y) * 0.25 >=
    landmarks[0].y - scale * 0.38;
  return flatOrDown && fingerTipsBelowWrist;
}

/** A fully open, settled hand — used to release transient state. */
export function isRelaxedHand(m: HandMetrics) {
  return m.ext.every((e) => e > 0.55) && m.clarity > 0.55;
}

/**
 * Strumming-hand flat-palm gesture for palm mute (Step 7):
 * All four fingers extended relatively straight and held together (not splayed wide).
 */
export function isFlatPalmMute(lm: Pt[], m: HandMetrics): boolean {
  if (!m.ext.every((e) => e > 0.64) || m.clarity < 0.54) return false;
  const scale = Math.max(m.scale, 1);
  // Adjacent fingertip spread stays compact like a flat palm resting near the bridge.
  const adjacentGap =
    (dist(lm[8], lm[12]) + dist(lm[12], lm[16]) + dist(lm[16], lm[20])) / (3 * scale);
  // Ensure fingers are aligned across the palm rather than staggered in a strumming claw.
  const tipSpan = dist(lm[8], lm[20]) / scale;
  return adjacentGap < 0.46 && tipSpan < 1.25;
}

/**
 * Strumming-hand closed-fist gesture for immediate full mute (Step 8):
 * All four fingers firmly curled into the palm with the thumb tucked inward.
 */
export function isClosedFist(lm: Pt[], m: HandMetrics): boolean {
  if (!m.ext.every((e) => e < 0.25) || m.clarity < 0.64) return false;
  const scale = Math.max(m.scale, 1);
  const tipsPackedToPalm =
    (dist(lm[8], m.palm) + dist(lm[12], m.palm) + dist(lm[16], m.palm) + dist(lm[20], m.palm)) /
      (4 * scale) <
    0.62;
  const thumbTucked =
    dist(lm[4], lm[9]) < scale * 0.74 || dist(lm[4], lm[6]) < scale * 0.65;
  return tipsPackedToPalm && thumbTucked;
}

/**
 * One Euro Filter (Casiez et al., 2012) for jitter-free, low-latency tracking.
 * Applied in normalized [0, 1] landmark space so tuning is resolution-independent.
 */
function oneEuroAlpha(dtSec: number, cutoffHz: number): number {
  const r = 2 * Math.PI * cutoffHz * dtSec;
  return r / (r + 1);
}

export class OneEuroFilter {
  private xPrev = 0;
  private dxPrev = 0;
  private tPrev: number | null = null;
  private readonly minCutoff: number;
  private readonly beta: number;
  private readonly dCutoff: number;

  constructor(minCutoff = 1.2, beta = 10.0, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
  }

  reset() {
    this.tPrev = null;
  }

  filter(x: number, tMs: number): number {
    if (this.tPrev === null) {
      this.xPrev = x;
      this.dxPrev = 0;
      this.tPrev = tMs;
      return x;
    }
    const dt = (tMs - this.tPrev) / 1000;
    if (dt <= 0) return this.xPrev;
    // Reset across large tracking dropouts so landmarks never drag from stale positions.
    if (dt > 0.25) {
      this.xPrev = x;
      this.dxPrev = 0;
      this.tPrev = tMs;
      return x;
    }
    const aD = oneEuroAlpha(dt, this.dCutoff);
    const dx = (x - this.xPrev) / dt;
    const dxHat = this.dxPrev + aD * (dx - this.dxPrev);
    const cutoff = this.minCutoff + this.beta * Math.abs(dxHat);
    const a = oneEuroAlpha(dt, cutoff);
    const xHat = this.xPrev + a * (x - this.xPrev);
    this.xPrev = xHat;
    this.dxPrev = dxHat;
    this.tPrev = tMs;
    return xHat;
  }
}

export class HandLandmarkFilter {
  private readonly fx: OneEuroFilter[];
  private readonly fy: OneEuroFilter[];
  private readonly fz: OneEuroFilter[];

  constructor(minCutoff = 1.2, beta = 10.0, dCutoff = 1.0) {
    this.fx = Array.from({ length: 21 }, () => new OneEuroFilter(minCutoff, beta, dCutoff));
    this.fy = Array.from({ length: 21 }, () => new OneEuroFilter(minCutoff, beta, dCutoff));
    this.fz = Array.from({ length: 21 }, () => new OneEuroFilter(minCutoff, beta, dCutoff));
  }

  filter(raw: Pt[], tMs: number): Pt[] {
    return raw.map((q, i) => ({
      x: this.fx[i].filter(q.x, tMs),
      y: this.fy[i].filter(q.y, tMs),
      z: q.z !== undefined ? this.fz[i].filter(q.z, tMs) : undefined,
    }));
  }

  reset() {
    for (let i = 0; i < 21; i++) {
      this.fx[i].reset();
      this.fy[i].reset();
      this.fz[i].reset();
    }
  }
}