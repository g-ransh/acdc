import { useEffect, useRef, useState } from "react";
import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";
import type { GuitarEngine, Stroke } from "../lib/audio";
import {
  CHORD_CONFIDENCE_THRESHOLD,
  buildChordOutput,
  classifyFretGesture,
  detectFretZone,
  isRecognizableFretShape,
  rebindChordCoordinates,
  recomputeChordForTuning,
  withPalmMuteName,
  type ChordCandidate,
  type ChordNamingMode,
  type ConfirmedChord,
  type FretZone,
} from "../lib/music";
import {
  HAND_BONES, HandLandmarkFilter, analyzeHand, clamp, classifyFingerCurls, computePalmAnchor, dist,
  fretSideFor, getThumbState, handednessFromFretSide, isClosedFist, isFlatPalmMute,
  isWristFacingDown, strumSideFor,
  type FingerStates, type HandMetrics, type Handedness, type Pt, type Side, type ThumbState,
} from "../lib/gestures";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm";
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

let landmarkerPromise: Promise<HandLandmarker> | null = null;

function loadLandmarker(): Promise<HandLandmarker> {
  if (!landmarkerPromise) {
    landmarkerPromise = (async () => {
      const vision = await FilesetResolver.forVisionTasks(WASM_URL);
      const common = {
        runningMode: "VIDEO" as const,
        numHands: 2,
        minHandDetectionConfidence: 0.6,
        minHandPresenceConfidence: 0.6,
        minTrackingConfidence: 0.6,
      };
      try {
        return await HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
          ...common,
        });
      } catch {
        return await HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: MODEL_URL, delegate: "CPU" },
          ...common,
        });
      }
    })();
    landmarkerPromise.catch(() => { landmarkerPromise = null; });
  }
  return landmarkerPromise;
}

/** Normalised camera coords -> mirrored canvas px (object-cover + CSS mirror, preserving 3D z scale). */
function makeMapper(vw: number, vh: number, W: number, H: number) {
  const s = Math.max(W / vw, H / vh);
  const ox = (W - vw * s) / 2;
  const oy = (H - vh * s) / 2;
  return (q: Pt): Pt => ({
    x: W - (q.x * vw * s + ox),
    y: q.y * vh * s + oy,
    z: q.z !== undefined ? q.z * vw * s : undefined,
  });
}

function lerp(current: number, target: number, alpha: number): number {
  return current + (target - current) * alpha;
}

function wrapAngle(rad: number): number {
  let a = rad;
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

function median(values: readonly number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const n = sorted.length;
  if (n === 0) return 0;
  return n % 2 === 1 ? sorted[(n - 1) >> 1] : (sorted[(n >> 1) - 1] + sorted[n >> 1]) * 0.5;
}

const STRINGS = 6;
const FRET_COUNT = 24;
const REF_CANVAS_WIDTH = 1280;
const SCALE_STORAGE_KEY = "airfret_guitar_scale";
const DEFAULT_IDLE_SCALE = 0.86;
const MIN_SCALE = 0.35;
const MAX_SCALE = 2.2;

// ── SECTION 2: Fixed SG electric guitar proportions (at 1280px reference width) ──
// Immutable identity constants — NEVER mutated at runtime.
export const GUITAR_CONSTANTS = Object.freeze({
  TOTAL_LENGTH_PX: 820,
  NECK_LENGTH_PX: 451,
  NUT_WIDTH_PX: 48,
  BODY_JOIN_WIDTH_PX: 60,
  HEADSTOCK_LENGTH_PX: 148,
  BODY_LENGTH_PX: 369,
  BODY_MAX_WIDTH_PX: 296,
  TOTAL_STRING_SPREAD_PX: 72,
  STRING_SPACING_PX: 14.4,
  ASPECT_RATIO: 820 / 296,
});

type GuitarConstants = typeof GUITAR_CONSTANTS;

// Precomputed reference frozen arrays (at 1280px, resolutionScale = 1)
function computeFretPositions(neckLengthPx: number): readonly number[] {
  const arr: number[] = [];
  for (let n = 0; n <= FRET_COUNT; n++) {
    arr.push(neckLengthPx * (1 - 1 / Math.pow(2, n / 12)));
  }
  return Object.freeze(arr);
}

function computeStringPixelY(totalSpreadPx: number, spacingPx: number): readonly number[] {
  const arr = new Array<number>(STRINGS);
  arr[5] = -totalSpreadPx / 2;                   // high e
  arr[4] = -totalSpreadPx / 2 + spacingPx * 1;   // B
  arr[3] = -totalSpreadPx / 2 + spacingPx * 2;   // G
  arr[2] = -totalSpreadPx / 2 + spacingPx * 3;   // D
  arr[1] = -totalSpreadPx / 2 + spacingPx * 4;   // A
  arr[0] = +totalSpreadPx / 2;                   // low E
  return Object.freeze(arr);
}

function buildRuntimeGeometry(resolutionScale: number) {
  const rs = Math.max(0.25, resolutionScale);
  const G = Object.freeze(
    Object.fromEntries(
      Object.entries(GUITAR_CONSTANTS).map(([k, v]) =>
        k === "ASPECT_RATIO" ? [k, v] : [k, v * rs],
      ),
    ) as GuitarConstants,
  );
  const fretPositions = computeFretPositions(G.NECK_LENGTH_PX);
  const stringPixelY = computeStringPixelY(G.TOTAL_STRING_SPREAD_PX, G.STRING_SPACING_PX);
  return { rs, G, fretPositions, stringPixelY };
}

type RuntimeGeometry = ReturnType<typeof buildRuntimeGeometry>;

// Reference hardware X positions (at 1280px ref, scaled strictly by `rs`)
const REF_BRIDGE_X = 608;
const REF_TAILPIECE_X = 656;
const REF_HUMBUCKER_XS = Object.freeze([466, 536]);
const REF_KNOBS: ReadonlyArray<readonly [number, number]> = Object.freeze([
  [654, 78],
  [700, 68],
  [680, 108],
  [726, 98],
]);
// 3+3 headstock tuning posts matching stringPixelY[0..5] with zero string crossover
const REF_TUNER_POSTS: ReadonlyArray<{ x: number; y: number; buttonY: number }> = Object.freeze([
  { x: -38, y: 23, buttonY: 46 },    // string 0 (low E, bottom)
  { x: -76, y: 26, buttonY: 49 },    // string 1 (A)
  { x: -114, y: 29, buttonY: 52 },   // string 2 (D)
  { x: -114, y: -29, buttonY: -52 }, // string 3 (G)
  { x: -76, y: -26, buttonY: -49 },  // string 4 (B)
  { x: -38, y: -23, buttonY: -46 },  // string 5 (high e, top)
]);

const MARKER_FRET_SET = new Set([3, 5, 7, 9, 12, 15, 17, 19, 24]);
const SINGLE_DOT_FRETS = [3, 5, 7, 9, 15, 17, 19] as const;
const DOUBLE_DOT_FRETS = [12, 24] as const;

// ── Calibration countdown constants (Sections 3 & 4) ────────────────────────
const CALIB_DURATION_MS = 3000;
const CALIB_SAMPLE_INTERVAL_MS = 100;
const RESIZE_RECALIB_DEBOUNCE_MS = 280;

// ── String vibration (Tone.js synced) ───────────────────────────────────────
const VISUAL_STRING_HZ: readonly number[] = [1.4, 1.8, 2.2, 2.8, 3.4, 4.2];
const NORMAL_DECAY_SEC = 1.8;
const PALM_MUTE_DECAY_SEC = 0.08;
const AMPLITUDE_RATIO = 0.32;
const AMPLITUDE_STOP_PX = 0.3;

// ── String colors & gauges ──────────────────────────────────────────────────
const REST_COLOR = "rgba(200, 200, 220, 0.6)";
const ACTIVE_CANVAS_FILTER = "drop-shadow(0 0 3px #FFB300)";
const WOUND_BASE_WIDTH = 2.5;
const PLAIN_BASE_WIDTH = 1.2;

// ── Tier 1: Chord detection (fretting hand) ─────────────────────────────────
const CHORD_HOLD_MS = 140;
const CHORD_GRACE_MS = 800;

// ── Tier 2: Strum detection (strumming hand) ────────────────────────────────
const STRUM_MIN_VELOCITY = 0.010;      // string spacings per ms
const STRUM_VERTICAL_RATIO = 2.5;      // |dy| > 2.5 * |dx|
const STRING_HIT_PADDING_RATIO = 0.42; // 42% padding each side = 84% coverage, 16% dead zone
const CHORD_STRUM_WINDOW_MS = 80;      // 3+ strings within 80ms = chord strum
const SINGLE_STRING_WINDOW_MS = 30;    // 1 string + 30ms idle = single pluck
const CHORD_CHANGE_STRUM_GRACE_MS = 60;
const STRUM_VELOCITY_DEADZONE = 0.004; // normalized units/ms — below this = ignored
const STRUM_VELOCITY_MAX = 0.035;      // normalized units/ms — above this = full volume
const STRUM_GAP_MS = 100;
const STROKE_IDLE_MS = 150;
const PALM_MUTE_HOLD_MS = 65;
const FIST_MUTE_HOLD_MS = 65;

const FRET_FILTER_PARAMS = { minCutoff: 2.4, beta: 0.12, dCutoff: 1.0 } as const;
const STRUM_FILTER_PARAMS = { minCutoff: 1.8, beta: 0.85, dCutoff: 1.0 } as const;

function normalizeStrumVelocity(rawVelocity: number): number {
  if (rawVelocity < STRUM_VELOCITY_DEADZONE) return 0;
  const t =
    (rawVelocity - STRUM_VELOCITY_DEADZONE) /
    (STRUM_VELOCITY_MAX - STRUM_VELOCITY_DEADZONE);
  const clamped = Math.min(t, 1.0);
  return clamped * clamped;
}

// ── Transform smoothing (Section 5: position & rotation ONLY; scale is locked) ─
const ANGLE_EMA_ALPHA = 0.12;
const POS_EMA_ALPHA = 0.18;
const MAX_TILT_RAD = (35 * Math.PI) / 180;

// ── Anatomical palm anchor & perpendicular neck offset defaults ─────────────
export const DEFAULT_PALM_OFFSET_RATIO = 0.40;
export const DEFAULT_NECK_PERP_OFFSET = 0.8; // × G.STRING_SPACING_PX

export const HANDEDNESS_STORAGE_KEY = "airfret_handedness";
export const DEBUG_STORAGE_KEY = "airfret_debug";
export const PALM_OFFSET_STORAGE_KEY = "airfret_palm_offset_ratio";
export const NECK_PERP_STORAGE_KEY = "airfret_neck_perp_offset";

/**
 * Unit vector perpendicular to the neck axis pointing toward the finger side
 * (visually upward on screen) for both right-handed and left-handed angles.
 * Negative multiplier moves toward the thumb side (below the neck visually).
 */
function neckPerpVector(guitarAngle: number): Pt {
  const flipped = Math.cos(guitarAngle) < 0;
  const perpAngle = flipped ? guitarAngle + Math.PI / 2 : guitarAngle - Math.PI / 2;
  return { x: Math.cos(perpAngle), y: Math.sin(perpAngle) };
}

export type NeckState = {
  spacing: number | null;
  length: number;
  scale: number;
  locked: boolean;
  calibrating: boolean;
};

export type PreviewChord = { label: string; frets: readonly number[]; untilMs: number } | null;

export type StageProps = {
  engine: GuitarEngine;
  active: boolean;
  swapHands: boolean;
  showSkeleton: boolean;
  /** Ratio along wrist -> MCP cluster center for nutPoint & bridgePoint (0.0–1.0, default 0.40). */
  palmOffsetRatio?: number;
  /** Perpendicular neck offset multiplier (× STRING_SPACING_PX, -3.0–3.0, default 0.8). */
  neckPerpOffset?: number;
  /** Null until first recognizable fret shape auto-detects and stores in localStorage. */
  handedness: Handedness | null;
  onHandedness: (handedness: Handedness) => void;
  /** Optional short-lived chord preview (e.g. Settings → Sound check → Strum). */
  previewChord?: PreviewChord;
  /** Increment to trigger the 3-second median recalibration countdown. */
  recalibrate: number;
  /** Emits the full pixel-space ConfirmedChord object (Section A), or null when silent/muted. */
  onChord: (chord: ConfirmedChord | null, specialGesture?: "mute" | null) => void;
  /** Optional song-mode chord matcher listener (Prompt 7 hook). */
  onSongChordMatch?: (chord: ConfirmedChord | null) => void;
  onRoles: (fret: Side | null, strum: Side | null) => void;
  onStrum: (chordName: string | null, stroke: Stroke, intensity: number) => void;
  onNeck: (state: NeckState) => void;
};

type GuitarState = {
  x: number;
  y: number;
  angle: number;
  facing: 1 | -1;
  scale: number;
  calibrated: boolean;
  poseInitialized: boolean;
};

type CalibrationUI = {
  active: boolean;
  secondsLeft: number;
  progress: number; // 0..1
  samples: number;
  waitingForHands: boolean;
  canCancel: boolean;
  reason: string | null;
};

type Live = {
  lm: Pt[];
  m: HandMetrics;
  curls: FingerStates;
  angles: [number, number, number, number];
  thumb: ThumbState;
  wristDown: boolean;
  speed: number;
  side: Side;
};

type Contact = {
  prev: { x: number; y: number; t: number } | null;
  side: number[];
};

type StrumBufferEntry = {
  stringIndex: number;
  direction: Stroke;
  timestamp: number;
  intensity: number;
  audioTime: number;
};

type StrumTracker = {
  index: Contact;
  wrist: Contact;
  strokeId: number;
  strokeDir: number;
  strokeFastAt: number;
  stringStroke: number[];
  strumBuffer: StrumBufferEntry[];
  strumStartTime: number;
};

type Sample = { c: Contact; dx: number; dy: number; dt: number; gx: number; gy: number; speed: number };

type StringState = {
  active: boolean;
  amplitude: number; // local G pixels
  decayRate: number; // seconds
  frequency: number; // Hz (visual oscillation)
  phase: number;     // radians
  startTime: number; // performance.now()
};

function createIdleStrings(): StringState[] {
  return Array.from({ length: STRINGS }, (_, i) => ({
    active: false,
    amplitude: 0,
    decayRate: NORMAL_DECAY_SEC,
    frequency: VISUAL_STRING_HZ[i],
    phase: 0,
    startTime: 0,
  }));
}

function loadSavedScale(): number | null {
  try {
    const raw = localStorage.getItem(SCALE_STORAGE_KEY);
    if (!raw) return null;
    const saved = parseFloat(raw);
    if (!isNaN(saved) && isFinite(saved) && saved >= MIN_SCALE && saved <= MAX_SCALE) {
      return saved;
    }
  } catch {
    // Ignore storage access restrictions
  }
  return null;
}

function saveScale(scale: number): void {
  try {
    localStorage.setItem(SCALE_STORAGE_KEY, scale.toString());
  } catch {
    // Ignore storage access restrictions
  }
}

/**
 * Traces the asymmetric SG / Les Paul hybrid silhouette in exact `GUITAR_CONSTANTS`
 * pixel dimensions scaled by `rs`:
 *   neck join x = 451, tail end x = 820 (TOTAL_LENGTH_PX),
 *   widest bouts y = -148..+148 (BODY_MAX_WIDTH_PX = 296, aspect ratio 820/296 ≈ 2.77).
 */
function traceBodyOuter(ctx: CanvasRenderingContext2D, rs: number) {
  const s = (v: number) => v * rs;
  ctx.beginPath();
  ctx.moveTo(s(446), s(-22));
  ctx.bezierCurveTo(s(452), s(-58), s(426), s(-58), s(402), s(-88));
  ctx.bezierCurveTo(s(420), s(-118), s(458), s(-132), s(494), s(-123));
  ctx.bezierCurveTo(s(524), s(-115), s(532), s(-86), s(554), s(-84));
  ctx.bezierCurveTo(s(594), s(-81), s(624), s(-148), s(684), s(-148));
  ctx.bezierCurveTo(s(752), s(-148), s(812), s(-102), s(820), s(2));
  ctx.bezierCurveTo(s(826), s(106), s(756), s(148), s(674), s(148));
  ctx.bezierCurveTo(s(616), s(148), s(586), s(88), s(548), s(86));
  ctx.bezierCurveTo(s(516), s(84), s(468), s(120), s(426), s(86));
  ctx.bezierCurveTo(s(450), s(58), s(462), s(56), s(454), s(22));
  ctx.closePath();
}

function traceBodyBevel(ctx: CanvasRenderingContext2D, rs: number) {
  const s = (v: number) => v * rs;
  ctx.beginPath();
  ctx.moveTo(s(456), s(-19));
  ctx.bezierCurveTo(s(460), s(-49), s(438), s(-52), s(420), s(-82));
  ctx.bezierCurveTo(s(436), s(-104), s(466), s(-114), s(496), s(-107));
  ctx.bezierCurveTo(s(524), s(-100), s(536), s(-72), s(558), s(-70));
  ctx.bezierCurveTo(s(598), s(-68), s(630), s(-131), s(684), s(-131));
  ctx.bezierCurveTo(s(742), s(-131), s(796), s(-89), s(803), s(2));
  ctx.bezierCurveTo(s(809), s(93), s(746), s(131), s(674), s(131));
  ctx.bezierCurveTo(s(622), s(131), s(592), s(74), s(552), s(72));
  ctx.bezierCurveTo(s(520), s(70), s(476), s(101), s(444), s(80));
  ctx.bezierCurveTo(s(462), s(56), s(468), s(50), s(462), s(19));
  ctx.closePath();
}

function tracePickguard(ctx: CanvasRenderingContext2D, rs: number) {
  const s = (v: number) => v * rs;
  ctx.beginPath();
  ctx.moveTo(s(454), s(20));
  ctx.bezierCurveTo(s(456), s(42), s(448), s(58), s(442), s(70));
  ctx.bezierCurveTo(s(472), s(86), s(510), s(66), s(548), s(68));
  ctx.bezierCurveTo(s(574), s(70), s(590), s(74), s(596), s(54));
  ctx.lineTo(s(596), s(33));
  ctx.lineTo(s(460), s(33));
  ctx.lineTo(s(460), s(-33));
  ctx.lineTo(s(520), s(-33));
  ctx.bezierCurveTo(s(514), s(-54), s(494), s(-70), s(466), s(-66));
  ctx.bezierCurveTo(s(452), s(-64), s(450), s(-44), s(454), s(-20));
  ctx.closePath();
}

function traceHeadstockOuter(ctx: CanvasRenderingContext2D, rs: number) {
  const s = (v: number) => v * rs;
  ctx.beginPath();
  ctx.moveTo(0, s(-18));
  ctx.lineTo(s(-22), s(-27));
  ctx.lineTo(s(-124), s(-40));
  ctx.lineTo(s(-148), s(-28)); // exact -HEADSTOCK_LENGTH_PX
  ctx.lineTo(s(-133), s(-8));
  ctx.lineTo(s(-143), 0);
  ctx.lineTo(s(-133), s(8));
  ctx.lineTo(s(-148), s(28));
  ctx.lineTo(s(-124), s(40));
  ctx.lineTo(s(-22), s(27));
  ctx.lineTo(0, s(18));
  ctx.closePath();
}

function traceHeadstockBevel(ctx: CanvasRenderingContext2D, rs: number) {
  const s = (v: number) => v * rs;
  ctx.beginPath();
  ctx.moveTo(s(-6), s(-15.5));
  ctx.lineTo(s(-24), s(-23));
  ctx.lineTo(s(-119), s(-35));
  ctx.lineTo(s(-139), s(-24.5));
  ctx.lineTo(s(-126), s(-8));
  ctx.lineTo(s(-134), 0);
  ctx.lineTo(s(-126), s(8));
  ctx.lineTo(s(-139), s(24.5));
  ctx.lineTo(s(-119), s(35));
  ctx.lineTo(s(-24), s(23));
  ctx.lineTo(s(-6), s(15.5));
  ctx.closePath();
}

function makeChromeGrad(ctx: CanvasRenderingContext2D, y0: number, y1: number) {
  const g = ctx.createLinearGradient(0, y0, 0, y1);
  g.addColorStop(0, "#656b77");
  g.addColorStop(0.22, "#e5ebf3");
  g.addColorStop(0.48, "#858d9b");
  g.addColorStop(0.76, "#d2dae4");
  g.addColorStop(1, "#4c525d");
  return g;
}

/**
 * SECTION 7: Draws the complete static SG / Les Paul hybrid guitar once onto an
 * offscreen canvas at scale = 1 using frozen `G` pixel constants.
 * NEVER called during hand movement — only on startup, calibration, recalibration, or resize.
 */
function paintStaticGuitarOffscreen(
  offscreen: HTMLCanvasElement,
  geom: RuntimeGeometry,
  bakeRes: number,
) {
  const { rs, G, fretPositions, stringPixelY } = geom;
  const s = (v: number) => v * rs;

  const pad = s(36);
  const minX = -G.HEADSTOCK_LENGTH_PX - s(10) - pad;
  const maxX = G.TOTAL_LENGTH_PX + s(12) + pad;
  const maxY = G.BODY_MAX_WIDTH_PX * 0.5 + s(10) + pad;
  const minY = -maxY;
  const offW = maxX - minX;
  const offH = maxY - minY;

  offscreen.width = Math.max(1, Math.ceil(offW * bakeRes));
  offscreen.height = Math.max(1, Math.ceil(offH * bakeRes));

  const ctx = offscreen.getContext("2d")!;
  ctx.setTransform(bakeRes, 0, 0, bakeRes, -minX * bakeRes, -minY * bakeRes);
  ctx.clearRect(minX, minY, offW, offH);
  ctx.lineJoin = "round";
  ctx.lineCap = "round";

  const neckHalfW = (gx: number) => {
    const t = clamp(gx / G.NECK_LENGTH_PX, 0, 1);
    return (G.NUT_WIDTH_PX + (G.BODY_JOIN_WIDTH_PX - G.NUT_WIDTH_PX) * t) * 0.5;
  };

  // ── 1. #guitar-body (with pre-baked drop shadow for zero per-frame blur cost) ─
  ctx.save();
  ctx.shadowColor = "rgba(0, 0, 0, 0.58)";
  ctx.shadowBlur = s(22);
  ctx.shadowOffsetY = s(10);
  const bodyFill = ctx.createRadialGradient(s(610), s(-14), s(16), s(625), 0, s(265));
  bodyFill.addColorStop(0, "rgba(66, 26, 44, 0.92)");
  bodyFill.addColorStop(0.48, "rgba(31, 19, 29, 0.90)");
  bodyFill.addColorStop(0.84, "rgba(16, 16, 22, 0.92)");
  bodyFill.addColorStop(1, "rgba(9, 9, 13, 0.95)");
  traceBodyOuter(ctx, rs);
  ctx.fillStyle = bodyFill;
  ctx.fill();
  ctx.restore();

  traceBodyOuter(ctx, rs);
  ctx.strokeStyle = "rgba(222, 228, 240, 0.36)";
  ctx.lineWidth = s(2.0);
  ctx.stroke();

  // Carved bevel + satin sheen
  const sheen = ctx.createLinearGradient(s(410), s(-140), s(810), s(140));
  sheen.addColorStop(0, "rgba(255, 255, 255, 0.20)");
  sheen.addColorStop(0.38, "rgba(255, 255, 255, 0.02)");
  sheen.addColorStop(0.72, "rgba(216, 228, 245, 0.06)");
  sheen.addColorStop(1, "rgba(255, 255, 255, 0.16)");
  traceBodyBevel(ctx, rs);
  ctx.fillStyle = sheen;
  ctx.fill();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.14)";
  ctx.lineWidth = s(1.1);
  ctx.stroke();

  // Horn chamfer ridges
  ctx.strokeStyle = "rgba(255, 255, 255, 0.24)";
  ctx.lineWidth = s(1.2);
  ctx.beginPath();
  ctx.moveTo(s(402), s(-88)); ctx.lineTo(s(420), s(-82));
  ctx.moveTo(s(426), s(86)); ctx.lineTo(s(444), s(80));
  ctx.stroke();

  // Dark smoked batwing-hybrid pickguard
  tracePickguard(ctx, rs);
  ctx.fillStyle = "rgba(9, 10, 14, 0.56)";
  ctx.fill();
  ctx.strokeStyle = "rgba(220, 226, 238, 0.18)";
  ctx.lineWidth = s(1.0);
  ctx.stroke();

  // Strap pins
  ctx.fillStyle = makeChromeGrad(ctx, s(-5), s(9));
  ctx.beginPath();
  ctx.roundRect(s(819), s(-3), s(7), s(10), s(2));
  ctx.fill();
  ctx.beginPath();
  ctx.arc(s(402), s(-88), s(2.8), 0, Math.PI * 2);
  ctx.fill();

  // 4 knurled speed knobs (2 Vol, 2 Tone)
  for (const [kx, ky] of REF_KNOBS) {
    const x = s(kx), y = s(ky);
    ctx.fillStyle = "rgba(0, 0, 0, 0.45)";
    ctx.beginPath();
    ctx.arc(x, y + s(1.2), s(12), 0, Math.PI * 2);
    ctx.fill();

    const kg = ctx.createRadialGradient(x - s(2.5), y - s(2.5), s(1), x, y, s(10.5));
    kg.addColorStop(0, "#4f5563");
    kg.addColorStop(0.55, "#191b22");
    kg.addColorStop(1, "#090a0d");
    ctx.fillStyle = kg;
    ctx.strokeStyle = "rgba(215, 222, 235, 0.38)";
    ctx.lineWidth = s(1.1);
    ctx.beginPath();
    ctx.arc(x, y, s(10), 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.strokeStyle = "rgba(255, 255, 255, 0.18)";
    ctx.lineWidth = s(0.8);
    ctx.beginPath();
    ctx.arc(x, y, s(5.2), 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = "#d5dde8";
    ctx.lineWidth = s(1.1);
    ctx.beginPath();
    ctx.moveTo(x, y - s(5.2));
    ctx.lineTo(x, y - s(9.2));
    ctx.stroke();
  }

  // 3-way pickup toggle switch
  {
    const tx = s(748), ty = s(60);
    ctx.fillStyle = "#111218";
    ctx.strokeStyle = "rgba(220, 226, 238, 0.42)";
    ctx.lineWidth = s(1.0);
    ctx.beginPath();
    ctx.arc(tx, ty, s(10.5), 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = makeChromeGrad(ctx, ty - s(5.5), ty + s(5.5));
    ctx.beginPath();
    ctx.arc(tx, ty, s(5.2), 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#dce2eb";
    ctx.beginPath();
    ctx.arc(tx - s(2.2), ty - s(2.2), s(2.9), 0, Math.PI * 2);
    ctx.fill();
  }

  // Output jack plate
  {
    const jx = s(766), jy = s(96);
    ctx.fillStyle = makeChromeGrad(ctx, jy - s(6.5), jy + s(6.5));
    ctx.beginPath();
    ctx.arc(jx, jy, s(6.8), 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#090a0d";
    ctx.beginPath();
    ctx.arc(jx, jy, s(3.4), 0, Math.PI * 2);
    ctx.fill();
  }

  // ── 2. #guitar-headstock (3+3 beveled headstock & tuning machines) ───────────
  for (const tp of REF_TUNER_POSTS) {
    const isTop = tp.buttonY < 0;
    const x = s(tp.x);
    const by = s(tp.buttonY);
    const cg = makeChromeGrad(ctx, by - s(6), by + s(6));
    ctx.fillStyle = cg;
    ctx.fillRect(x - s(2.4), isTop ? by + s(2) : by - s(16), s(4.8), s(14));
    ctx.beginPath();
    ctx.roundRect(x - s(8.5), by - s(4.5), s(17), s(9), s(3.2));
    ctx.fill();
    ctx.strokeStyle = "rgba(12, 14, 18, 0.65)";
    ctx.lineWidth = s(0.8);
    ctx.stroke();
  }

  ctx.save();
  ctx.shadowColor = "rgba(0, 0, 0, 0.52)";
  ctx.shadowBlur = s(14);
  ctx.shadowOffsetY = s(6);
  const hsGrad = ctx.createLinearGradient(s(-148), s(-40), 0, s(40));
  hsGrad.addColorStop(0, "rgba(24, 25, 34, 0.95)");
  hsGrad.addColorStop(0.52, "rgba(14, 15, 21, 0.94)");
  hsGrad.addColorStop(1, "rgba(34, 25, 36, 0.94)");
  traceHeadstockOuter(ctx, rs);
  ctx.fillStyle = hsGrad;
  ctx.fill();
  ctx.restore();

  traceHeadstockOuter(ctx, rs);
  ctx.strokeStyle = "rgba(220, 224, 236, 0.36)";
  ctx.lineWidth = s(1.7);
  ctx.stroke();

  traceHeadstockBevel(ctx, rs);
  ctx.strokeStyle = "rgba(255, 255, 255, 0.12)";
  ctx.lineWidth = s(0.95);
  ctx.stroke();

  // Bell truss-rod cover
  ctx.beginPath();
  ctx.moveTo(s(-5), s(-10));
  ctx.bezierCurveTo(s(-14), s(-10), s(-26), s(-6), s(-36), 0);
  ctx.bezierCurveTo(s(-26), s(6), s(-14), s(10), s(-5), s(10));
  ctx.closePath();
  ctx.fillStyle = "#0b0c10";
  ctx.fill();
  ctx.strokeStyle = "rgba(225, 230, 240, 0.32)";
  ctx.lineWidth = s(0.8);
  ctx.stroke();

  // Pearloid split-diamond crest
  const pearl = ctx.createLinearGradient(s(-110), s(-10), s(-70), s(10));
  pearl.addColorStop(0, "rgba(245, 248, 252, 0.88)");
  pearl.addColorStop(0.55, "rgba(199, 208, 223, 0.72)");
  pearl.addColorStop(1, "rgba(238, 242, 248, 0.85)");
  ctx.beginPath();
  ctx.moveTo(s(-106), 0);
  ctx.lineTo(s(-87), s(-9.5));
  ctx.lineTo(s(-68), 0);
  ctx.lineTo(s(-87), s(9.5));
  ctx.closePath();
  ctx.fillStyle = pearl;
  ctx.fill();
  ctx.beginPath();
  ctx.moveTo(s(-94), 0);
  ctx.lineTo(s(-87), s(-4));
  ctx.lineTo(s(-80), 0);
  ctx.lineTo(s(-87), s(4));
  ctx.closePath();
  ctx.fillStyle = "#10121a";
  ctx.fill();

  // Headstock tuning posts
  for (const tp of REF_TUNER_POSTS) {
    const px = s(tp.x), py = s(tp.y);
    ctx.fillStyle = makeChromeGrad(ctx, py - s(4.8), py + s(4.8));
    ctx.strokeStyle = "#0d0e14";
    ctx.lineWidth = s(0.8);
    ctx.beginPath();
    ctx.arc(px, py, s(4.8), 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#1a1d26";
    ctx.beginPath();
    ctx.arc(px, py, s(1.9), 0, Math.PI * 2);
    ctx.fill();
  }

  // ── 3. #guitar-neck (0 -> G.NECK_LENGTH_PX, NUT_WIDTH_PX -> BODY_JOIN_WIDTH_PX) ─
  const hwNut = G.NUT_WIDTH_PX * 0.5;
  const hwJoin = G.BODY_JOIN_WIDTH_PX * 0.5;
  ctx.save();
  ctx.shadowColor = "rgba(0, 0, 0, 0.45)";
  ctx.shadowBlur = s(12);
  ctx.shadowOffsetY = s(5);
  const wood = ctx.createLinearGradient(0, -hwJoin, 0, hwJoin);
  wood.addColorStop(0, "rgba(20, 17, 21, 0.94)");
  wood.addColorStop(0.28, "rgba(38, 27, 25, 0.92)");
  wood.addColorStop(0.5, "rgba(49, 34, 32, 0.92)");
  wood.addColorStop(0.72, "rgba(36, 25, 24, 0.92)");
  wood.addColorStop(1, "rgba(18, 16, 20, 0.95)");
  ctx.beginPath();
  ctx.moveTo(0, -hwNut);
  ctx.lineTo(G.NECK_LENGTH_PX, -hwJoin);
  ctx.lineTo(G.NECK_LENGTH_PX, hwJoin);
  ctx.lineTo(0, hwNut);
  ctx.closePath();
  ctx.fillStyle = wood;
  ctx.fill();
  ctx.restore();

  // Subtle wood grain streaks
  ctx.lineWidth = s(1.6);
  ctx.strokeStyle = "rgba(255, 255, 255, 0.035)";
  ctx.beginPath();
  ctx.moveTo(0, -hwNut * 0.48); ctx.lineTo(G.NECK_LENGTH_PX, -hwJoin * 0.48);
  ctx.moveTo(0, hwNut * 0.14); ctx.lineTo(G.NECK_LENGTH_PX, hwJoin * 0.14);
  ctx.stroke();
  ctx.strokeStyle = "rgba(0, 0, 0, 0.2)";
  ctx.beginPath();
  ctx.moveTo(0, hwNut * 0.56); ctx.lineTo(G.NECK_LENGTH_PX, hwJoin * 0.56);
  ctx.stroke();

  // Cream binding along top, bottom & body join
  ctx.strokeStyle = "rgba(232, 226, 214, 0.58)";
  ctx.lineWidth = s(1.9);
  ctx.beginPath();
  ctx.moveTo(0, -hwNut); ctx.lineTo(G.NECK_LENGTH_PX, -hwJoin);
  ctx.moveTo(0, hwNut); ctx.lineTo(G.NECK_LENGTH_PX, hwJoin);
  ctx.stroke();
  ctx.strokeStyle = "rgba(232, 226, 214, 0.35)";
  ctx.lineWidth = s(1.5);
  ctx.beginPath();
  ctx.moveTo(G.NECK_LENGTH_PX, -hwJoin); ctx.lineTo(G.NECK_LENGTH_PX, hwJoin);
  ctx.stroke();

  // Sculpted TUSQ / bone nut
  const nutHalfH = Math.max(hwNut, G.TOTAL_STRING_SPREAD_PX * 0.5) + s(1.8);
  const nutGrad = ctx.createLinearGradient(0, -nutHalfH, 0, nutHalfH);
  nutGrad.addColorStop(0, "#d8d0be");
  nutGrad.addColorStop(0.5, "#f8f4ea");
  nutGrad.addColorStop(1, "#c7bea9");
  ctx.fillStyle = nutGrad;
  ctx.strokeStyle = "rgba(20, 18, 16, 0.6)";
  ctx.lineWidth = s(0.7);
  ctx.beginPath();
  ctx.roundRect(s(-3.2), -nutHalfH, s(6.0), nutHalfH * 2, s(1.2));
  ctx.fill();
  ctx.stroke();

  // ── 4. #guitar-frets (frozen fretPositions 1..24 + pearloid inlays) ─────────
  for (let n = 1; n <= FRET_COUNT; n++) {
    const x = fretPositions[n];
    const hw = neckHalfW(x) - s(1.0);
    const isMarker = MARKER_FRET_SET.has(n);
    ctx.strokeStyle = isMarker ? "rgba(235, 240, 248, 0.62)" : "rgba(210, 216, 226, 0.35)";
    ctx.lineWidth = isMarker ? s(1.65) : s(1.15);
    ctx.beginPath();
    ctx.moveTo(x, -hw);
    ctx.lineTo(x, hw);
    ctx.stroke();
  }

  // Single inlay dots: 3, 5, 7, 9, 15, 17, 19
  for (const n of SINGLE_DOT_FRETS) {
    const cx = (fretPositions[n - 1] + fretPositions[n]) * 0.5;
    const r = s(n >= 15 ? 2.6 : 3.6);
    ctx.fillStyle = "rgba(232, 238, 248, 0.80)";
    ctx.strokeStyle = "rgba(18, 16, 20, 0.45)";
    ctx.lineWidth = s(0.6);
    ctx.beginPath();
    ctx.arc(cx, 0, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  // Double-dot octave inlays: frets 12 and 24
  for (const n of DOUBLE_DOT_FRETS) {
    const cx = (fretPositions[n - 1] + fretPositions[n]) * 0.5;
    const r = s(n === 24 ? 2.2 : 3.3);
    const dy = s(9.2);
    ctx.fillStyle = "rgba(232, 238, 248, 0.84)";
    ctx.strokeStyle = "rgba(18, 16, 20, 0.45)";
    ctx.lineWidth = s(0.6);
    for (const sign of [-1, 1]) {
      ctx.beginPath();
      ctx.arc(cx, sign * dy, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }

  // ── 5. #guitar-pickups (twin high-output humbuckers) ────────────────────────
  for (const rawPx of REF_HUMBUCKER_XS) {
    const px = s(rawPx);
    // Mounting ring
    ctx.fillStyle = "#0b0c10";
    ctx.strokeStyle = "rgba(210, 218, 232, 0.30)";
    ctx.lineWidth = s(1.0);
    ctx.beginPath();
    ctx.roundRect(px - s(4), s(-34), s(48), s(68), s(3));
    ctx.fill();
    ctx.stroke();

    // 4 corner screws
    ctx.fillStyle = "#bfc7d4";
    for (const [sx, sy] of [[px - s(1), s(-30.5)], [px + s(41), s(-30.5)], [px - s(1), s(30.5)], [px + s(41), s(30.5)]]) {
      ctx.beginPath();
      ctx.arc(sx, sy, s(1.2), 0, Math.PI * 2);
      ctx.fill();
    }

    // Twin coil bobbins
    for (const bx of [px + s(1.5), px + s(21.5)]) {
      const bg = ctx.createLinearGradient(bx, 0, bx + s(17), 0);
      bg.addColorStop(0, "#111218");
      bg.addColorStop(0.5, "#282c37");
      bg.addColorStop(1, "#0f1015");
      ctx.fillStyle = bg;
      ctx.strokeStyle = "rgba(255, 255, 255, 0.13)";
      ctx.lineWidth = s(0.75);
      ctx.beginPath();
      ctx.roundRect(bx, s(-27), s(17), s(54), s(3.8));
      ctx.fill();
      ctx.stroke();
    }

    // 12 metallic pole pieces aligned exactly under frozen stringPixelY[0..5]
    for (let i = 0; i < STRINGS; i++) {
      const sy = stringPixelY[i];
      for (const cx of [px + s(10), px + s(30)]) {
        ctx.fillStyle = makeChromeGrad(ctx, sy - s(2.1), sy + s(2.1));
        ctx.beginPath();
        ctx.arc(cx, sy, s(2.0), 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  // ── 6. #guitar-bridge (Tune-o-matic saddle bridge & stop-bar tailpiece) ────
  {
    const bx = s(REF_BRIDGE_X);
    ctx.fillStyle = makeChromeGrad(ctx, s(-33), s(33));
    ctx.strokeStyle = "rgba(12, 14, 18, 0.78)";
    ctx.lineWidth = s(1.0);
    ctx.beginPath();
    ctx.roundRect(bx - s(6.5), s(-33), s(13), s(66), s(2.4));
    ctx.fill();
    ctx.stroke();

    // Mounting thumbwheel posts
    for (const py of [s(-27.5), s(27.5)]) {
      ctx.fillStyle = "#cfd6e2";
      ctx.strokeStyle = "#181b22";
      ctx.lineWidth = s(1.0);
      ctx.beginPath();
      ctx.arc(bx, py, s(4.0), 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    // 6 staggered intonation saddles aligned to stringPixelY[0..5]
    for (let i = 0; i < STRINGS; i++) {
      const sy = stringPixelY[i];
      const stagger = s(i < 3 ? (2 - i) * 0.85 : (5 - i) * 0.7 - 0.9);
      ctx.fillStyle = "#232732";
      ctx.strokeStyle = "#e3e9f2";
      ctx.lineWidth = s(0.7);
      ctx.beginPath();
      ctx.roundRect(bx - s(3.2) + stagger, sy - s(2.1), s(6.4), s(4.2), s(0.8));
      ctx.fill();
      ctx.stroke();
    }

    // Stop-bar tailpiece
    const tx = s(REF_TAILPIECE_X);
    ctx.fillStyle = makeChromeGrad(ctx, s(-31), s(31));
    ctx.strokeStyle = "rgba(12, 14, 18, 0.78)";
    ctx.lineWidth = s(1.0);
    ctx.beginPath();
    ctx.roundRect(tx - s(8), s(-31), s(16), s(62), s(6.5));
    ctx.fill();
    ctx.stroke();

    for (const py of [s(-24.5), s(24.5)]) {
      ctx.fillStyle = "#d9e0ea";
      ctx.strokeStyle = "#181b22";
      ctx.lineWidth = s(1.0);
      ctx.beginPath();
      ctx.arc(tx, py, s(5.2), 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.strokeStyle = "#232732";
      ctx.lineWidth = s(1.1);
      ctx.beginPath();
      ctx.moveTo(tx - s(3.3), py);
      ctx.lineTo(tx + s(3.3), py);
      ctx.stroke();
    }
  }

  return { offOriginX: minX, offOriginY: minY, offW, offH };
}

export default function GuitarStage(props: StageProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const propsRef = useRef(props);
  propsRef.current = props;

  // Persist locked rigid-body state across camera restarts & page loads (Section 3)
  const guitarStateRef = useRef<GuitarState | null>(null);
  if (guitarStateRef.current === null) {
    const savedScale = loadSavedScale();
    guitarStateRef.current = {
      x: 0,
      y: 0,
      angle: 0,
      facing: 1,
      scale: savedScale ?? DEFAULT_IDLE_SCALE,
      calibrated: savedScale !== null,
      poseInitialized: false,
    };
  }

  const cancelCalibRef = useRef<(() => void) | null>(null);
  const recalHandledRef = useRef<number>(props.recalibrate);

  const [status, setStatus] = useState("");
  const [muteLabel, setMuteLabel] = useState<string | null>(null);
  const [calibrated, setCalibrated] = useState(() => guitarStateRef.current!.calibrated);
  const [calibUI, setCalibUI] = useState<CalibrationUI>({
    active: false,
    secondsLeft: 3,
    progress: 0,
    samples: 0,
    waitingForHands: false,
    canCancel: false,
    reason: null,
  });

  // Shared per-string vibration states & latest local spacing for Tone.js sync
  const stringsRef = useRef<StringState[]>(createIdleStrings());
  const localSpacingRef = useRef<number>(GUITAR_CONSTANTS.STRING_SPACING_PX);
  const palmMuteRef = useRef<boolean>(false);

  // Report restored localStorage calibration immediately on mount
  useEffect(() => {
    const gs = guitarStateRef.current!;
    propsRef.current.onNeck({
      spacing: gs.calibrated ? GUITAR_CONSTANTS.STRING_SPACING_PX * gs.scale : null,
      length: GUITAR_CONSTANTS.NECK_LENGTH_PX * gs.scale,
      scale: gs.scale,
      locked: gs.calibrated,
      calibrating: false,
    });
  }, []);

  // Subscribe directly to Tone.js engine pluck & mute events
  useEffect(() => {
    const engine = props.engine;
    const unsubPluck = engine.onPluck((ev) => {
      const i = ev.stringIndex;
      if (i < 0 || i >= STRINGS) return;
      const st = stringsRef.current[i];
      const sp = Math.max(2, localSpacingRef.current);
      st.active = true;
      st.amplitude = Math.max(0.4, clamp(ev.velocity, 0, 1) * sp * AMPLITUDE_RATIO);
      st.decayRate = ev.palmMuted ? PALM_MUTE_DECAY_SEC : NORMAL_DECAY_SEC;
      st.frequency = VISUAL_STRING_HZ[i];
      st.phase = Math.random() * Math.PI * 2;
      st.startTime = ev.timeMs;
    });
    const unsubMute = engine.onMute(() => {
      for (const st of stringsRef.current) {
        st.amplitude = 0;
        st.active = false;
      }
    });
    const unsubState = engine.subscribe((s) => {
      palmMuteRef.current = s.palmMuted;
    });
    return () => {
      unsubPluck();
      unsubMute();
      unsubState();
    };
  }, [props.engine]);

  useEffect(() => {
    const video = videoRef.current!;
    const canvas = canvasRef.current!;
    const box = boxRef.current!;
    const g2 = canvas.getContext("2d")!;
    const guitarState = guitarStateRef.current!;

    // Offscreen cache for static guitar body, neck, frets, inlays, pickups, bridge (Section 7)
    const offscreenCanvas = document.createElement("canvas");
    let offBounds = { offOriginX: 0, offOriginY: 0, offW: 0, offH: 0 };
    let offscreenDirty = true;

    // Runtime resolution-scaled constants G (Section 8)
    let prevLogicalW = 0;
    let prevLogicalH = 0;
    let prevDpr = Math.min(2, window.devicePixelRatio || 1);
    let geom: RuntimeGeometry = buildRuntimeGeometry(
      Math.max(320, box.clientWidth || REF_CANVAS_WIDTH) / REF_CANVAS_WIDTH,
    );
    localSpacingRef.current = geom.G.STRING_SPACING_PX;
    let resizeTimer: number | null = null;

    let raf = 0;
    let stopped = false;
    let stream: MediaStream | null = null;
    let landmarker: HandLandmarker | null = null;
    let lastVideoTime = -1;
    let canvasGlowOn = false;

    const prevPalm: Partial<Record<Side, { x: number; y: number; t: number }>> = {};
    const lostAt: Partial<Record<Side, number>> = {};
    const lastLm: Partial<Record<Side, Pt[]>> = {};
    const prevCurls: Partial<Record<Side, FingerStates>> = {};
    const landmarkFilters: Partial<Record<Side, { filter: HandLandmarkFilter; role: "fret" | "strum" }>> = {};
    const strumTrackers: Partial<Record<Side, StrumTracker>> = {};
    let prevSwapHands = propsRef.current.swapHands;

    // Section B: Handedness ("right" = left frets, "left" = right frets, null = auto-detect on first chord)
    let detectedHandedness: Handedness | null = propsRef.current.handedness;
    let prevPropHandedness: Handedness | null = propsRef.current.handedness;
    let roleFret: Side | null = detectedHandedness ? fretSideFor(detectedHandedness) : null;
    let roleStrum: Side | null = detectedHandedness ? strumSideFor(detectedHandedness) : null;
    let prevRoleFret: Side | null = roleFret;

    // Section E & F: Fret zone hysteresis + 140ms chord confirmation + 800ms grace period
    let fretZone: FretZone | null = null;
    let pendingChord: { key: string; candidate: ChordCandidate; since: number } | null = null;
    let confirmedEntry: {
      key: string;
      naming: ChordNamingMode;
      chord: ConfirmedChord;
      lastSeenAt: number;
    } | null = null;
    let prevConfirmedChord: ConfirmedChord | null = null;
    let chordChangedAt = -1e9;
    let palmGlowAlpha = 0;
    let lastDrawNow = performance.now();
    let fretMuteFired = false;
    let fretMuteUntil = 0;

    // Section G: Active tuning note reference synchronized with Tone.js engine
    let activeTuningId = propsRef.current.engine.getState().tuningId;
    let baseNotes: string[] = [...propsRef.current.engine.getBaseNotes()];

    // Calibration countdown state (Sections 3 & 4)
    let calibActive = false;
    let calibStartMs = 0;
    let calibLastSampleMs = -1e9;
    let calibSamples: number[] = [];
    let calibWaitingForHands = false;
    let calibPreviousScale: number | null = null;
    let calibReason: string | null = null;
    let lastCalibUiKey = "";
    let latestBothWristDist: number | null = null;

    // Mute gesture state (coordinated across fretting & strumming hands)
    let fretPalmMuteActive = false;
    let strumPalmMuteSince: number | null = null;
    let strumPalmMuteActive = false;
    let palmMuteActive = false;
    let fistSince: number | null = null;
    let fistFired = false;
    let mutedBannerUntil = 0;
    let lastMuteLabelSent: string | null = null;

    let lastChordEmitSig = "";
    let lastNeckSent = "";
    let lastRoleSent = "";

    function emitChord(chord: ConfirmedChord | null, special: "mute" | null = null, force = false) {
      const sig = chord
        ? `${chord.name}|${chord.fretPosition}|${chord.strings.map((s) => (s.muted ? "x" : s.note)).join(",")}|${Math.round(chord.confidence * 100)}`
        : special === "mute"
          ? "MUTE"
          : "NONE";
      if (!force && sig === lastChordEmitSig) return;
      lastChordEmitSig = sig;
      propsRef.current.onChord(chord, special);
      propsRef.current.onSongChordMatch?.(chord);
    }

    function syncTuningIfChanged() {
      const eng = propsRef.current.engine;
      const engState = eng.getState();
      if (engState.tuningId === activeTuningId) return;
      activeTuningId = engState.tuningId;
      baseNotes = [...eng.getBaseNotes()];
      if (confirmedEntry) {
        confirmedEntry = {
          ...confirmedEntry,
          chord: recomputeChordForTuning(confirmedEntry.chord, baseNotes, confirmedEntry.naming),
        };
        emitChord(confirmedEntry.chord, null, true);
      }
      // Reset pending candidate so note names recompute cleanly on next frame
      pendingChord = null;
    }

    function syncPalmMute(nextFretPm: boolean, nextStrumPm: boolean) {
      fretPalmMuteActive = nextFretPm;
      strumPalmMuteActive = nextStrumPm;
      const combined = fretPalmMuteActive || strumPalmMuteActive;
      if (combined !== palmMuteActive) {
        palmMuteActive = combined;
        palmMuteRef.current = combined;
        propsRef.current.engine.setPalmMute(combined);
        if (confirmedEntry) {
          const renamed = withPalmMuteName(confirmedEntry.chord.name, combined);
          if (renamed !== confirmedEntry.chord.name) {
            confirmedEntry = {
              ...confirmedEntry,
              chord: { ...confirmedEntry.chord, name: renamed },
            };
            emitChord(confirmedEntry.chord, null, true);
          }
        }
      }
    }

    const other = (s: Side): Side => (s === "left" ? "right" : "left");

    const pushMuteLabel = (next: string | null) => {
      if (next !== lastMuteLabelSent) {
        lastMuteLabelSent = next;
        setMuteLabel(next);
      }
    };

    function reportNeck() {
      const spScreen = geom.G.STRING_SPACING_PX * guitarState.scale;
      const lenScreen = geom.G.NECK_LENGTH_PX * guitarState.scale;
      const key = `${guitarState.calibrated}|${calibActive}|${guitarState.scale.toFixed(3)}|${Math.round(lenScreen)}`;
      if (key !== lastNeckSent) {
        lastNeckSent = key;
        propsRef.current.onNeck({
          spacing: guitarState.calibrated ? spScreen : null,
          length: lenScreen,
          scale: guitarState.scale,
          locked: guitarState.calibrated,
          calibrating: calibActive,
        });
      }
    }

    function pushCalibUI(now: number) {
      const elapsed = calibActive && !calibWaitingForHands ? Math.max(0, now - calibStartMs) : 0;
      const remaining = Math.max(0, CALIB_DURATION_MS - elapsed);
      const secondsLeft = Math.max(1, Math.ceil(remaining / 1000));
      const progress = calibActive && !calibWaitingForHands ? clamp(elapsed / CALIB_DURATION_MS, 0, 1) : 0;
      const canCancel = calibPreviousScale !== null;
      const uiKey = `${calibActive}|${calibWaitingForHands}|${secondsLeft}|${Math.round(progress * 40)}|${calibSamples.length}|${canCancel}|${calibReason ?? ""}`;
      if (uiKey !== lastCalibUiKey) {
        lastCalibUiKey = uiKey;
        setCalibUI({
          active: calibActive,
          secondsLeft,
          progress,
          samples: calibSamples.length,
          waitingForHands: calibWaitingForHands,
          canCancel,
          reason: calibReason,
        });
      }
    }

    // ── ONLY place where `guitarState.scale` is ever mutated (Sections 3 & 4) ─
    function calibrate(wristDistancePx: number) {
      const rawScale = wristDistancePx / geom.G.NECK_LENGTH_PX;
      const calibratedScale = clamp(rawScale, MIN_SCALE, MAX_SCALE);
      guitarState.scale = calibratedScale;
      guitarState.calibrated = true;
      saveScale(calibratedScale);
      offscreenDirty = true; // Invalidate cached offscreen canvas on calibration
      setCalibrated(true);
      setStatus(`Size locked · ${calibratedScale.toFixed(2)}×`);
      reportNeck();
    }

    function recalibrate(now: number, reason: string | null = null, allowCancel = true) {
      calibPreviousScale = allowCancel && guitarState.calibrated ? guitarState.scale : null;
      calibActive = true;
      calibStartMs = now;
      calibLastSampleMs = -1e9;
      calibSamples = [];
      calibWaitingForHands = latestBothWristDist === null;
      calibReason = reason;
      offscreenDirty = true;
      setStatus("Calibrating guitar size…");
      reportNeck();
      pushCalibUI(now);
    }

    cancelCalibRef.current = () => {
      if (!calibActive || calibPreviousScale === null) return;
      calibActive = false;
      calibSamples = [];
      calibWaitingForHands = false;
      calibReason = null;
      calibPreviousScale = null;
      setCalibrated(guitarState.calibrated);
      setStatus(guitarState.calibrated ? `Size locked · ${guitarState.scale.toFixed(2)}×` : "Show both hands to calibrate");
      reportNeck();
      pushCalibUI(performance.now());
    };

    function stepCalibration(now: number) {
      if (!calibActive) return;

      // Pause waiting if we haven't seen both hands yet
      if (calibWaitingForHands) {
        if (latestBothWristDist !== null && latestBothWristDist > 16) {
          calibWaitingForHands = false;
          calibStartMs = now;
          calibLastSampleMs = now;
          calibSamples = [latestBothWristDist];
        }
        pushCalibUI(now);
        return;
      }

      // Collect a wrist-to-wrist distance sample every 100ms while both hands are visible
      if (
        latestBothWristDist !== null &&
        latestBothWristDist > 16 &&
        now - calibLastSampleMs >= CALIB_SAMPLE_INTERVAL_MS
      ) {
        calibSamples.push(latestBothWristDist);
        calibLastSampleMs = now;
      }

      const elapsed = now - calibStartMs;
      if (elapsed >= CALIB_DURATION_MS) {
        if (calibSamples.length > 0) {
          const medDist = median(calibSamples);
          calibActive = false;
          calibSamples = [];
          calibWaitingForHands = false;
          calibPreviousScale = null;
          calibReason = null;
          calibrate(medDist);
          pushCalibUI(now);
        } else {
          // Wait cleanly until both hands appear rather than locking invalid scale
          calibWaitingForHands = true;
          pushCalibUI(now);
        }
        return;
      }

      pushCalibUI(now);
    }

    // ── Section 8: Resolution scaling (startup + window resize) ─────────────
    function syncCanvasAndResolution(W: number, H: number, dpr: number, now: number) {
      if (W <= 0 || H <= 0) return;
      const targetW = Math.round(W * dpr);
      const targetH = Math.round(H * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const widthChanged = prevLogicalW > 0 && Math.abs(W - prevLogicalW) > 4;
      const dprChanged = prevLogicalW > 0 && Math.abs(dpr - prevDpr) > 0.01;

      if (prevLogicalW === 0) {
        prevLogicalW = W;
        prevLogicalH = H;
        prevDpr = dpr;
        geom = buildRuntimeGeometry(W / REF_CANVAS_WIDTH);
        localSpacingRef.current = geom.G.STRING_SPACING_PX;
        offscreenDirty = true;
        reportNeck();
      } else if (widthChanged || dprChanged) {
        // Keep frozen pose positioned proportionally during resize
        if (guitarState.poseInitialized && prevLogicalW > 0 && prevLogicalH > 0) {
          guitarState.x = (guitarState.x / prevLogicalW) * W;
          guitarState.y = (guitarState.y / prevLogicalH) * H;
        }
        prevLogicalW = W;
        prevLogicalH = H;
        prevDpr = dpr;
        geom = buildRuntimeGeometry(W / REF_CANVAS_WIDTH);
        localSpacingRef.current = geom.G.STRING_SPACING_PX;
        offscreenDirty = true;
        if (confirmedEntry) {
          confirmedEntry = {
            ...confirmedEntry,
            chord: rebindChordCoordinates(confirmedEntry.chord, geom.fretPositions, geom.stringPixelY),
          };
          emitChord(confirmedEntry.chord, null, true);
        }

        if (widthChanged) {
          if (resizeTimer !== null) window.clearTimeout(resizeTimer);
          resizeTimer = window.setTimeout(() => {
            resizeTimer = null;
            if (stopped) return;
            if (propsRef.current.active) {
              recalibrate(performance.now(), "Window resized — hold playing position", true);
            } else {
              guitarState.calibrated = false;
              setCalibrated(false);
              reportNeck();
            }
          }, RESIZE_RECALIB_DEBOUNCE_MS);
        }
        void now;
      } else {
        prevLogicalH = H;
      }
    }

    // ── Offset guitar translation origin (includes perpendicular neck offset) ─
    function liveOrigin(): Pt {
      const perp = neckPerpVector(guitarState.angle);
      const perpMult = propsRef.current.neckPerpOffset ?? DEFAULT_NECK_PERP_OFFSET;
      const neckPerpOffsetPx = geom.G.STRING_SPACING_PX * perpMult * guitarState.scale;
      return {
        x: guitarState.x + perp.x * neckPerpOffsetPx,
        y: guitarState.y + perp.y * neckPerpOffsetPx,
      };
    }

    // ── Exact inverse of forward transform (includes perpendicular offset) ──
    function screenToLocal(px: number, py: number): Pt {
      const origin = liveOrigin();
      const dx = px - origin.x;
      const dy = py - origin.y;
      const cosA = Math.cos(guitarState.angle);
      const sinA = Math.sin(guitarState.angle);
      const invScale = 1 / Math.max(1e-4, guitarState.scale);
      const u = (cosA * dx + sinA * dy) * invScale;
      const v = (-sinA * dx + cosA * dy) * invScale;
      return { x: u + geom.G.NECK_LENGTH_PX * 0.5, y: v };
    }

    function resetChordDetector() {
      pendingChord = null;
      confirmedEntry = null;
      prevConfirmedChord = null;
      chordChangedAt = -1e9;
      fretZone = null;
      fretMuteFired = false;
      syncPalmMute(false, strumPalmMuteActive);
      emitChord(null, null);
    }

    function triggerLocalPluck(stringIndex: number, velocity: number, isPalmMuted: boolean, now: number) {
      const st = stringsRef.current[stringIndex];
      const sp = Math.max(2, geom.G.STRING_SPACING_PX);
      st.active = true;
      st.amplitude = Math.max(0.4, clamp(velocity, 0, 1) * sp * AMPLITUDE_RATIO);
      st.decayRate = isPalmMuted ? PALM_MUTE_DECAY_SEC : NORMAL_DECAY_SEC;
      st.frequency = VISUAL_STRING_HZ[stringIndex];
      st.phase = Math.random() * Math.PI * 2;
      st.startTime = now;
    }

    function snapStringsStraight() {
      for (const st of stringsRef.current) {
        st.amplitude = 0;
        st.active = false;
      }
    }

    // ── Section B: Auto-detect dominant hand on first recognizable fret shape ─
    function assignRoles(live: Live[]) {
      if (detectedHandedness !== null) {
        roleFret = fretSideFor(detectedHandedness);
        roleStrum = strumSideFor(detectedHandedness);
        return;
      }

      // First use (no saved localStorage handedness): first hand holding a
      // recognizable fret shape becomes the fret hand, persisted immediately.
      const chordHolders = live.filter((h) => isRecognizableFretShape(h.curls, h.angles, h.thumb));
      if (chordHolders.length >= 1) {
        const chosenFretSide = chordHolders[0].side;
        const nextHandedness = handednessFromFretSide(chosenFretSide);
        detectedHandedness = nextHandedness;
        roleFret = chosenFretSide;
        roleStrum = other(chosenFretSide);
        try {
          localStorage.setItem(HANDEDNESS_STORAGE_KEY, nextHandedness);
        } catch {
          // Ignore storage restrictions
        }
        propsRef.current.onHandedness(nextHandedness);
        return;
      }

      // Provisional assignment before first chord so pose/calibration can follow both wrists
      roleFret = "left";
      roleStrum = "right";
    }

    // ── Section F: Tier 1 Chord Confirmation Pipeline (140ms hold, 800ms grace) ─
    function detectChord(fretH: Live | null, now: number, canvasWidth: number): boolean {
      const effHandedness: Handedness = detectedHandedness ?? "right";
      let nextFretPalmMute = false;

      if (fretH) {
        // Section E: wrist-X fret zone with ±0.03 hysteresis & (1 - x) lefty mirror
        fretZone = detectFretZone(fretH.lm[0].x, canvasWidth, effHandedness, fretZone);
        const tipLocalY = screenToLocal(fretH.lm[8].x, fretH.lm[8].y).y;

        const gesture = classifyFretGesture({
          curls: fretH.curls,
          angles: fretH.angles,
          thumb: fretH.thumb,
          wristDown: fretH.wristDown,
          fretZone,
          indexTipLocalY: tipLocalY,
          stringPixelY: geom.stringPixelY,
          baseNotes,
        });

        if (gesture.kind === "mute") {
          // Special gesture: Mute fist — releaseAll immediately, emit NO chord object
          pendingChord = null;
          confirmedEntry = null;
          if (!fretMuteFired) {
            fretMuteFired = true;
            propsRef.current.engine.immediateMute();
            snapStringsStraight();
          }
          fretMuteUntil = now + 420;
          mutedBannerUntil = Math.max(mutedBannerUntil, fretMuteUntil);
          syncPalmMute(false, strumPalmMuteActive);
          emitChord(null, "mute");
          return true;
        }

        fretMuteFired = false;

        if (gesture.kind === "palm_mute") {
          // Special gesture: flat palm mute — keep last confirmed chord active + append " pm"
          pendingChord = null;
          nextFretPalmMute = true;
          if (confirmedEntry) {
            confirmedEntry.lastSeenAt = now;
          }
        } else if (
          gesture.kind === "chord" &&
          gesture.candidate.confidence >= CHORD_CONFIDENCE_THRESHOLD
        ) {
          const cand = gesture.candidate;
          if (confirmedEntry && confirmedEntry.key === cand.key) {
            // Still holding the confirmed chord — refresh grace timestamp & confidence
            confirmedEntry.lastSeenAt = now;
            const rounded = Math.round(clamp(cand.confidence, 0, 1) * 100) / 100;
            if (Math.abs(rounded - confirmedEntry.chord.confidence) >= 0.03) {
              confirmedEntry.chord = { ...confirmedEntry.chord, confidence: rounded };
            }
            pendingChord = null;
          } else if (!pendingChord || pendingChord.key !== cand.key) {
            // New shape or new fret zone -> reset 140ms hysteresis timer
            pendingChord = { key: cand.key, candidate: cand, since: now };
          } else {
            pendingChord.candidate = cand;
            if (now - pendingChord.since >= CHORD_HOLD_MS) {
              // Confirmed after continuous 140ms hold — build pixel-space output strictly from frozen arrays
              const built = buildChordOutput(
                cand,
                geom.fretPositions,
                geom.stringPixelY,
                baseNotes,
                strumPalmMuteActive,
              );
              if (confirmedEntry && confirmedEntry.key !== cand.key) {
                prevConfirmedChord = confirmedEntry.chord;
                chordChangedAt = now;
              }
              confirmedEntry = {
                key: cand.key,
                naming: cand.naming,
                chord: built,
                lastSeenAt: now,
              };
              pendingChord = null;
            }
          }
        } else {
          // Confidence < 0.65 or ambiguous gesture -> reset hysteresis timer
          pendingChord = null;
        }
      } else {
        // Tracking temporarily lost -> reset pending timer, allow 800ms grace period
        pendingChord = null;
        fretMuteFired = false;
      }

      syncPalmMute(nextFretPalmMute, strumPalmMuteActive);

      // Step 7 of pipeline: 800ms grace period on last confirmed chord
      if (confirmedEntry && now - confirmedEntry.lastSeenAt > CHORD_GRACE_MS) {
        confirmedEntry = null;
      }

      if (confirmedEntry) {
        emitChord(confirmedEntry.chord, null);
      } else if (now < fretMuteUntil) {
        emitChord(null, "mute");
      } else {
        emitChord(null, null);
      }
      return false;
    }

    // ── Tier 2: Strum detection against frozen stringPixelY constants ──────────
    function detectStrum(
      strumH: Live | null,
      now: number,
      canPlay: boolean,
      activeChord: ConfirmedChord | null,
    ) {
      const stringHitPadding = geom.G.STRING_SPACING_PX * STRING_HIT_PADDING_RATIO;

      function getStringHitBounds(stringIndex: number) {
        const centerY = geom.stringPixelY[stringIndex];
        return {
          top: centerY - stringHitPadding,
          bottom: centerY + stringHitPadding,
          center: centerY,
        };
      }

      function getStrummedStrings(localY_prev: number, localY_curr: number, dt: number) {
        const hits: Array<{ stringIndex: number; direction: Stroke; crossingTimeMs: number }> = [];
        const denom = localY_curr - localY_prev;
        for (let i = 0; i < STRINGS; i++) {
          const bounds = getStringHitBounds(i);
          const minY = Math.min(localY_prev, localY_curr);
          const maxY = Math.max(localY_prev, localY_curr);
          if (maxY < bounds.top || minY > bounds.bottom) continue;
          const crossedDown = localY_prev < bounds.center && localY_curr >= bounds.center;
          const crossedUp = localY_prev > bounds.center && localY_curr <= bounds.center;
          if (crossedDown || crossedUp) {
            const t = denom !== 0 ? clamp((bounds.center - localY_prev) / denom, 0, 1) : 1;
            const crossingTimeMs = now - (1 - t) * dt;
            hits.push({
              stringIndex: i,
              direction: crossedDown ? "down" : "up",
              crossingTimeMs,
            });
          }
        }
        return hits;
      }

      const playString = (
        cs: ConfirmedChord["strings"][number],
        intensity: number,
        stroke: Stroke,
        audioTime?: number,
      ) => {
        const eng = propsRef.current.engine;
        if (eng.getState().samplerReady) {
          eng.pluckString(cs.stringIndex, cs.fret, intensity, stroke, audioTime);
        } else {
          triggerLocalPluck(cs.stringIndex, intensity, palmMuteActive, now);
        }
      };

      const flushStrumBuffer = (tr: StrumTracker) => {
        tr.strumBuffer = tr.strumBuffer.filter((e) => now - e.timestamp <= CHORD_STRUM_WINDOW_MS);
        if (!canPlay || !activeChord) {
          tr.strumBuffer.length = 0;
          return;
        }

        // Section 5: 60ms chord transition grace window
        const playChord =
          prevConfirmedChord &&
          now - chordChangedAt <= CHORD_CHANGE_STRUM_GRACE_MS &&
          tr.strumStartTime < chordChangedAt
            ? prevConfirmedChord
            : activeChord;

        if (tr.strumBuffer.length >= 3) {
          const latest = tr.strumBuffer[tr.strumBuffer.length - 1];
          const avgIntensity =
            tr.strumBuffer.reduce((sum, e) => sum + e.intensity, 0) / tr.strumBuffer.length;
          for (let i = 0; i < STRINGS; i++) {
            const cs = playChord.strings[i];
            if (cs && !cs.muted) playString(cs, avgIntensity, latest.direction, latest.audioTime);
          }
          propsRef.current.onStrum(playChord.name, latest.direction, avgIntensity);
          tr.stringStroke.fill(tr.strokeId);
          tr.strumBuffer.length = 0;
        } else if (
          tr.strumBuffer.length === 1 &&
          now - tr.strumBuffer[0].timestamp >= SINGLE_STRING_WINDOW_MS
        ) {
          const entry = tr.strumBuffer[0];
          const cs = playChord.strings[entry.stringIndex];
          if (cs && !cs.muted) {
            playString(cs, entry.intensity, entry.direction);
            propsRef.current.onStrum(playChord.name, entry.direction, entry.intensity);
          }
          tr.strumBuffer.length = 0;
        }
      };

      if (!strumH) {
        for (const tr of Object.values(strumTrackers)) {
          if (tr) flushStrumBuffer(tr);
        }
        return;
      }

      const side = strumH.side;
      let tr = strumTrackers[side];
      if (!tr) {
        tr = {
          index: { prev: null, side: [0, 0, 0, 0, 0, 0] },
          wrist: { prev: null, side: [0, 0, 0, 0, 0, 0] },
          strokeId: 0, strokeDir: 0, strokeFastAt: -1e9,
          stringStroke: [-1, -1, -1, -1, -1, -1],
          strumBuffer: [],
          strumStartTime: 0,
        };
        strumTrackers[side] = tr;
      }
      const hs = Math.max(strumH.m.scale, 1);

      const samples: Array<Sample & { prevGy: number }> = [];
      const sample = (c: Contact, pt: Pt) => {
        const prev = c.prev;
        c.prev = { x: pt.x, y: pt.y, t: now };
        if (!prev || now - prev.t > STRUM_GAP_MS) { c.side.fill(0); return; }
        const dt = Math.max(1, now - prev.t);
        const dx = pt.x - prev.x;
        const dy = pt.y - prev.y;
        const prevLocal = screenToLocal(prev.x, prev.y);
        const local = screenToLocal(pt.x, pt.y);
        samples.push({
          c, dx, dy, dt,
          gx: local.x, gy: local.y, prevGy: prevLocal.y,
          speed: Math.hypot(dx, dy) / dt,
        });
      };
      sample(tr.index, strumH.lm[8]);
      sample(tr.wrist, strumH.lm[0]);

      if (samples.length > 0 && canPlay && activeChord) {
        const screenSpacing = Math.max(1, geom.G.STRING_SPACING_PX * guitarState.scale);
        let fastest = 0;
        let fastestDir = 0;
        for (const s of samples) {
          const v = Math.abs(s.dy) / s.dt / screenSpacing;
          if (v > fastest) { fastest = v; fastestDir = Math.sign(s.dy); }
        }
        if (fastest >= STRUM_MIN_VELOCITY) {
          if (now - tr.strokeFastAt > STROKE_IDLE_MS || fastestDir !== tr.strokeDir) {
            tr.strokeId += 1;
            tr.strokeDir = fastestDir;
          }
          tr.strokeFastAt = now;
        }

        const bridgeX = REF_BRIDGE_X * geom.rs;
        const padLocal = 16 * geom.rs;
        const eng = propsRef.current.engine;

        for (const s of samples) {
          if (s.gx < -padLocal || s.gx > bridgeX + padLocal) continue;
          const vertical = Math.abs(s.dy) > STRUM_VERTICAL_RATIO * Math.abs(s.dx);
          if (!vertical) continue;

          // Section 2: Velocity dead zone & quadratic ramp
          const intensity = normalizeStrumVelocity(s.speed / hs);
          if (intensity === 0) continue;

          const hits = getStrummedStrings(s.prevGy, s.gy, s.dt);
          for (const hit of hits) {
            const cs = activeChord.strings[hit.stringIndex];
            if (!cs || cs.muted || tr.stringStroke[hit.stringIndex] === tr.strokeId) continue;
            if (tr.strumBuffer.some((e) => e.stringIndex === hit.stringIndex)) continue;
            if (tr.strumBuffer.length === 0) tr.strumStartTime = hit.crossingTimeMs;
            tr.stringStroke[hit.stringIndex] = tr.strokeId;
            tr.strumBuffer.push({
              stringIndex: hit.stringIndex,
              direction: hit.direction,
              timestamp: hit.crossingTimeMs,
              intensity,
              audioTime: eng.getAudioTimeFor(hit.crossingTimeMs),
            });
          }
        }
      }

      flushStrumBuffer(tr);
    }

    function processFrame(res: ReturnType<HandLandmarker["detectForVideo"]>, now: number, W: number, H: number) {
      const p = propsRef.current;
      const mapPt = makeMapper(video.videoWidth, video.videoHeight, W, H);

      syncTuningIfChanged();

      if (p.swapHands !== prevSwapHands) {
        prevSwapHands = p.swapHands;
        delete landmarkFilters.left;
        delete landmarkFilters.right;
        delete prevCurls.left;
        delete prevCurls.right;
      }

      // ── Live hands: One Euro filtered 3D landmarks + PIP angle finger classifier ─
      const live: Live[] = [];
      res.landmarks.forEach((lmRaw, i) => {
        const raw = res.handedness[i]?.[0]?.categoryName === "Left" ? "left" : "right";
        const side: Side = p.swapHands ? other(raw) : raw;
        if (live.some((x) => x.side === side)) return;
        const expectedRole: "fret" | "strum" = side === roleStrum ? "strum" : "fret";
        let flt = landmarkFilters[side];
        if (!flt || flt.role !== expectedRole) {
          const fp = expectedRole === "strum" ? STRUM_FILTER_PARAMS : FRET_FILTER_PARAMS;
          flt = { filter: new HandLandmarkFilter(fp.minCutoff, fp.beta, fp.dCutoff), role: expectedRole };
          landmarkFilters[side] = flt;
        }
        const filteredNorm = flt.filter.filter(lmRaw, now);
        const lm = filteredNorm.map((q) => mapPt(q));
        const m = analyzeHand(lm);
        const { curls, angles } = classifyFingerCurls(lm, prevCurls[side]);
        prevCurls[side] = curls;
        const thumb = getThumbState(lm);
        const wristDown = isWristFacingDown(lm, m);
        const pp = prevPalm[side];
        let speed = 0;
        if (pp && now - pp.t < 200) {
          speed = Math.hypot(m.palm.x - pp.x, m.palm.y - pp.y) / (Math.max(1, now - pp.t) / 1000);
        }
        prevPalm[side] = { x: m.palm.x, y: m.palm.y, t: now };
        delete lostAt[side];
        lastLm[side] = lm;
        live.push({ lm, m, curls, angles, thumb, wristDown, speed, side });
      });
      (["left", "right"] as Side[]).forEach((s) => {
        if (!live.some((x) => x.side === s)) {
          if (lostAt[s] == null) lostAt[s] = now;
          if (now - (lostAt[s] ?? now) > 400) {
            delete lastLm[s]; delete prevPalm[s]; delete prevCurls[s]; delete landmarkFilters[s];
          }
        }
      });

      assignRoles(live);
      if (roleFret !== prevRoleFret) {
        prevRoleFret = roleFret;
        resetChordDetector();
      }
      const fretH = live.find((x) => x.side === roleFret) ?? null;
      const strumH = live.find((x) => x.side === roleStrum) ?? null;

      const roleKey = `${roleFret}|${roleStrum}`;
      if (roleKey !== lastRoleSent) {
        lastRoleSent = roleKey;
        p.onRoles(roleFret, roleStrum);
      }

      // ── Position & Rotation from anatomical palm anchors (Scale is FIXED!) ─
      if (fretH && strumH) {
        const palmOffsetRatio = p.palmOffsetRatio ?? DEFAULT_PALM_OFFSET_RATIO;
        // One Euro-filtered landmarks -> proximal palm anchors (40% wrist -> MCP center)
        const nutPoint = computePalmAnchor(fretH.lm, palmOffsetRatio);
        const bridgePoint = computePalmAnchor(strumH.lm, palmOffsetRatio);
        const dx = bridgePoint.x - nutPoint.x;
        const dy = bridgePoint.y - nutPoint.y;
        const rawAnchorDistance = dist(nutPoint, bridgePoint);
        latestBothWristDist = rawAnchorDistance;

        // First-ever launch (no localStorage scale): auto-trigger 3s calibration countdown
        if (!guitarState.calibrated && !calibActive) {
          recalibrate(now, null, false);
        }

        // Hysteresis deadband prevents flipping when anchors pass near-vertical
        const flipDeadband = Math.max(24, Math.max(fretH.m.scale, strumH.m.scale) * 0.35);
        const nextFacing: 1 | -1 = Math.abs(dx) > flipDeadband ? (dx >= 0 ? 1 : -1) : guitarState.facing;
        const facingChanged = guitarState.poseInitialized && nextFacing !== guitarState.facing;
        guitarState.facing = nextFacing;

        // ROTATION (follows palm anchor axis, clamped ±35° from horizontal, EMA α = 0.12)
        const rawAngle = Math.atan2(dy, dx);
        const targetAngle = nextFacing === 1
          ? clamp(rawAngle, -MAX_TILT_RAD, MAX_TILT_RAD)
          : wrapAngle(Math.PI + clamp(wrapAngle(rawAngle - Math.PI), -MAX_TILT_RAD, MAX_TILT_RAD));

        // POSITION (follows midpoint of nutPoint & bridgePoint, EMA α = 0.18)
        const rawMidX = (nutPoint.x + bridgePoint.x) / 2;
        const rawMidY = (nutPoint.y + bridgePoint.y) / 2;

        if (!guitarState.poseInitialized) {
          guitarState.x = rawMidX;
          guitarState.y = rawMidY;
          guitarState.angle = targetAngle;
          guitarState.poseInitialized = true;
        } else {
          guitarState.x = lerp(guitarState.x, rawMidX, POS_EMA_ALPHA);
          guitarState.y = lerp(guitarState.y, rawMidY, POS_EMA_ALPHA);
          if (facingChanged) {
            guitarState.angle = targetAngle;
          } else {
            const delta = wrapAngle(targetAngle - guitarState.angle);
            guitarState.angle = wrapAngle(lerp(guitarState.angle, guitarState.angle + delta, ANGLE_EMA_ALPHA));
          }
        }
        // NOTE: guitarState.scale is READ-ONLY here — never modified during play!
      } else {
        // SECTION 10: Single-hand / zero-hand mode — freeze x, y, angle & scale.
        // Do NOT snap back to default. When both hands return, lerp resumes smoothly.
        latestBothWristDist = null;
      }

      // ── Tier 1: Chord detection pipeline (after pose update so single-note localY is fresh) ─
      const fretMuted = detectChord(fretH, now, W);

      // Block play until initial calibration completes or while recalibrating
      const readyToPlay = guitarState.calibrated && !calibActive && guitarState.poseInitialized;

      // ── Strumming-hand mute gestures (Palm mute & Immediate fist mute) ────
      let fistHolding = false;
      let nextStrumPalmMute = false;
      if (strumH && readyToPlay) {
        const palmLocal = screenToLocal(strumH.m.palm.x, strumH.m.palm.y);
        const s = geom.rs;
        const zoneHalfW = palmLocal.x <= geom.G.NECK_LENGTH_PX
          ? (geom.G.NUT_WIDTH_PX + (geom.G.BODY_JOIN_WIDTH_PX - geom.G.NUT_WIDTH_PX) * clamp(palmLocal.x / geom.G.NECK_LENGTH_PX, 0, 1)) * 0.5
          : 36 * s;
        const overStrings =
          palmLocal.x >= -18 * s &&
          palmLocal.x <= (REF_TAILPIECE_X + 20) * s &&
          Math.abs(palmLocal.y) <= zoneHalfW + geom.G.STRING_SPACING_PX * 2.2;

        if (overStrings && isClosedFist(strumH.lm, strumH.m)) {
          fistSince ??= now;
          if (now - fistSince >= FIST_MUTE_HOLD_MS) {
            fistHolding = true;
            if (!fistFired) {
              fistFired = true;
              p.engine.immediateMute();
              snapStringsStraight();
              mutedBannerUntil = now + 450;
              const tr = strumTrackers[strumH.side];
              if (tr) { tr.index.side.fill(0); tr.wrist.side.fill(0); }
            }
          }
        } else {
          fistSince = null;
          fistFired = false;
        }

        if (!fistHolding && overStrings && isFlatPalmMute(strumH.lm, strumH.m)) {
          strumPalmMuteSince ??= now;
          if (now - strumPalmMuteSince >= PALM_MUTE_HOLD_MS) {
            nextStrumPalmMute = true;
          }
        } else {
          strumPalmMuteSince = null;
        }
      } else {
        fistSince = null;
        fistFired = false;
        strumPalmMuteSince = null;
      }

      syncPalmMute(fretPalmMuteActive, nextStrumPalmMute);

      pushMuteLabel(
        now < mutedBannerUntil ? "Muted" : palmMuteActive ? "Palm mute" : null,
      );

      // ── Tier 2: Strum detection (ambiguous gesture / no chord = silence) ──
      detectStrum(
        strumH,
        now,
        readyToPlay && !fistHolding && !fretMuted,
        confirmedEntry?.chord ?? null,
      );
    }

    // ── Dynamic elements drawn in the EXACT same uniform-scaled local space ──
    function drawDynamicElements(ctx: CanvasRenderingContext2D, now: number, drawScale: number, drawAngle: number): boolean {
      const p = propsRef.current;
      const { rs, G, fretPositions, stringPixelY } = geom;
      const s = (v: number) => v * rs;
      const bridgeX = s(REF_BRIDGE_X);
      const tailX = s(REF_TAILPIECE_X);
      const isPalmMuted = palmMuteActive || palmMuteRef.current;

      const frameDt = clamp(now - lastDrawNow, 0, 100);
      lastDrawNow = now;
      if (isPalmMuted) {
        palmGlowAlpha = Math.min(1, palmGlowAlpha + frameDt / 30);
      } else {
        palmGlowAlpha = Math.max(0, palmGlowAlpha - frameDt / 50);
      }

      const neckHalfW = (gx: number) => {
        const t = clamp(gx / G.NECK_LENGTH_PX, 0, 1);
        return (G.NUT_WIDTH_PX + (G.BODY_JOIN_WIDTH_PX - G.NUT_WIDTH_PX) * t) * 0.5;
      };

      const activePreview = p.previewChord && now < p.previewChord.untilMs ? p.previewChord : null;
      const displayChord: ConfirmedChord | null = confirmedEntry
        ? confirmedEntry.chord
        : activePreview
          ? buildChordOutput(
              {
                name: activePreview.label,
                frets: activePreview.frets.map((f) => (f < 0 ? null : f)),
                fretPosition: 0,
                isBarreChord: false,
                barreFret: null,
                confidence: 1,
              },
              fretPositions,
              stringPixelY,
              baseNotes,
              isPalmMuted,
            )
          : null;

      // 1) Active fret zone highlight — reads precomputed fretZoneStartX/EndX & s.localX directly
      if (displayChord) {
        const pressedStrings = displayChord.strings.filter((cs) => !cs.muted && cs.fret > 0);
        const x0 = displayChord.fretZoneStartX;
        const maxLocalX = pressedStrings.reduce((mx, cs) => Math.max(mx, cs.localX), displayChord.fretZoneEndX);
        const x1 = Math.max(displayChord.fretZoneEndX, maxLocalX);

        if (x1 > x0) {
          const hw0 = neckHalfW(x0) - s(1);
          const hw1 = neckHalfW(x1) - s(1);

          ctx.beginPath();
          ctx.moveTo(x0, -hw0);
          ctx.lineTo(x1, -hw1);
          ctx.lineTo(x1, hw1);
          ctx.lineTo(x0, hw0);
          ctx.closePath();
          ctx.fillStyle = "rgba(0, 212, 255, 0.15)";
          ctx.fill();
          ctx.strokeStyle = "rgba(0, 212, 255, 0.55)";
          ctx.lineWidth = s(1.1);
          ctx.stroke();

          // Keep text readable even when rotated 180° for left-handed players
          const flipped = Math.cos(drawAngle) < 0;
          const midX = (x0 + x1) * 0.5;
          const labelY = flipped ? neckHalfW(midX) + s(15) : -neckHalfW(midX) - s(15);
          const minF = pressedStrings.length > 0
            ? Math.min(...pressedStrings.map((cs) => cs.fret))
            : displayChord.fretPosition;
          const maxF = pressedStrings.length > 0
            ? Math.max(...pressedStrings.map((cs) => cs.fret))
            : displayChord.fretPosition;
          const fretText = minF === maxF ? `FRET ${minF}` : `FRETS ${minF}–${maxF}`;
          const label = displayChord.name ? `${fretText} · ${displayChord.name}` : fretText;

          ctx.save();
          ctx.translate(midX, labelY);
          if (flipped) ctx.rotate(Math.PI);
          const invS = 1 / Math.max(0.45, drawScale);
          ctx.scale(invS, invS);
          ctx.font = "700 11px ui-sans-serif, system-ui, -apple-system, sans-serif";
          const tw = ctx.measureText(label).width;
          const padX = 8;
          const pillH = 20;
          ctx.fillStyle = "rgba(6, 18, 26, 0.84)";
          ctx.strokeStyle = "rgba(0, 212, 255, 0.5)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.roundRect(-tw * 0.5 - padX, -pillH * 0.5, tw + padX * 2, pillH, 999);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = "#5ce8ff";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(label, 0, 0.5);
          ctx.restore();
        }
      }

      // 2) Subtle amber glow at bridge end when palm mute is active (30ms fade in / 50ms fade out)
      if (palmGlowAlpha > 0.01) {
        const bx = bridgeX - s(6);
        const radius = s(36);
        const glow = ctx.createRadialGradient(bx, 0, radius * 0.08, bx, 0, radius);
        glow.addColorStop(0, `rgba(255, 179, 0, ${(0.44 * palmGlowAlpha).toFixed(3)})`);
        glow.addColorStop(0.55, `rgba(255, 179, 0, ${(0.16 * palmGlowAlpha).toFixed(3)})`);
        glow.addColorStop(1, "rgba(255, 179, 0, 0)");
        ctx.fillStyle = glow;
        ctx.beginPath();
        ctx.arc(bx, 0, radius, 0, Math.PI * 2);
        ctx.fill();
      }

      // 3) The 6 strings using frozen `stringPixelY[0..5]` (quadratic Bezier vibrations)
      const allStrings = stringsRef.current;
      let anyActive = false;
      ctx.lineCap = "round";

      for (let i = 0; i < STRINGS; i++) {
        const st = allStrings[i];
        const sy = stringPixelY[i];
        const tuner = REF_TUNER_POSTS[i];
        const isWound = i < 3;
        const baseWidth = s(isWound ? WOUND_BASE_WIDTH : PLAIN_BASE_WIDTH);

        let currentAmplitude = 0;
        let elapsed = 0;
        if (st.active) {
          elapsed = Math.max(0, (now - st.startTime) / 1000);
          currentAmplitude = st.amplitude * Math.exp(-elapsed / st.decayRate);
          if (currentAmplitude * drawScale < AMPLITUDE_STOP_PX) {
            st.active = false;
            st.amplitude = 0;
            currentAmplitude = 0;
          } else {
            anyActive = true;
          }
        }

        // Static headstock lead-in (tuner -> nut) & bridge -> tailpiece anchor
        ctx.strokeStyle = REST_COLOR;
        ctx.lineWidth = baseWidth * 0.85;
        ctx.beginPath();
        ctx.moveTo(s(tuner.x), s(tuner.y));
        ctx.lineTo(0, sy);
        ctx.moveTo(bridgeX, sy);
        ctx.lineTo(tailX, sy);
        ctx.stroke();

        // Active string color fade: #FFB300 -> rgba(200, 200, 220, 0.6) over decayRate
        let strokeColor = REST_COLOR;
        if (st.active) {
          const t = clamp(elapsed / st.decayRate, 0, 1);
          const r = Math.round(255 + (200 - 255) * t);
          const g = Math.round(179 + (200 - 179) * t);
          const b = Math.round(0 + (220 - 0) * t);
          const a = 1.0 + (0.6 - 1.0) * t;
          strokeColor = `rgba(${r}, ${g}, ${b}, ${a.toFixed(3)})`;
        }

        const midX = bridgeX * 0.5;
        const midY = st.active
          ? sy + currentAmplitude * Math.sin(2 * Math.PI * st.frequency * elapsed + st.phase)
          : sy;

        ctx.strokeStyle = strokeColor;
        ctx.lineWidth = st.active
          ? baseWidth * (1 + 0.18 * clamp(1 - elapsed / st.decayRate, 0, 1))
          : baseWidth;
        ctx.beginPath();
        ctx.moveTo(0, sy);
        ctx.quadraticCurveTo(midX, midY, bridgeX, sy);
        ctx.stroke();

        if (palmGlowAlpha > 0.01) {
          ctx.fillStyle = `rgba(255, 179, 0, ${(0.78 * palmGlowAlpha).toFixed(3)})`;
          ctx.beginPath();
          ctx.arc(bridgeX, sy, s(2.0), 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // 4) Finger position dots (#00FF88) - reads localX / localY directly from chord output
      if (displayChord) {
        const outerR = geom.G.STRING_SPACING_PX * 0.65;
        const midR = geom.G.STRING_SPACING_PX * 0.44;
        const innerR = geom.G.STRING_SPACING_PX * 0.20;

        // Optional barre capsule when isBarreChord is true (uses exact precomputed localX/localY)
        if (displayChord.isBarreChord && displayChord.barreFret !== null) {
          const barred = displayChord.strings.filter(
            (cs) => !cs.muted && cs.fret === displayChord.barreFret,
          );
          if (barred.length >= 2) {
            const bx = barred[0].localX;
            const minY = Math.min(...barred.map((cs) => cs.localY));
            const maxY = Math.max(...barred.map((cs) => cs.localY));
            ctx.strokeStyle = "rgba(0, 255, 136, 0.48)";
            ctx.lineWidth = midR * 1.4;
            ctx.beginPath();
            ctx.moveTo(bx, minY);
            ctx.lineTo(bx, maxY);
            ctx.stroke();
          }
        }

        for (const cs of displayChord.strings) {
          if (cs.muted) {
            const mx = cs.localX - s(7.5);
            const r = s(2.1);
            ctx.strokeStyle = "rgba(200, 200, 220, 0.48)";
            ctx.lineWidth = s(1.0);
            ctx.beginPath();
            ctx.moveTo(mx - r, cs.localY - r); ctx.lineTo(mx + r, cs.localY + r);
            ctx.moveTo(mx + r, cs.localY - r); ctx.lineTo(mx - r, cs.localY + r);
            ctx.stroke();
          } else if (cs.fret > 0) {
            // Outer glow
            ctx.beginPath();
            ctx.arc(cs.localX, cs.localY, outerR, 0, Math.PI * 2);
            ctx.fillStyle = "rgba(0, 255, 136, 0.22)";
            ctx.fill();

            // Middle ring
            ctx.beginPath();
            ctx.arc(cs.localX, cs.localY, midR, 0, Math.PI * 2);
            ctx.strokeStyle = "rgba(0, 255, 136, 0.72)";
            ctx.lineWidth = s(1.4);
            ctx.stroke();

            // Inner dot
            ctx.beginPath();
            ctx.arc(cs.localX, cs.localY, innerR, 0, Math.PI * 2);
            ctx.fillStyle = "#00FF88";
            ctx.fill();
          } else {
            ctx.beginPath();
            ctx.arc(cs.localX - s(7.5), cs.localY, s(2.2), 0, Math.PI * 2);
            ctx.strokeStyle = "rgba(0, 255, 136, 0.72)";
            ctx.lineWidth = s(1.0);
            ctx.stroke();
          }
        }
      }

      return anyActive;
    }

    // ── Main Render Pass (Sections 5 & 7) ───────────────────────────────────
    function drawScene(now: number, W: number, H: number, dpr: number) {
      if (W <= 0 || H <= 0) return;
      const p = propsRef.current;

      if (lastMuteLabelSent === "Muted" && now >= mutedBannerUntil) {
        pushMuteLabel(palmMuteActive ? "Palm mute" : null);
      }
      if (confirmedEntry && now - confirmedEntry.lastSeenAt > CHORD_GRACE_MS) {
        confirmedEntry = null;
        emitChord(null, null);
      } else if (!confirmedEntry && lastChordEmitSig === "MUTE" && now >= fretMuteUntil) {
        emitChord(null, null);
      }

      // SECTION 7: Only redraw offscreen canvas when invalidated (startup, calibration, recalibration, resize)
      if (offscreenDirty) {
        const bakeRes = clamp(dpr * Math.max(1, guitarState.scale), 1, 3);
        offBounds = paintStaticGuitarOffscreen(offscreenCanvas, geom, bakeRes);
        offscreenDirty = false;
      }

      g2.clearRect(0, 0, W, H);

      const useLivePose = p.active && guitarState.poseInitialized;
      // Locked uniform scale — read straight from guitarState.scale, NEVER recomputed per frame!
      const scale = guitarState.scale;
      // When idle (before hands are first seen), center the full headstock-to-tail silhouette neatly.
      const silhouetteCenterX = (geom.G.TOTAL_LENGTH_PX - geom.G.HEADSTOCK_LENGTH_PX) * 0.5;
      const drawAngle = useLivePose ? guitarState.angle : -0.07;
      const origin = useLivePose
        ? liveOrigin()
        : {
            x: W * 0.5 - (silhouetteCenterX - geom.G.NECK_LENGTH_PX * 0.5) * scale * Math.cos(drawAngle),
            y: H * 0.54 - (silhouetteCenterX - geom.G.NECK_LENGTH_PX * 0.5) * scale * Math.sin(drawAngle),
          };

      // Rigid-body uniform transform with anatomical palm anchor + perpendicular neck offset
      g2.save();
      g2.translate(origin.x, origin.y);
      g2.rotate(drawAngle);
      g2.scale(scale, scale); // ← uniform scale, locked
      g2.translate(-geom.G.NECK_LENGTH_PX / 2, 0);
      g2.drawImage(
        offscreenCanvas,
        offBounds.offOriginX,
        offBounds.offOriginY,
        offBounds.offW,
        offBounds.offH,
      );
      const anyActive = drawDynamicElements(g2, now, scale, drawAngle);
      g2.restore();

      // Single canvas-level CSS drop-shadow when ANY string is active (never per-string)
      if (anyActive !== canvasGlowOn) {
        canvasGlowOn = anyActive;
        canvas.style.filter = anyActive ? ACTIVE_CANVAS_FILTER : "none";
      }

      // Optional hand skeleton & palm-anchor pivot guide (only when toggled on in Settings)
      if (p.active && p.showSkeleton) {
        const palmOffsetRatio = p.palmOffsetRatio ?? DEFAULT_PALM_OFFSET_RATIO;
        const fretLm = roleFret ? lastLm[roleFret] : undefined;
        const strumLm = roleStrum ? lastLm[roleStrum] : undefined;
        const np = fretLm ? computePalmAnchor(fretLm, palmOffsetRatio) : undefined;
        const bp = strumLm ? computePalmAnchor(strumLm, palmOffsetRatio) : undefined;
        if (fretLm && np) {
          g2.strokeStyle = "rgba(245, 158, 11, 0.55)";
          g2.lineWidth = 1.5;
          g2.beginPath(); g2.moveTo(fretLm[0].x, fretLm[0].y); g2.lineTo(np.x, np.y); g2.stroke();
          g2.beginPath(); g2.arc(np.x, np.y, 4.5, 0, Math.PI * 2);
          g2.strokeStyle = "#f59e0b"; g2.lineWidth = 2; g2.stroke();
        }
        if (strumLm && bp) {
          g2.strokeStyle = "rgba(56, 189, 248, 0.55)";
          g2.lineWidth = 1.5;
          g2.beginPath(); g2.moveTo(strumLm[0].x, strumLm[0].y); g2.lineTo(bp.x, bp.y); g2.stroke();
          g2.beginPath(); g2.arc(bp.x, bp.y, 4.5, 0, Math.PI * 2);
          g2.strokeStyle = "#38bdf8"; g2.lineWidth = 2; g2.stroke();
        }
        if (np && bp) {
          g2.save();
          g2.setLineDash([4, 4]);
          g2.strokeStyle = "rgba(255,255,255,0.28)";
          g2.lineWidth = 1;
          g2.beginPath(); g2.moveTo(np.x, np.y); g2.lineTo(bp.x, bp.y); g2.stroke();
          g2.restore();
        }
        if (guitarState.poseInitialized) {
          const offsetPt = liveOrigin();
          g2.beginPath();
          g2.arc(guitarState.x, guitarState.y, 2.8, 0, Math.PI * 2);
          g2.fillStyle = "rgba(255,255,255,0.38)";
          g2.fill();
          g2.beginPath();
          g2.arc(offsetPt.x, offsetPt.y, 4.5, 0, Math.PI * 2);
          g2.fillStyle = "rgba(255,179,0,0.92)";
          g2.fill();
        }
        (["left", "right"] as Side[]).forEach((side) => {
          const lm = lastLm[side];
          if (!lm) return;
          const isStrum = side === roleStrum;
          const isFret = side === roleFret;
          const color = isStrum ? "#38bdf8" : isFret ? "#f59e0b" : "#94a3b8";
          g2.strokeStyle = color;
          g2.lineWidth = 2;
          g2.globalAlpha = 0.82;
          HAND_BONES.forEach(([a, b]) => {
            g2.beginPath(); g2.moveTo(lm[a].x, lm[a].y); g2.lineTo(lm[b].x, lm[b].y); g2.stroke();
          });
          g2.globalAlpha = 1;
          g2.fillStyle = color;
          lm.forEach((pt, idx) => {
            g2.beginPath();
            g2.arc(pt.x, pt.y, [4, 8, 12, 16].includes(idx) ? 3.2 : 2.2, 0, Math.PI * 2);
            g2.fill();
          });
          if (isStrum) {
            [8, 0].forEach((idx) => {
              g2.beginPath();
              g2.arc(lm[idx].x, lm[idx].y, 6, 0, Math.PI * 2);
              g2.strokeStyle = color; g2.lineWidth = 2; g2.stroke();
            });
          }
        });
      }
    }

    const loop = () => {
      if (stopped) return;
      raf = requestAnimationFrame(loop);
      const now = performance.now();
      const W = box.clientWidth;
      const H = box.clientHeight;
      const dpr = Math.min(2, window.devicePixelRatio || 1);

      syncCanvasAndResolution(W, H, dpr, now);
      syncTuningIfChanged();
      g2.setTransform(dpr, 0, 0, dpr, 0, 0);

      // Respond immediately to "Flip Hands" without waiting for a new video frame
      if (propsRef.current.handedness !== prevPropHandedness) {
        const nextH = propsRef.current.handedness;
        prevPropHandedness = nextH;
        if (nextH !== detectedHandedness) {
          detectedHandedness = nextH;
          roleFret = detectedHandedness ? fretSideFor(detectedHandedness) : null;
          roleStrum = detectedHandedness ? strumSideFor(detectedHandedness) : null;
          prevRoleFret = roleFret;
          resetChordDetector();
          propsRef.current.onRoles(roleFret, roleStrum);
        }
      }

      // Respond immediately to manual "↺ Recalibrate Guitar Size" trigger once tracker is ready
      if (propsRef.current.active && landmarker && propsRef.current.recalibrate !== recalHandledRef.current) {
        recalHandledRef.current = propsRef.current.recalibrate;
        recalibrate(now, null, true);
      }

      if (
        propsRef.current.active &&
        landmarker &&
        video.readyState >= 2 &&
        video.videoWidth > 0 &&
        video.currentTime !== lastVideoTime
      ) {
        lastVideoTime = video.currentTime;
        try {
          processFrame(landmarker.detectForVideo(video, now), now, W, H);
        } catch {
          // Skip transient MediaPipe inference error
        }
      }

      if (propsRef.current.active && calibActive) {
        stepCalibration(now);
      }

      drawScene(now, W, H, dpr);
    };

    const onWindowResize = () => {
      if (stopped) return;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      syncCanvasAndResolution(box.clientWidth, box.clientHeight, dpr, performance.now());
    };
    window.addEventListener("resize", onWindowResize);

    raf = requestAnimationFrame(loop);

    if (!props.active) {
      setStatus("");
      setMuteLabel(null);
      setCalibUI((prev) => (prev.active ? { ...prev, active: false } : prev));
    } else {
      (async () => {
        try {
          setStatus("Starting camera…");
          stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
            audio: false,
          });
          if (stopped) {
            stream.getTracks().forEach((track) => track.stop());
            return;
          }
          video.srcObject = stream;
          await video.play();
          setStatus("Loading hand model…");
          landmarker = await loadLandmarker();
          if (stopped) return;

          if (propsRef.current.recalibrate !== recalHandledRef.current) {
            recalHandledRef.current = propsRef.current.recalibrate;
            recalibrate(performance.now(), null, true);
          } else if (guitarState.calibrated) {
            setCalibrated(true);
            setStatus(`Size locked · ${guitarState.scale.toFixed(2)}×`);
          } else {
            setCalibrated(false);
            setStatus("Show both hands to calibrate");
          }
        } catch (e) {
          if (stopped) return;
          setStatus(e instanceof Error ? `Error: ${e.message}` : String(e));
        }
      })();
    }

    return () => {
      stopped = true;
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", onWindowResize);
      if (resizeTimer !== null) window.clearTimeout(resizeTimer);
      cancelCalibRef.current = null;
      canvas.style.filter = "none";
      stream?.getTracks().forEach((t) => t.stop());
      video.srcObject = null;
      if (props.active) {
        propsRef.current.engine.setPalmMute(false);
        propsRef.current.onChord(null, null);
        propsRef.current.onSongChordMatch?.(null);
        propsRef.current.onRoles(null, null);
        propsRef.current.onNeck({
          spacing: guitarState.calibrated ? geom.G.STRING_SPACING_PX * guitarState.scale : null,
          length: geom.G.NECK_LENGTH_PX * guitarState.scale,
          scale: guitarState.scale,
          locked: guitarState.calibrated,
          calibrating: false,
        });
      }
    };
  }, [props.active]);

  const badgeText = muteLabel ?? status;
  const ringCircumference = 2 * Math.PI * 28;
  const ringOffset = ringCircumference * (1 - calibUI.progress);

  return (
    <div ref={boxRef} className="guitar-stage relative h-full w-full overflow-hidden rounded-2xl bg-[#0c0d11] ring-1 ring-white/10">
      <video
        ref={videoRef}
        playsInline
        muted
        className={`absolute inset-0 h-full w-full object-cover transition-opacity duration-300 ${
          props.active ? "opacity-100" : "opacity-0"
        }`}
        style={{ transform: "scaleX(-1)" }}
      />

      {/* Unified Canvas compositing cached static SG offscreen canvas + dynamic strings/indicators */}
      <canvas
        id="guitar-strings"
        ref={canvasRef}
        className="guitar-strings-canvas pointer-events-none absolute inset-0 h-full w-full"
      />

      {/* Section 4 — 3-second calibration countdown overlay */}
      {props.active && calibUI.active && (
        <div className="calib-overlay" role="status" aria-live="polite">
          <div className="calib-card">
            <div className="calib-ring-wrap">
              <svg viewBox="0 0 68 68" className="calib-ring" aria-hidden="true">
                <circle cx="34" cy="34" r="28" className="calib-ring-track" />
                <circle
                  cx="34"
                  cy="34"
                  r="28"
                  className="calib-ring-fill"
                  strokeDasharray={ringCircumference}
                  strokeDashoffset={calibUI.waitingForHands ? ringCircumference : ringOffset}
                />
              </svg>
              <span className="calib-count">
                {calibUI.waitingForHands ? "…" : calibUI.secondsLeft}
              </span>
            </div>

            <p className="calib-title">
              {calibUI.waitingForHands
                ? "Hold both hands in playing position…"
                : `Hold your hands in playing position… ${calibUI.secondsLeft}`}
            </p>
            <p className="calib-sub">
              {calibUI.reason
                ? calibUI.reason
                : calibUI.waitingForHands
                  ? "Countdown starts as soon as both wrists are visible"
                  : `Sampling wrist span (${calibUI.samples} readings · median lock)`}
            </p>

            {calibUI.canCancel && (
              <button
                type="button"
                className="calib-cancel"
                onClick={() => cancelCalibRef.current?.()}
              >
                Keep current size
              </button>
            )}
          </div>
        </div>
      )}

      {badgeText && (
        <div className="absolute left-4 bottom-4 flex items-center gap-2 rounded-full bg-black/55 px-3 py-1.5 backdrop-blur">
          <span
            className={`h-1.5 w-1.5 rounded-full ${
              muteLabel === "Muted"
                ? "bg-rose-400"
                : muteLabel === "Palm mute"
                  ? "bg-amber-400"
                  : calibUI.active
                    ? "bg-amber-400"
                    : props.active
                      ? calibrated
                        ? "bg-emerald-400"
                        : "bg-sky-400"
                      : "bg-zinc-600"
            }`}
          />
          <span className="text-[10px] font-medium text-white/80">{badgeText}</span>
        </div>
      )}
    </div>
  );
}