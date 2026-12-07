import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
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
import {
  convoluteSongStep,
  type ElectricGuitarSong,
} from "../lib/song";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm";
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const GUITAR_GLB_URL = "/models/guitar.glb";

let landmarkerPromise: Promise<HandLandmarker> | null = null;

function loadLandmarker(): Promise<HandLandmarker> {
  if (!landmarkerPromise) {
    landmarkerPromise = (async () => {
      const vision = await FilesetResolver.forVisionTasks(WASM_URL);
      const common = {
        runningMode: "VIDEO" as const,
        numHands: 2,
        minHandDetectionConfidence: 0.55,
        minHandPresenceConfidence: 0.55,
        minTrackingConfidence: 0.55,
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

// ── Locked Section 3A: Natural SG electric guitar proportions (at 1280px ref) ──
export const GUITAR_CONSTANTS = Object.freeze({
  TOTAL_LENGTH_PX: 820,
  NECK_LENGTH_PX: 451,
  NUT_WIDTH_PX: 36,
  BODY_JOIN_WIDTH_PX: 46,
  HEADSTOCK_LENGTH_PX: 148,
  BODY_LENGTH_PX: 369,
  BODY_MAX_WIDTH_PX: 296,
  TOTAL_STRING_SPREAD_PX: 38,
  STRING_SPACING_PX: 7.6,
  ASPECT_RATIO: 820 / 296,
});

type GuitarConstants = typeof GUITAR_CONSTANTS;

function computeFretPositions(neckLengthPx: number): readonly number[] {
  const arr: number[] = [];
  for (let n = 0; n <= FRET_COUNT; n++) {
    arr.push(neckLengthPx * (1 - 1 / Math.pow(2, n / 12)));
  }
  return Object.freeze(arr);
}

function computeStringPixelY(totalSpreadPx: number, spacingPx: number): readonly number[] {
  const arr = new Array<number>(STRINGS);
  arr[5] = -totalSpreadPx / 2;                   // high e (top on screen)
  arr[4] = -totalSpreadPx / 2 + spacingPx * 1;   // B
  arr[3] = -totalSpreadPx / 2 + spacingPx * 2;   // G
  arr[2] = -totalSpreadPx / 2 + spacingPx * 3;   // D
  arr[1] = -totalSpreadPx / 2 + spacingPx * 4;   // A
  arr[0] = +totalSpreadPx / 2;                   // low E (bottom on screen)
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

// ── Quick Keyboard Chord Bank (Keys 1–8; frets ordered [E2, A2, D3, G3, B3, E4]) ──
export type QuickChordPreset = {
  keyNum: number;
  name: string;
  frets: readonly (number | null)[];
  fretPosition: number;
  isBarreChord?: boolean;
  barreFret?: number | null;
};

export const QUICK_CHORD_BANK: readonly QuickChordPreset[] = Object.freeze([
  { keyNum: 1, name: "E5", frets: [0, 2, 2, null, null, null], fretPosition: 1 },
  { keyNum: 2, name: "G5", frets: [3, 5, 5, null, null, null], fretPosition: 3 },
  { keyNum: 3, name: "A5", frets: [5, 7, 7, null, null, null], fretPosition: 5 },
  { keyNum: 4, name: "D5", frets: [null, 5, 7, 7, null, null], fretPosition: 5 },
  { keyNum: 5, name: "C5", frets: [null, 3, 5, 5, null, null], fretPosition: 3 },
  { keyNum: 6, name: "Em", frets: [0, 2, 2, 0, 0, 0], fretPosition: 1 },
  { keyNum: 7, name: "Am", frets: [null, 0, 2, 2, 1, 0], fretPosition: 1 },
  { keyNum: 8, name: "G", frets: [3, 2, 0, 0, 3, 3], fretPosition: 1 },
]);

function computeFingerNumbers(chord: ConfirmedChord): Map<number, number> {
  const map = new Map<number, number>();
  const fretted = chord.strings
    .filter((cs) => !cs.muted && cs.fret > 0)
    .sort((a, b) => (a.fret !== b.fret ? a.fret - b.fret : a.stringIndex - b.stringIndex));

  let nextFinger = 1;
  if (chord.isBarreChord && chord.barreFret !== null) {
    for (const cs of fretted) {
      if (cs.fret === chord.barreFret) map.set(cs.stringIndex, 1);
    }
    nextFinger = 2;
  }

  let lastFret = -1;
  for (const cs of fretted) {
    if (map.has(cs.stringIndex)) continue;
    if (lastFret !== -1 && cs.fret > lastFret && nextFinger < 4) {
      nextFinger += 1;
    }
    map.set(cs.stringIndex, Math.min(4, nextFinger));
    lastFret = cs.fret;
    if (nextFinger < 4) nextFinger += 1;
  }
  return map;
}

// Reference hardware X positions (at 1280px ref, scaled strictly by `rs`)
const REF_BRIDGE_X = 608;
const REF_TAILPIECE_X = 656;
const REF_TUNER_POSTS: ReadonlyArray<{ x: number; y: number; buttonY: number }> = Object.freeze([
  { x: -38, y: 16, buttonY: 42 },    // string 0 (low E, bottom)
  { x: -76, y: 18, buttonY: 45 },    // string 1 (A)
  { x: -114, y: 20, buttonY: 48 },   // string 2 (D)
  { x: -114, y: -20, buttonY: -48 }, // string 3 (G)
  { x: -76, y: -18, buttonY: -45 },  // string 4 (B)
  { x: -38, y: -16, buttonY: -42 },  // string 5 (high e, top)
]);

// Exact GLB coordinate anchors from Solid-body electric guitar (Innerscene CC0)
const GLB_NUT_Y = 0.7677;
const GLB_BRIDGE_Y = 0.1200;
const GLB_STRING_Z = 0.0432;
const GLB_UNIT_TO_REF_PX = REF_BRIDGE_X / (GLB_NUT_Y - GLB_BRIDGE_Y); // ~938.706 px/m

// ── Calibration countdown constants ─────────────────────────────────────────
const CALIB_DURATION_MS = 3000;
const CALIB_SAMPLE_INTERVAL_MS = 100;
const RESIZE_RECALIB_DEBOUNCE_MS = 280;

// ── String vibration (Tone.js synced) ───────────────────────────────────────
const VISUAL_STRING_HZ: readonly number[] = [7.5, 9.2, 11.4, 14.0, 17.2, 21.0];
const NORMAL_DECAY_SEC = 1.8;
const PALM_MUTE_DECAY_SEC = 0.08;
const AMPLITUDE_RATIO = 0.36;
const AMPLITUDE_STOP_PX = 0.25;

// ── Tier 1: Chord detection (fretting hand) ─────────────────────────────────
const CHORD_HOLD_MS = 130;
const CHORD_GRACE_MS = 850;

// ── Pro-Response Tier 2: Strum detection (fast wrist flicks & downstrokes) ──
const STRUM_MIN_VELOCITY = 0.004;      // string spacings per ms — catches fast flicks
const STRUM_VERTICAL_RATIO = 1.15;     // accepts natural diagonal wrist sweeps
const STRING_HIT_PADDING_RATIO = 0.48; // 96% string coverage for zero-drop crossings
const CHORD_STRUM_WINDOW_MS = 75;      // 2+ strings within 75ms = chord strum
const SINGLE_STRING_WINDOW_MS = 26;    // 1 string + 26ms idle = crisp single pluck
const STRING_REHIT_COOLDOWN_MS = 55;   // prevents duplicate bounce while enabling fast riffs
const CHORD_CHANGE_STRUM_GRACE_MS = 60;
const STRUM_VELOCITY_DEADZONE = 0.0022;
const STRUM_VELOCITY_MAX = 0.032;
const STRUM_GAP_MS = 160;
const STROKE_IDLE_MS = 110;
const PALM_MUTE_HOLD_MS = 65;
const FIST_MUTE_HOLD_MS = 65;

const FRET_FILTER_PARAMS = { minCutoff: 2.4, beta: 0.12, dCutoff: 1.0 } as const;
const STRUM_FILTER_PARAMS = { minCutoff: 2.2, beta: 1.25, dCutoff: 1.0 } as const;

function normalizeStrumVelocity(rawVelocity: number): number {
  if (rawVelocity < STRUM_VELOCITY_DEADZONE) return 0;
  const t =
    (rawVelocity - STRUM_VELOCITY_DEADZONE) /
    (STRUM_VELOCITY_MAX - STRUM_VELOCITY_DEADZONE);
  const clamped = Math.min(t, 1.0);
  return Math.max(0.28, clamped * clamped);
}

// ── Transform smoothing (position & rotation ONLY; scale is locked) ─────────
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
  palmOffsetRatio?: number;
  neckPerpOffset?: number;
  handedness: Handedness | null;
  onHandedness: (handedness: Handedness) => void;
  previewChord?: PreviewChord;
  selectedSong?: ElectricGuitarSong | null;
  onSongProgress?: (stepIndex: number, totalSteps: number, stepLabel: string) => void;
  recalibrate: number;
  onChord: (chord: ConfirmedChord | null, specialGesture?: "mute" | null) => void;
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
  progress: number;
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
  middle: Contact;
  wrist: Contact;
  strokeId: number;
  strokeDir: number;
  strokeFastAt: number;
  lastStringHitAt: number[];
  strumBuffer: StrumBufferEntry[];
  strumStartTime: number;
};

type Sample = { c: Contact; dx: number; dy: number; dt: number; gx: number; gy: number; speed: number };

type StringState = {
  active: boolean;
  amplitude: number;
  decayRate: number;
  frequency: number;
  phase: number;
  startTime: number;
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

function paintPalmGlowOffscreen(glowCanvas: HTMLCanvasElement, radius: number) {
  const size = Math.max(4, Math.ceil(radius * 2));
  glowCanvas.width = size;
  glowCanvas.height = size;
  const ctx = glowCanvas.getContext("2d")!;
  const half = size * 0.5;
  ctx.clearRect(0, 0, size, size);
  const glow = ctx.createRadialGradient(half, half, radius * 0.08, half, half, radius);
  glow.addColorStop(0, "rgba(255, 179, 0, 0.44)");
  glow.addColorStop(0.55, "rgba(255, 179, 0, 0.16)");
  glow.addColorStop(1, "rgba(255, 179, 0, 0)");
  ctx.fillStyle = glow;
  ctx.beginPath();
  ctx.arc(half, half, radius, 0, Math.PI * 2);
  ctx.fill();
}

// ── Procedural Studio Environment & Rosewood Grain for Crisp 3D PBR Reflections ──
function createStudioEnvTexture(renderer: THREE.WebGLRenderer): THREE.Texture {
  const envCanvas = document.createElement("canvas");
  envCanvas.width = 512;
  envCanvas.height = 256;
  const ctx = envCanvas.getContext("2d")!;

  const bg = ctx.createLinearGradient(0, 0, 0, 256);
  bg.addColorStop(0, "#505a6e");
  bg.addColorStop(0.45, "#2b303d");
  bg.addColorStop(0.75, "#1b1e26");
  bg.addColorStop(1, "#353b4a");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, 512, 256);

  ctx.fillStyle = "#ffffff";
  ctx.fillRect(60, 18, 160, 44);
  ctx.fillRect(290, 22, 150, 38);

  const warm = ctx.createLinearGradient(0, 80, 0, 180);
  warm.addColorStop(0, "rgba(255, 226, 188, 0.9)");
  warm.addColorStop(1, "rgba(255, 195, 130, 0.15)");
  ctx.fillStyle = warm;
  ctx.fillRect(18, 86, 68, 92);

  const cool = ctx.createLinearGradient(0, 70, 0, 190);
  cool.addColorStop(0, "rgba(180, 215, 255, 0.95)");
  cool.addColorStop(1, "rgba(120, 170, 240, 0.2)");
  ctx.fillStyle = cool;
  ctx.fillRect(410, 76, 82, 105);

  const tex = new THREE.CanvasTexture(envCanvas);
  tex.mapping = THREE.EquirectangularReflectionMapping;
  tex.colorSpace = THREE.SRGBColorSpace;

  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();
  const rt = pmrem.fromEquirectangular(tex);
  tex.dispose();
  pmrem.dispose();
  return rt.texture;
}

function createRosewoodTexture(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = 256;
  c.height = 512;
  const ctx = c.getContext("2d")!;
  ctx.fillStyle = "#36201c";
  ctx.fillRect(0, 0, 256, 512);
  for (let x = 0; x < 256; x += 2) {
    const n = Math.sin(x * 0.23) * 0.5 + Math.cos(x * 0.61) * 0.5;
    ctx.fillStyle = n > 0 ? "rgba(22, 11, 10, 0.28)" : "rgba(86, 52, 44, 0.16)";
    ctx.fillRect(x, 0, 2, 512);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  return tex;
}

// ── 3D Guitar Scene Controller (True PerspectiveCamera + PBR Studio Lighting) ──
type String3DMesh = {
  headMesh: THREE.Mesh;
  neckMesh: THREE.Mesh;
  ghostMesh: THREE.Mesh;
  tailMesh: THREE.Mesh;
  mat: THREE.MeshStandardMaterial;
  ghostMat: THREE.MeshBasicMaterial;
  baseGeo: THREE.BufferGeometry;
  basePos: Float32Array;
  ghostGeo: THREE.BufferGeometry;
};

type Guitar3DScene = {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  rootGroup: THREE.Group;
  tiltGroup: THREE.Group;
  modelReady: boolean;
  strings3D: String3DMesh[];
  disposed: boolean;
  syncSize: (w: number, h: number, dpr: number) => void;
  updateAndRender: (
    origin: Pt,
    drawAngle: number,
    scale: number,
    geom: RuntimeGeometry,
    strings: StringState[],
    now: number,
    isPalmMuted: boolean,
    viewH: number,
  ) => void;
  dispose: () => void;
};

function createGuitar3DScene(canvas3D: HTMLCanvasElement): Guitar3DScene {
  const renderer = new THREE.WebGLRenderer({
    canvas: canvas3D,
    alpha: true,
    antialias: true,
    powerPreference: "high-performance",
  });
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.28;
  renderer.setClearColor(0x000000, 0);

  const scene = new THREE.Scene();
  const envTex = createStudioEnvTexture(renderer);
  const rosewoodTex = createRosewoodTexture();
  scene.environment = envTex;

  const fovDeg = 32;
  const camera = new THREE.PerspectiveCamera(fovDeg, 16 / 9, 20, 5000);
  camera.position.set(640, 360, 1200);
  camera.lookAt(640, 360, 0);

  const hemiLight = new THREE.HemisphereLight(0xf4f8ff, 0x262936, 1.45);
  scene.add(hemiLight);

  const keyLight = new THREE.DirectionalLight(0xffffff, 2.4);
  keyLight.position.set(-240, 460, 880);
  scene.add(keyLight);

  const rimLight = new THREE.DirectionalLight(0x9ec5ff, 1.55);
  rimLight.position.set(520, -340, 560);
  scene.add(rimLight);

  const fillLight = new THREE.DirectionalLight(0xffe4c4, 0.95);
  fillLight.position.set(180, 260, 480);
  scene.add(fillLight);

  const rootGroup = new THREE.Group();
  const tiltGroup = new THREE.Group();
  rootGroup.add(tiltGroup);
  scene.add(rootGroup);

  const strings3D: String3DMesh[] = [];
  const stringGroup = new THREE.Group();
  tiltGroup.add(stringGroup);

  const baseGeom1280 = buildRuntimeGeometry(1);
  const segs = 40;
  const stringZ = GLB_STRING_Z * GLB_UNIT_TO_REF_PX;

  for (let i = 0; i < STRINGS; i++) {
    const syWorld = -baseGeom1280.stringPixelY[i];
    const tuner = REF_TUNER_POSTS[i];
    const tunerYWorld = -tuner.y;
    const isWound = i < 3;
    const radius = isWound ? 1.18 - i * 0.14 : 0.68 - (i - 3) * 0.08;

    const mat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(isWound ? 0xd8cfc2 : 0xe8edf7),
      metalness: 0.92,
      roughness: isWound ? 0.28 : 0.16,
      envMapIntensity: 1.5,
      emissive: new THREE.Color(0xffb84d),
      emissiveIntensity: 0,
    });

    const ghostMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(0xfff1d6),
      transparent: true,
      opacity: 0,
      depthWrite: false,
    });

    const headCurve = new THREE.LineCurve3(
      new THREE.Vector3(tuner.x, tunerYWorld, stringZ * 0.88),
      new THREE.Vector3(0, syWorld, stringZ),
    );
    const headGeo = new THREE.TubeGeometry(headCurve, 2, radius * 0.9, 6, false);
    const headMesh = new THREE.Mesh(headGeo, mat);

    const neckCurve = new THREE.LineCurve3(
      new THREE.Vector3(0, syWorld, stringZ),
      new THREE.Vector3(REF_BRIDGE_X, syWorld, stringZ),
    );
    const baseGeo = new THREE.TubeGeometry(neckCurve, segs, radius, 8, false);
    const posAttr = baseGeo.attributes.position as THREE.BufferAttribute;
    const basePos = new Float32Array(posAttr.array.length);
    basePos.set(posAttr.array);
    const neckMesh = new THREE.Mesh(baseGeo, mat);

    const ghostGeo = new THREE.TubeGeometry(neckCurve, segs, radius * 1.45, 6, false);
    const ghostMesh = new THREE.Mesh(ghostGeo, ghostMat);

    const tailCurve = new THREE.LineCurve3(
      new THREE.Vector3(REF_BRIDGE_X, syWorld, stringZ),
      new THREE.Vector3(REF_TAILPIECE_X, syWorld, stringZ * 0.92),
    );
    const tailGeo = new THREE.TubeGeometry(tailCurve, 2, radius * 0.9, 6, false);
    const tailMesh = new THREE.Mesh(tailGeo, mat);

    stringGroup.add(headMesh, neckMesh, ghostMesh, tailMesh);
    strings3D.push({ headMesh, neckMesh, ghostMesh, tailMesh, mat, ghostMat, baseGeo, basePos, ghostGeo });
  }

  const state: Guitar3DScene = {
    renderer,
    scene,
    camera,
    rootGroup,
    tiltGroup,
    modelReady: false,
    strings3D,
    disposed: false,
    syncSize(w: number, h: number, dpr: number) {
      if (w <= 0 || h <= 0) return;
      renderer.setPixelRatio(Math.min(2, dpr));
      renderer.setSize(w, h, false);
      const fovRad = (fovDeg * Math.PI) / 180;
      const camZ = h / (2 * Math.tan(fovRad / 2));
      camera.aspect = w / h;
      camera.position.set(w * 0.5, h * 0.5, camZ);
      camera.lookAt(w * 0.5, h * 0.5, 0);
      camera.updateProjectionMatrix();
    },
    updateAndRender(origin, drawAngle, scale, geom, strings, now, isPalmMuted, viewH) {
      if (!state.modelReady) return;

      const totalScale = scale * geom.rs;
      rootGroup.position.set(origin.x, viewH - origin.y, 0);
      rootGroup.rotation.z = -drawAngle;
      rootGroup.scale.set(totalScale, totalScale, totalScale);

      const flipped = Math.cos(drawAngle) < 0;
      const targetTiltX = (flipped ? -0.22 : 0.22) + (isPalmMuted ? 0.05 : 0);
      const targetTiltY = -Math.sin(drawAngle) * 0.24 - 0.08;
      tiltGroup.rotation.x = lerp(tiltGroup.rotation.x, targetTiltX, 0.14);
      tiltGroup.rotation.y = lerp(tiltGroup.rotation.y, targetTiltY, 0.14);
      tiltGroup.position.set(-GUITAR_CONSTANTS.NECK_LENGTH_PX * 0.5, 0, 0);

      for (let i = 0; i < STRINGS; i++) {
        const st = strings[i];
        const s3d = strings3D[i];
        const posAttr = s3d.baseGeo.attributes.position as THREE.BufferAttribute;
        const arr = posAttr.array as Float32Array;
        const ghostPosAttr = s3d.ghostGeo.attributes.position as THREE.BufferAttribute;
        const ghostArr = ghostPosAttr.array as Float32Array;
        const base = s3d.basePos;

        let currentAmp = 0;
        let elapsed = 0;
        if (st.active) {
          elapsed = Math.max(0, (now - st.startTime) / 1000);
          currentAmp = st.amplitude * Math.exp(-elapsed / st.decayRate);
          if (currentAmp * scale < AMPLITUDE_STOP_PX) {
            st.active = false;
            st.amplitude = 0;
            currentAmp = 0;
          }
        }

        if (st.active && currentAmp > 0) {
          const ampRef = currentAmp / Math.max(0.25, geom.rs);
          const omega = 2 * Math.PI * st.frequency * elapsed + st.phase;
          const wave = ampRef * Math.sin(omega);
          const wave2 = ampRef * 0.35 * Math.sin(omega * 2.0 + 0.7);
          const energy = clamp(1 - elapsed / st.decayRate, 0, 1);

          s3d.mat.emissiveIntensity = energy * 0.42;
          s3d.ghostMat.opacity = energy * 0.34;

          for (let v = 0; v < arr.length; v += 3) {
            const vx = base[v];
            const u = clamp(vx / REF_BRIDGE_X, 0, 1);
            const env = Math.sin(Math.PI * u);
            const dispY = (wave + wave2) * env;
            const dispZ = Math.abs(wave) * 0.45 * env;

            arr[v] = vx;
            arr[v + 1] = base[v + 1] + dispY;
            arr[v + 2] = base[v + 2] + dispZ;

            ghostArr[v] = vx;
            ghostArr[v + 1] = base[v + 1] - dispY * 0.85;
            ghostArr[v + 2] = base[v + 2] + dispZ * 0.6;
          }
          posAttr.needsUpdate = true;
          ghostPosAttr.needsUpdate = true;
        } else if (s3d.mat.emissiveIntensity > 0.001 || s3d.ghostMat.opacity > 0.001) {
          s3d.mat.emissiveIntensity = 0;
          s3d.ghostMat.opacity = 0;
          arr.set(base);
          ghostArr.set(base);
          posAttr.needsUpdate = true;
          ghostPosAttr.needsUpdate = true;
        }
      }

      renderer.render(scene, camera);
    },
    dispose() {
      state.disposed = true;
      for (const s3d of strings3D) {
        s3d.headMesh.geometry.dispose();
        s3d.neckMesh.geometry.dispose();
        s3d.ghostMesh.geometry.dispose();
        s3d.tailMesh.geometry.dispose();
        s3d.mat.dispose();
        s3d.ghostMat.dispose();
      }
      envTex.dispose();
      rosewoodTex.dispose();
      renderer.dispose();
    },
  };

  const loader = new GLTFLoader();
  loader.load(
    GUITAR_GLB_URL,
    (gltf) => {
      if (state.disposed) return;
      const model = gltf.scene;

      const bodyMat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(0x282c38),
        metalness: 0.36,
        roughness: 0.30,
        clearcoat: 0.92,
        clearcoatRoughness: 0.14,
        envMapIntensity: 1.55,
      });

      const fretboardMat = new THREE.MeshStandardMaterial({
        map: rosewoodTex,
        color: new THREE.Color(0x8a645a),
        roughness: 0.52,
        metalness: 0.06,
        envMapIntensity: 0.95,
      });

      const chromeMat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(0xe6ecf5),
        metalness: 0.94,
        roughness: 0.16,
        envMapIntensity: 1.75,
      });

      const pickupMat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(0x161820),
        metalness: 0.25,
        roughness: 0.44,
        envMapIntensity: 1.1,
      });

      const pearlMat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(0xf6f3ec),
        metalness: 0.12,
        roughness: 0.22,
        envMapIntensity: 1.25,
      });

      const neckWoodMat = new THREE.MeshStandardMaterial({
        map: rosewoodTex,
        color: new THREE.Color(0x523932),
        roughness: 0.42,
        metalness: 0.08,
        envMapIntensity: 1.1,
      });

      model.traverse((obj) => {
        if (!(obj instanceof THREE.Mesh)) return;
        const nameLower = obj.name.toLowerCase();
        if (nameLower.startsWith("string 0")) {
          obj.visible = false;
          return;
        }
        const origMat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
        const matName = origMat?.name ?? "";

        if (nameLower.includes("fingerboard") && !nameLower.includes("marker")) {
          obj.material = fretboardMat;
        } else if (matName === "red") {
          obj.material = bodyMat;
        } else if (matName === "steel") {
          obj.material = chromeMat;
        } else if (matName === "music_ivory") {
          obj.material = pearlMat;
        } else if (matName === "music_walnut") {
          obj.material = neckWoodMat;
        } else if (matName === "black") {
          obj.material = pickupMat;
        }
      });

      const glbHolder = new THREE.Group();
      glbHolder.rotation.set(0, 0, Math.PI / 2);
      glbHolder.scale.set(GLB_UNIT_TO_REF_PX, GLB_UNIT_TO_REF_PX, GLB_UNIT_TO_REF_PX);
      glbHolder.position.set(GLB_NUT_Y * GLB_UNIT_TO_REF_PX, 0, 0);
      glbHolder.add(model);

      tiltGroup.add(glbHolder);
      state.modelReady = true;
    },
    undefined,
    () => {
      state.modelReady = false;
    },
  );

  return state;
}

// ── Smooth Foreground Hand Masking (Strumming Hand + Fretting Fingertips Over Guitar) ──
function traceHandCapsule(
  ctx: CanvasRenderingContext2D,
  lm: Pt[],
  indices: readonly number[],
  baseRadius: number,
) {
  for (let i = 0; i < indices.length - 1; i++) {
    const a = lm[indices[i]];
    const b = lm[indices[i + 1]];
    if (!a || !b) continue;
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const len = Math.hypot(dx, dy);
    if (len < 0.5) continue;
    const nx = -dy / len;
    const ny = dx / len;
    const rA = baseRadius * (1 - i * 0.09);
    const rB = baseRadius * (1 - (i + 1) * 0.09);
    const ang = Math.atan2(dy, dx);

    ctx.moveTo(a.x + nx * rA, a.y + ny * rA);
    ctx.lineTo(b.x + nx * rB, b.y + ny * rB);
    ctx.arc(b.x, b.y, rB, ang + Math.PI / 2, ang - Math.PI / 2, true);
    ctx.lineTo(a.x - nx * rA, a.y - ny * rA);
    ctx.arc(a.x, a.y, rA, ang - Math.PI / 2, ang + Math.PI / 2, true);
    ctx.closePath();
  }
}

function buildForegroundHandsPath(
  ctx: CanvasRenderingContext2D,
  strumLm: Pt[] | undefined,
  strumScale: number,
  fretLm: Pt[] | undefined,
  fretScale: number,
) {
  ctx.beginPath();

  if (strumLm && strumLm.length >= 21) {
    const rFinger = Math.max(7.5, strumScale * 0.12);
    const rThumb = Math.max(8.5, strumScale * 0.14);
    const rWrist = Math.max(19, strumScale * 0.29);

    const palmIdx = [0, 1, 2, 5, 9, 13, 17] as const;
    let cx = 0;
    let cy = 0;
    for (const idx of palmIdx) {
      cx += strumLm[idx].x;
      cy += strumLm[idx].y;
    }
    cx /= palmIdx.length;
    cy /= palmIdx.length;

    const poly: Pt[] = palmIdx.map((idx) => {
      const p = strumLm[idx];
      const vx = p.x - cx;
      const vy = p.y - cy;
      const d = Math.max(1, Math.hypot(vx, vy));
      const pad = strumScale * 0.14;
      return {
        x: p.x + (vx / d) * pad,
        y: p.y + (vy / d) * pad,
      };
    });

    for (let k = 0; k < poly.length; k++) {
      const curr = poly[k];
      const next = poly[(k + 1) % poly.length];
      const midX = (curr.x + next.x) * 0.5;
      const midY = (curr.y + next.y) * 0.5;
      if (k === 0) {
        const prev = poly[poly.length - 1];
        ctx.moveTo((prev.x + curr.x) * 0.5, (prev.y + curr.y) * 0.5);
      }
      ctx.quadraticCurveTo(curr.x, curr.y, midX, midY);
    }
    ctx.closePath();

    traceHandCapsule(ctx, strumLm, [1, 2, 3, 4], rThumb);
    traceHandCapsule(ctx, strumLm, [5, 6, 7, 8], rFinger);
    traceHandCapsule(ctx, strumLm, [9, 10, 11, 12], rFinger);
    traceHandCapsule(ctx, strumLm, [13, 14, 15, 16], rFinger * 0.95);
    traceHandCapsule(ctx, strumLm, [17, 18, 19, 20], rFinger * 0.88);

    const w = strumLm[0];
    const m9 = strumLm[9];
    const fdx = w.x - m9.x;
    const fdy = w.y - m9.y;
    const flen = Math.max(1, Math.hypot(fdx, fdy));
    const cuffEnd: Pt = {
      x: w.x + (fdx / flen) * strumScale * 1.45,
      y: w.y + (fdy / flen) * strumScale * 1.45,
    };
    traceHandCapsule(ctx, [w, cuffEnd], [0, 1], rWrist);
  }

  if (fretLm && fretLm.length >= 21) {
    const rTip = Math.max(6.8, fretScale * 0.112);
    traceHandCapsule(ctx, fretLm, [6, 7, 8], rTip);
    traceHandCapsule(ctx, fretLm, [10, 11, 12], rTip);
    traceHandCapsule(ctx, fretLm, [14, 15, 16], rTip * 0.95);
    traceHandCapsule(ctx, fretLm, [18, 19, 20], rTip * 0.88);
  }
}

export default function GuitarStage(props: StageProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const webglCanvasRef = useRef<HTMLCanvasElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const handMaskCanvasRef = useRef<HTMLCanvasElement>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const propsRef = useRef(props);
  propsRef.current = props;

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

  const manualPresetRef = useRef<QuickChordPreset | null>(null);
  const manualChordRef = useRef<ConfirmedChord | null>(null);
  const selectQuickChordRef = useRef<((preset: QuickChordPreset | null) => void) | null>(null);
  const pointerStrumHandlerRef = useRef<{
    onDown: (clientX: number, clientY: number) => void;
    onMove: (clientX: number, clientY: number) => void;
    onUp: () => void;
  } | null>(null);

  const songStepIndexRef = useRef<number>(0);
  const songCycleCountRef = useRef<number>(0);
  const songPreviewChordRef = useRef<ConfirmedChord | null>(null);

  const [status, setStatus] = useState("");
  const [muteLabel, setMuteLabel] = useState<string | null>(null);
  const [calibrated, setCalibrated] = useState(() => guitarStateRef.current!.calibrated);
  const [selectedQuickKey, setSelectedQuickKey] = useState<number | null>(null);
  const [hudChord, setHudChord] = useState<ConfirmedChord | null>(null);
  const [calibUI, setCalibUI] = useState<CalibrationUI>({
    active: false,
    secondsLeft: 3,
    progress: 0,
    samples: 0,
    waitingForHands: false,
    canCancel: false,
    reason: null,
  });

  const stringsRef = useRef<StringState[]>(createIdleStrings());
  const localSpacingRef = useRef<number>(GUITAR_CONSTANTS.STRING_SPACING_PX);
  const palmMuteRef = useRef<boolean>(false);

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

  useEffect(() => {
    songStepIndexRef.current = 0;
    songCycleCountRef.current = 0;
    const song = props.selectedSong;
    if (!song || song.steps.length === 0) {
      songPreviewChordRef.current = null;
      return;
    }
    const first = song.steps[0];
    const baseGeom = buildRuntimeGeometry(
      Math.max(320, boxRef.current?.clientWidth || REF_CANVAS_WIDTH) / REF_CANVAS_WIDTH,
    );
    const fretted = first.frets.filter((f): f is number => f !== null && f > 0);
    const built = buildChordOutput(
      {
        name: first.label,
        frets: [...first.frets],
        fretPosition: fretted.length > 0 ? Math.min(...fretted) : 0,
        isBarreChord: false,
        barreFret: null,
        confidence: 1,
      },
      baseGeom.fretPositions,
      baseGeom.stringPixelY,
      props.engine.getBaseNotes(),
      Boolean(first.palmMute),
    );
    songPreviewChordRef.current = built;
    setHudChord(built);
    props.onChord(built, null);
    props.onSongProgress?.(1, song.steps.length, first.label);
  }, [props.selectedSong]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }

      if (e.key >= "1" && e.key <= "8") {
        const idx = Number(e.key) - 1;
        const preset = QUICK_CHORD_BANK[idx];
        if (preset) {
          e.preventDefault();
          selectQuickChordRef.current?.(preset);
        }
      } else if (e.key === "0" || e.key === "Escape") {
        if (manualPresetRef.current !== null) {
          selectQuickChordRef.current?.(null);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  useEffect(() => {
    const engine = props.engine;
    const unsubPluck = engine.onPluck((ev) => {
      const i = ev.stringIndex;
      if (i < 0 || i >= STRINGS) return;
      const st = stringsRef.current[i];
      const sp = Math.max(2, localSpacingRef.current);
      st.active = true;
      st.amplitude = Math.max(0.45, clamp(ev.velocity, 0, 1) * sp * AMPLITUDE_RATIO);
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
    const webglCanvas = webglCanvasRef.current!;
    const canvas = canvasRef.current!;
    const handMaskCanvas = handMaskCanvasRef.current!;
    const box = boxRef.current!;
    const g2 = canvas.getContext("2d")!;
    const gHand = handMaskCanvas.getContext("2d")!;
    const guitarState = guitarStateRef.current!;

    const guitar3D = createGuitar3DScene(webglCanvas);

    const palmGlowCanvas = document.createElement("canvas");
    let palmGlowRs = -1;

    let cachedW = box.clientWidth || REF_CANVAS_WIDTH;
    let cachedH = box.clientHeight || 720;
    let cachedDpr = Math.min(2, window.devicePixelRatio || 1);

    let prevLogicalW = 0;
    let prevLogicalH = 0;
    let prevDpr = cachedDpr;
    let geom: RuntimeGeometry = buildRuntimeGeometry(
      Math.max(320, cachedW) / REF_CANVAS_WIDTH,
    );
    localSpacingRef.current = geom.G.STRING_SPACING_PX;
    let resizeTimer: number | null = null;

    let raf = 0;
    let stopped = false;
    let stream: MediaStream | null = null;
    let landmarker: HandLandmarker | null = null;
    let lastVideoTime = -1;

    const prevPalm: Partial<Record<Side, { x: number; y: number; t: number }>> = {};
    const lostAt: Partial<Record<Side, number>> = {};
    const lastLm: Partial<Record<Side, Pt[]>> = {};
    const lastHandScale: Partial<Record<Side, number>> = {};
    const prevCurls: Partial<Record<Side, FingerStates>> = {};
    const landmarkFilters: Partial<Record<Side, { filter: HandLandmarkFilter; role: "fret" | "strum" }>> = {};
    const strumTrackers: Partial<Record<Side, StrumTracker>> = {};
    let prevSwapHands = propsRef.current.swapHands;

    let detectedHandedness: Handedness | null = propsRef.current.handedness;
    let prevPropHandedness: Handedness | null = propsRef.current.handedness;
    let roleFret: Side | null = detectedHandedness ? fretSideFor(detectedHandedness) : null;
    let roleStrum: Side | null = detectedHandedness ? strumSideFor(detectedHandedness) : null;
    let prevRoleFret: Side | null = roleFret;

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

    let activeTuningId = propsRef.current.engine.getState().tuningId;
    let baseNotes: string[] = [...propsRef.current.engine.getBaseNotes()];

    let calibActive = false;
    let calibStartMs = 0;
    let calibLastSampleMs = -1e9;
    let calibSamples: number[] = [];
    let calibWaitingForHands = false;
    let calibPreviousScale: number | null = null;
    let calibReason: string | null = null;
    let lastCalibUiKey = "";
    let latestBothWristDist: number | null = null;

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
      setHudChord(chord);
      propsRef.current.onChord(chord, special);
      propsRef.current.onSongChordMatch?.(chord);
    }

    function buildQuickChord(preset: QuickChordPreset): ConfirmedChord {
      return buildChordOutput(
        {
          name: preset.name,
          frets: [...preset.frets],
          fretPosition: preset.fretPosition,
          isBarreChord: Boolean(preset.isBarreChord),
          barreFret: preset.barreFret ?? null,
          confidence: 1,
        },
        geom.fretPositions,
        geom.stringPixelY,
        baseNotes,
        palmMuteActive,
      );
    }

    selectQuickChordRef.current = (preset: QuickChordPreset | null) => {
      manualPresetRef.current = preset;
      setSelectedQuickKey(preset ? preset.keyNum : null);
      if (preset) {
        const built = buildQuickChord(preset);
        if (manualChordRef.current && manualChordRef.current.name !== built.name) {
          prevConfirmedChord = manualChordRef.current;
          chordChangedAt = performance.now();
        }
        manualChordRef.current = built;
        emitChord(built, null, true);
      } else {
        manualChordRef.current = null;
        emitChord(songPreviewChordRef.current ?? confirmedEntry?.chord ?? null, null, true);
      }
    };

    if (manualPresetRef.current) {
      manualChordRef.current = buildQuickChord(manualPresetRef.current);
      emitChord(manualChordRef.current, null, true);
    }

    function syncTuningIfChanged() {
      const eng = propsRef.current.engine;
      const engState = eng.getState();
      if (engState.tuningId === activeTuningId) return;
      activeTuningId = engState.tuningId;
      baseNotes = [...eng.getBaseNotes()];
      if (manualPresetRef.current) {
        manualChordRef.current = buildQuickChord(manualPresetRef.current);
        emitChord(manualChordRef.current, null, true);
      }
      if (confirmedEntry) {
        confirmedEntry = {
          ...confirmedEntry,
          chord: recomputeChordForTuning(confirmedEntry.chord, baseNotes, confirmedEntry.naming),
        };
        if (!manualChordRef.current && !songPreviewChordRef.current) {
          emitChord(confirmedEntry.chord, null, true);
        }
      }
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
        if (manualChordRef.current) {
          const renamedManual = withPalmMuteName(manualChordRef.current.name, combined);
          if (renamedManual !== manualChordRef.current.name) {
            manualChordRef.current = { ...manualChordRef.current, name: renamedManual };
            emitChord(manualChordRef.current, null, true);
          }
        }
        if (confirmedEntry) {
          const renamed = withPalmMuteName(confirmedEntry.chord.name, combined);
          if (renamed !== confirmedEntry.chord.name) {
            confirmedEntry = {
              ...confirmedEntry,
              chord: { ...confirmedEntry.chord, name: renamed },
            };
            if (!manualChordRef.current && !songPreviewChordRef.current) {
              emitChord(confirmedEntry.chord, null, true);
            }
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

    function calibrate(wristDistancePx: number) {
      const rawScale = wristDistancePx / geom.G.NECK_LENGTH_PX;
      const calibratedScale = clamp(rawScale, MIN_SCALE, MAX_SCALE);
      guitarState.scale = calibratedScale;
      guitarState.calibrated = true;
      saveScale(calibratedScale);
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
          calibWaitingForHands = true;
          pushCalibUI(now);
        }
        return;
      }

      pushCalibUI(now);
    }

    function syncCanvasAndResolution(W: number, H: number, dpr: number) {
      if (W <= 0 || H <= 0) return;
      const targetW = Math.round(W * dpr);
      const targetH = Math.round(H * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
        handMaskCanvas.width = targetW;
        handMaskCanvas.height = targetH;
        guitar3D.syncSize(W, H, dpr);
      }

      const widthChanged = prevLogicalW > 0 && Math.abs(W - prevLogicalW) > 4;
      const dprChanged = prevLogicalW > 0 && Math.abs(dpr - prevDpr) > 0.01;

      if (prevLogicalW === 0) {
        prevLogicalW = W;
        prevLogicalH = H;
        prevDpr = dpr;
        geom = buildRuntimeGeometry(Math.max(320, W) / REF_CANVAS_WIDTH);
        localSpacingRef.current = geom.G.STRING_SPACING_PX;
        guitar3D.syncSize(W, H, dpr);
        if (manualPresetRef.current) {
          manualChordRef.current = buildQuickChord(manualPresetRef.current);
          emitChord(manualChordRef.current, null, true);
        }
        reportNeck();
      } else if (widthChanged || dprChanged) {
        if (guitarState.poseInitialized && prevLogicalW > 0 && prevLogicalH > 0) {
          guitarState.x = (guitarState.x / prevLogicalW) * W;
          guitarState.y = (guitarState.y / prevLogicalH) * H;
        }
        prevLogicalW = W;
        prevLogicalH = H;
        prevDpr = dpr;
        geom = buildRuntimeGeometry(Math.max(320, W) / REF_CANVAS_WIDTH);
        localSpacingRef.current = geom.G.STRING_SPACING_PX;
        guitar3D.syncSize(W, H, dpr);
        if (manualChordRef.current) {
          manualChordRef.current = rebindChordCoordinates(
            manualChordRef.current,
            geom.fretPositions,
            geom.stringPixelY,
          );
          emitChord(manualChordRef.current, null, true);
        }
        if (confirmedEntry) {
          confirmedEntry = {
            ...confirmedEntry,
            chord: rebindChordCoordinates(confirmedEntry.chord, geom.fretPositions, geom.stringPixelY),
          };
          if (!manualChordRef.current && !songPreviewChordRef.current) {
            emitChord(confirmedEntry.chord, null, true);
          }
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
      } else {
        prevLogicalH = H;
      }
    }

    function liveOrigin(): Pt {
      const perp = neckPerpVector(guitarState.angle);
      const perpMult = propsRef.current.neckPerpOffset ?? DEFAULT_NECK_PERP_OFFSET;
      const neckPerpOffsetPx = geom.G.STRING_SPACING_PX * perpMult * guitarState.scale;
      return {
        x: guitarState.x + perp.x * neckPerpOffsetPx,
        y: guitarState.y + perp.y * neckPerpOffsetPx,
      };
    }

    function getCurrentPose(W: number, H: number) {
      const p = propsRef.current;
      const useLivePose = p.active && guitarState.poseInitialized;
      const scale = guitarState.scale;
      const silhouetteCenterX = (geom.G.TOTAL_LENGTH_PX - geom.G.HEADSTOCK_LENGTH_PX) * 0.5;
      const drawAngle = useLivePose ? guitarState.angle : -0.07;
      const origin = useLivePose
        ? liveOrigin()
        : {
            x: W * 0.5 - (silhouetteCenterX - geom.G.NECK_LENGTH_PX * 0.5) * scale * Math.cos(drawAngle),
            y: H * 0.54 - (silhouetteCenterX - geom.G.NECK_LENGTH_PX * 0.5) * scale * Math.sin(drawAngle),
          };
      return { origin, drawAngle, scale };
    }

    function screenToLocal(px: number, py: number): Pt {
      const { origin, drawAngle, scale } = getCurrentPose(cachedW, cachedH);
      const dx = px - origin.x;
      const dy = py - origin.y;
      const cosA = Math.cos(drawAngle);
      const sinA = Math.sin(drawAngle);
      const invScale = 1 / Math.max(1e-4, scale);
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
      emitChord(songPreviewChordRef.current ?? manualChordRef.current ?? null, null);
    }

    function triggerLocalPluck(stringIndex: number, velocity: number, isPalmMuted: boolean, now: number) {
      const st = stringsRef.current[stringIndex];
      const sp = Math.max(2, geom.G.STRING_SPACING_PX);
      st.active = true;
      st.amplitude = Math.max(0.45, clamp(velocity, 0, 1) * sp * AMPLITUDE_RATIO);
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

    function assignRoles(live: Live[]) {
      if (detectedHandedness !== null) {
        roleFret = fretSideFor(detectedHandedness);
        roleStrum = strumSideFor(detectedHandedness);
        return;
      }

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

      roleFret = "left";
      roleStrum = "right";
    }

    function detectChord(fretH: Live | null, now: number, canvasWidth: number): boolean {
      const effHandedness: Handedness = detectedHandedness ?? "right";
      let nextFretPalmMute = false;

      if (fretH) {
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
            confirmedEntry.lastSeenAt = now;
            const rounded = Math.round(clamp(cand.confidence, 0, 1) * 100) / 100;
            if (Math.abs(rounded - confirmedEntry.chord.confidence) >= 0.03) {
              confirmedEntry.chord = { ...confirmedEntry.chord, confidence: rounded };
            }
            pendingChord = null;
          } else if (!pendingChord || pendingChord.key !== cand.key) {
            pendingChord = { key: cand.key, candidate: cand, since: now };
          } else {
            pendingChord.candidate = cand;
            if (now - pendingChord.since >= CHORD_HOLD_MS) {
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
          pendingChord = null;
        }
      } else {
        pendingChord = null;
        fretMuteFired = false;
      }

      syncPalmMute(nextFretPalmMute, strumPalmMuteActive);

      if (confirmedEntry && now - confirmedEntry.lastSeenAt > CHORD_GRACE_MS) {
        confirmedEntry = null;
      }

      const effectiveChord =
        songPreviewChordRef.current ??
        manualChordRef.current ??
        confirmedEntry?.chord ??
        null;
      if (effectiveChord) {
        emitChord(effectiveChord, null);
      } else if (now < fretMuteUntil) {
        emitChord(null, "mute");
      } else {
        emitChord(null, null);
      }
      return false;
    }

    // ── Shared String Crossing & Pluck Pipeline (Camera + Mouse/Trackpad Drag) ──
    function getStringHitBounds(stringIndex: number) {
      const stringHitPadding = geom.G.STRING_SPACING_PX * STRING_HIT_PADDING_RATIO;
      const centerY = geom.stringPixelY[stringIndex];
      return {
        top: centerY - stringHitPadding,
        bottom: centerY + stringHitPadding,
        center: centerY,
      };
    }

    function getStrummedStrings(localY_prev: number, localY_curr: number, dt: number, now: number) {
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

    function playStringWithEngine(
      cs: ConfirmedChord["strings"][number],
      intensity: number,
      stroke: Stroke,
      now: number,
      audioTime?: number,
    ) {
      const eng = propsRef.current.engine;
      if (eng.getState().samplerReady) {
        eng.pluckString(cs.stringIndex, cs.fret, intensity, stroke, audioTime);
      } else {
        triggerLocalPluck(cs.stringIndex, intensity, palmMuteActive, now);
      }
    }

    // ── Input-Driven Convoluted Free-Strum Song Step Trigger ──────────────────
    function triggerSelectedSongStep(velocity: number, direction: Stroke): boolean {
      const song = propsRef.current.selectedSong;
      if (!song || song.steps.length === 0) return false;

      const idx = songStepIndexRef.current % song.steps.length;
      const step = song.steps[idx];
      const convoluted = convoluteSongStep(step, {
        velocity,
        direction,
        userPalmMuted: palmMuteActive,
        cycleCount: songCycleCountRef.current,
        stepIndex: idx,
      });

      const eng = propsRef.current.engine;
      const wasPalmMuted = palmMuteActive;
      for (const noteTrig of convoluted.notes) {
        const fire = () => {
          if (stopped) return;
          if (noteTrig.palmMute !== wasPalmMuted) {
            eng.setPalmMute(noteTrig.palmMute);
          }
          const cs: ConfirmedChord["strings"][number] = {
            stringIndex: noteTrig.stringIndex,
            fret: noteTrig.fret,
            note: "",
            muted: false,
            localX: geom.fretPositions[noteTrig.fret] ?? 0,
            localY: geom.stringPixelY[noteTrig.stringIndex] ?? 0,
          };
          playStringWithEngine(cs, noteTrig.velocity, direction, performance.now());
          if (noteTrig.palmMute !== wasPalmMuted) {
            eng.setPalmMute(wasPalmMuted);
          }
        };
        if (noteTrig.delayMs <= 1) {
          fire();
        } else {
          window.setTimeout(fire, noteTrig.delayMs);
        }
      }

      propsRef.current.onStrum(convoluted.displayLabel, direction, velocity);

      const nextIdx = (idx + 1) % song.steps.length;
      if (nextIdx === 0) songCycleCountRef.current += 1;
      songStepIndexRef.current = nextIdx;

      const nextStep = song.steps[nextIdx];
      const nextFretted = nextStep.frets.filter((f): f is number => f !== null && f > 0);
      const nextBuilt = buildChordOutput(
        {
          name: nextStep.label,
          frets: [...nextStep.frets],
          fretPosition: nextFretted.length > 0 ? Math.min(...nextFretted) : 0,
          isBarreChord: false,
          barreFret: null,
          confidence: 1,
        },
        geom.fretPositions,
        geom.stringPixelY,
        baseNotes,
        Boolean(nextStep.palmMute),
      );
      songPreviewChordRef.current = nextBuilt;
      emitChord(nextBuilt, null, true);
      propsRef.current.onSongProgress?.(nextIdx + 1, song.steps.length, nextStep.label);
      return true;
    }

    // ── Pointer / Mouse Drag Strumming across geom.stringPixelY[] ────────────
    let pointerTracker: {
      prevX: number;
      prevY: number;
      prevT: number;
      strokeId: number;
      strokeDir: number;
      lastStringHitAt: number[];
      strumBuffer: StrumBufferEntry[];
      strumStartTime: number;
    } | null = null;

    function flushPointerStrumBuffer(now: number) {
      if (!pointerTracker) return;
      pointerTracker.strumBuffer = pointerTracker.strumBuffer.filter(
        (e) => now - e.timestamp <= CHORD_STRUM_WINDOW_MS,
      );
      if (pointerTracker.strumBuffer.length === 0) return;

      if (propsRef.current.selectedSong) {
        const latest = pointerTracker.strumBuffer[pointerTracker.strumBuffer.length - 1];
        const avgIntensity =
          pointerTracker.strumBuffer.reduce((sum, e) => sum + e.intensity, 0) /
          pointerTracker.strumBuffer.length;
        triggerSelectedSongStep(avgIntensity, latest.direction);
        pointerTracker.strumBuffer.length = 0;
        return;
      }

      const activeChord =
        manualChordRef.current ??
        confirmedEntry?.chord ??
        (!propsRef.current.active ? buildQuickChord(QUICK_CHORD_BANK[0]) : null);
      if (!activeChord) {
        pointerTracker.strumBuffer.length = 0;
        return;
      }

      if (pointerTracker.strumBuffer.length >= 2) {
        const latest = pointerTracker.strumBuffer[pointerTracker.strumBuffer.length - 1];
        const avgIntensity =
          pointerTracker.strumBuffer.reduce((sum, e) => sum + e.intensity, 0) /
          pointerTracker.strumBuffer.length;
        for (let i = 0; i < STRINGS; i++) {
          const cs = activeChord.strings[i];
          if (cs && !cs.muted) {
            playStringWithEngine(cs, avgIntensity, latest.direction, now, latest.audioTime);
          }
        }
        propsRef.current.onStrum(activeChord.name, latest.direction, avgIntensity);
        pointerTracker.strumBuffer.length = 0;
      } else if (
        pointerTracker.strumBuffer.length === 1 &&
        now - pointerTracker.strumBuffer[0].timestamp >= SINGLE_STRING_WINDOW_MS
      ) {
        const entry = pointerTracker.strumBuffer[0];
        const cs = activeChord.strings[entry.stringIndex];
        if (cs && !cs.muted) {
          playStringWithEngine(cs, entry.intensity, entry.direction, now, entry.audioTime);
          propsRef.current.onStrum(activeChord.name, entry.direction, entry.intensity);
        }
        pointerTracker.strumBuffer.length = 0;
      }
    }

    pointerStrumHandlerRef.current = {
      onDown(clientX: number, clientY: number) {
        const rect = box.getBoundingClientRect();
        const px = clientX - rect.left;
        const py = clientY - rect.top;
        const now = performance.now();

        const eng = propsRef.current.engine;
        if (!eng.getState().samplerReady) {
          eng.init();
        }
        if (
          !propsRef.current.selectedSong &&
          !manualChordRef.current &&
          !confirmedEntry &&
          !propsRef.current.active
        ) {
          selectQuickChordRef.current?.(QUICK_CHORD_BANK[0]);
        }

        pointerTracker = {
          prevX: px,
          prevY: py,
          prevT: now,
          strokeId: 1,
          strokeDir: 0,
          lastStringHitAt: [-1e9, -1e9, -1e9, -1e9, -1e9, -1e9],
          strumBuffer: [],
          strumStartTime: 0,
        };
      },
      onMove(clientX: number, clientY: number) {
        if (!pointerTracker) return;
        const rect = box.getBoundingClientRect();
        const px = clientX - rect.left;
        const py = clientY - rect.top;
        const now = performance.now();
        const dt = Math.max(1, now - pointerTracker.prevT);
        const dx = px - pointerTracker.prevX;
        const dy = py - pointerTracker.prevY;

        const prevLocal = screenToLocal(pointerTracker.prevX, pointerTracker.prevY);
        const currLocal = screenToLocal(px, py);
        pointerTracker.prevX = px;
        pointerTracker.prevY = py;
        pointerTracker.prevT = now;

        const activeChord =
          songPreviewChordRef.current ??
          manualChordRef.current ??
          confirmedEntry?.chord ??
          (!propsRef.current.active ? buildQuickChord(QUICK_CHORD_BANK[0]) : null);
        if (!activeChord) return;

        const dir = Math.sign(dy);
        if (dir !== 0 && dir !== pointerTracker.strokeDir) {
          pointerTracker.strokeId += 1;
          pointerTracker.strokeDir = dir;
        }

        const bridgeX = REF_BRIDGE_X * geom.rs;
        const padLocal = 48 * geom.rs;
        if (currLocal.x < -padLocal || currLocal.x > bridgeX + 75 * geom.rs) return;

        const speedPxPerMs = Math.hypot(dx, dy) / dt;
        const intensity = Math.max(0.32, normalizeStrumVelocity(speedPxPerMs / 120));
        const eng = propsRef.current.engine;

        const hits = getStrummedStrings(prevLocal.y, currLocal.y, dt, now);
        for (const hit of hits) {
          if (now - pointerTracker.lastStringHitAt[hit.stringIndex] < STRING_REHIT_COOLDOWN_MS) {
            continue;
          }
          if (pointerTracker.strumBuffer.some((e) => e.stringIndex === hit.stringIndex)) continue;
          if (pointerTracker.strumBuffer.length === 0) {
            pointerTracker.strumStartTime = hit.crossingTimeMs;
          }
          pointerTracker.lastStringHitAt[hit.stringIndex] = now;
          pointerTracker.strumBuffer.push({
            stringIndex: hit.stringIndex,
            direction: hit.direction,
            timestamp: hit.crossingTimeMs,
            intensity,
            audioTime: eng.getAudioTimeFor(hit.crossingTimeMs),
          });
        }

        flushPointerStrumBuffer(now);
      },
      onUp() {
        if (pointerTracker) {
          flushPointerStrumBuffer(performance.now());
          pointerTracker = null;
        }
      },
    };

    // ── Pro-Response Tier 2: Camera Hand Strum Detection ────────────────────
    function detectStrum(
      strumH: Live | null,
      now: number,
      canPlay: boolean,
      activeChord: ConfirmedChord | null,
    ) {
      const hasSong = Boolean(propsRef.current.selectedSong);

      const flushStrumBuffer = (tr: StrumTracker) => {
        tr.strumBuffer = tr.strumBuffer.filter((e) => now - e.timestamp <= CHORD_STRUM_WINDOW_MS);
        if (tr.strumBuffer.length === 0) return;

        if (!canPlay || (!activeChord && !hasSong)) {
          tr.strumBuffer.length = 0;
          return;
        }

        if (hasSong) {
          const latest = tr.strumBuffer[tr.strumBuffer.length - 1];
          const avgIntensity =
            tr.strumBuffer.reduce((sum, e) => sum + e.intensity, 0) / tr.strumBuffer.length;
          triggerSelectedSongStep(avgIntensity, latest.direction);
          for (let i = 0; i < STRINGS; i++) tr.lastStringHitAt[i] = now;
          tr.strumBuffer.length = 0;
          return;
        }

        if (!activeChord) {
          tr.strumBuffer.length = 0;
          return;
        }

        const playChord =
          prevConfirmedChord &&
          now - chordChangedAt <= CHORD_CHANGE_STRUM_GRACE_MS &&
          tr.strumStartTime < chordChangedAt
            ? prevConfirmedChord
            : activeChord;

        if (tr.strumBuffer.length >= 2) {
          const latest = tr.strumBuffer[tr.strumBuffer.length - 1];
          const avgIntensity =
            tr.strumBuffer.reduce((sum, e) => sum + e.intensity, 0) / tr.strumBuffer.length;
          for (let i = 0; i < STRINGS; i++) {
            const cs = playChord.strings[i];
            if (cs && !cs.muted) {
              playStringWithEngine(cs, avgIntensity, latest.direction, now, latest.audioTime);
            }
            tr.lastStringHitAt[i] = now;
          }
          propsRef.current.onStrum(playChord.name, latest.direction, avgIntensity);
          tr.strumBuffer.length = 0;
        } else if (
          tr.strumBuffer.length === 1 &&
          now - tr.strumBuffer[0].timestamp >= SINGLE_STRING_WINDOW_MS
        ) {
          const entry = tr.strumBuffer[0];
          const cs = playChord.strings[entry.stringIndex];
          if (cs && !cs.muted) {
            playStringWithEngine(cs, entry.intensity, entry.direction, now, entry.audioTime);
            propsRef.current.onStrum(playChord.name, entry.direction, entry.intensity);
          }
          tr.lastStringHitAt[entry.stringIndex] = now;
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
          middle: { prev: null, side: [0, 0, 0, 0, 0, 0] },
          wrist: { prev: null, side: [0, 0, 0, 0, 0, 0] },
          strokeId: 0,
          strokeDir: 0,
          strokeFastAt: -1e9,
          lastStringHitAt: [-1e9, -1e9, -1e9, -1e9, -1e9, -1e9],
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
      sample(tr.middle, strumH.lm[12]);
      sample(tr.wrist, strumH.lm[0]);

      if (samples.length > 0 && canPlay && (activeChord || hasSong)) {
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

        const tailX = REF_TAILPIECE_X * geom.rs;
        const padLeft = 48 * geom.rs;
        const padRight = 75 * geom.rs;
        const eng = propsRef.current.engine;

        for (const s of samples) {
          if (s.gx < -padLeft || s.gx > tailX + padRight) continue;
          const diagonalOrVertical = Math.abs(s.dy) * STRUM_VERTICAL_RATIO >= Math.abs(s.dx);
          if (!diagonalOrVertical) continue;

          const intensity = normalizeStrumVelocity(s.speed / hs);
          if (intensity === 0) continue;

          const hits = getStrummedStrings(s.prevGy, s.gy, s.dt, now);
          for (const hit of hits) {
            if (!hasSong && activeChord) {
              const cs = activeChord.strings[hit.stringIndex];
              if (!cs || cs.muted) continue;
            }
            if (now - tr.lastStringHitAt[hit.stringIndex] < STRING_REHIT_COOLDOWN_MS) continue;
            if (tr.strumBuffer.some((e) => e.stringIndex === hit.stringIndex)) continue;
            if (tr.strumBuffer.length === 0) tr.strumStartTime = hit.crossingTimeMs;
            tr.lastStringHitAt[hit.stringIndex] = now;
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
        lastHandScale[side] = m.scale;
        live.push({ lm, m, curls, angles, thumb, wristDown, speed, side });
      });
      (["left", "right"] as Side[]).forEach((s) => {
        if (!live.some((x) => x.side === s)) {
          if (lostAt[s] == null) lostAt[s] = now;
          if (now - (lostAt[s] ?? now) > 400) {
            delete lastLm[s];
            delete lastHandScale[s];
            delete prevPalm[s];
            delete prevCurls[s];
            delete landmarkFilters[s];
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

      if (fretH && strumH) {
        const palmOffsetRatio = p.palmOffsetRatio ?? DEFAULT_PALM_OFFSET_RATIO;
        const nutPoint = computePalmAnchor(fretH.lm, palmOffsetRatio);
        const bridgePoint = computePalmAnchor(strumH.lm, palmOffsetRatio);
        const dx = bridgePoint.x - nutPoint.x;
        const dy = bridgePoint.y - nutPoint.y;
        const rawAnchorDistance = dist(nutPoint, bridgePoint);
        latestBothWristDist = rawAnchorDistance;

        if (!guitarState.calibrated && !calibActive) {
          recalibrate(now, null, false);
        }

        const flipDeadband = Math.max(24, Math.max(fretH.m.scale, strumH.m.scale) * 0.35);
        const nextFacing: 1 | -1 = Math.abs(dx) > flipDeadband ? (dx >= 0 ? 1 : -1) : guitarState.facing;
        const facingChanged = guitarState.poseInitialized && nextFacing !== guitarState.facing;
        guitarState.facing = nextFacing;

        const rawAngle = Math.atan2(dy, dx);
        const targetAngle = nextFacing === 1
          ? clamp(rawAngle, -MAX_TILT_RAD, MAX_TILT_RAD)
          : wrapAngle(Math.PI + clamp(wrapAngle(rawAngle - Math.PI), -MAX_TILT_RAD, MAX_TILT_RAD));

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
      } else {
        latestBothWristDist = null;
      }

      const fretMuted = detectChord(fretH, now, W);
      const readyToPlay = guitarState.calibrated && !calibActive && guitarState.poseInitialized;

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
              if (tr) { tr.index.side.fill(0); tr.middle.side.fill(0); tr.wrist.side.fill(0); }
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

      detectStrum(
        strumH,
        now,
        readyToPlay && !fistHolding && (!fretMuted || Boolean(propsRef.current.selectedSong)),
        songPreviewChordRef.current ?? manualChordRef.current ?? confirmedEntry?.chord ?? null,
      );
    }

    // ── Dynamic 2D HUD Overlay (Fret Zone, Numbered Finger Dots & Red × Mute Markers) ──
    function drawDynamicElements(
      ctx: CanvasRenderingContext2D,
      now: number,
      drawScale: number,
      drawAngle: number,
    ) {
      const p = propsRef.current;
      const { rs, G, fretPositions, stringPixelY } = geom;
      const s = (v: number) => v * rs;
      const bridgeX = s(REF_BRIDGE_X);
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
      const displayChord: ConfirmedChord | null = songPreviewChordRef.current
        ? songPreviewChordRef.current
        : manualChordRef.current
          ? manualChordRef.current
          : confirmedEntry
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

      // 1) Active fret zone highlight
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
          ctx.fillStyle = "rgba(0, 212, 255, 0.14)";
          ctx.fill();
          ctx.strokeStyle = "rgba(0, 212, 255, 0.55)";
          ctx.lineWidth = s(1.1);
          ctx.stroke();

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

      // 2) Pre-baked palm-mute bridge glow (Locked Section 3B)
      if (palmGlowAlpha > 0.01) {
        const radius = s(36);
        if (Math.abs(rs - palmGlowRs) > 0.001) {
          palmGlowRs = rs;
          paintPalmGlowOffscreen(palmGlowCanvas, radius);
        }
        const bx = bridgeX - s(6);
        ctx.save();
        ctx.globalAlpha = palmGlowAlpha;
        ctx.drawImage(palmGlowCanvas, bx - radius, -radius, radius * 2, radius * 2);
        ctx.restore();

        ctx.fillStyle = `rgba(255, 179, 0, ${(0.78 * palmGlowAlpha).toFixed(3)})`;
        for (let i = 0; i < STRINGS; i++) {
          ctx.beginPath();
          ctx.arc(bridgeX, stringPixelY[i], s(2.0), 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // 3) Numbered Finger Dots (#00FF88, 1–4) + Red × Mute Markers near the nut
      if (displayChord) {
        const fingerMap = computeFingerNumbers(displayChord);
        const outerR = Math.max(s(6.8), geom.G.STRING_SPACING_PX * 0.82);
        const midR = Math.max(s(5.0), geom.G.STRING_SPACING_PX * 0.62);
        const flipped = Math.cos(drawAngle) < 0;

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
            const mx = -s(8.5);
            const r = Math.max(s(2.6), 2.2);
            ctx.strokeStyle = "#ff4d6a";
            ctx.lineWidth = Math.max(s(1.6), 1.4);
            ctx.beginPath();
            ctx.moveTo(mx - r, cs.localY - r); ctx.lineTo(mx + r, cs.localY + r);
            ctx.moveTo(mx + r, cs.localY - r); ctx.lineTo(mx - r, cs.localY + r);
            ctx.stroke();
          } else if (cs.fret > 0) {
            const fingerNum = fingerMap.get(cs.stringIndex) ?? 1;

            ctx.beginPath();
            ctx.arc(cs.localX, cs.localY, outerR, 0, Math.PI * 2);
            ctx.fillStyle = "rgba(0, 255, 136, 0.24)";
            ctx.fill();

            ctx.beginPath();
            ctx.arc(cs.localX, cs.localY, midR, 0, Math.PI * 2);
            ctx.fillStyle = "#00FF88";
            ctx.fill();
            ctx.strokeStyle = "rgba(6, 16, 12, 0.92)";
            ctx.lineWidth = Math.max(s(1.1), 1);
            ctx.stroke();

            ctx.save();
            ctx.translate(cs.localX, cs.localY);
            if (flipped) ctx.rotate(Math.PI);
            const fontPx = Math.max(8.5, midR * 1.45);
            ctx.font = `800 ${fontPx.toFixed(1)}px ui-sans-serif, system-ui, -apple-system, sans-serif`;
            ctx.fillStyle = "#04130b";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(String(fingerNum), 0, 0.4);
            ctx.restore();
          } else {
            ctx.beginPath();
            ctx.arc(-s(8.5), cs.localY, Math.max(s(2.5), 2.1), 0, Math.PI * 2);
            ctx.strokeStyle = "rgba(0, 255, 136, 0.85)";
            ctx.lineWidth = Math.max(s(1.2), 1.1);
            ctx.stroke();
          }
        }
      }
    }

    // ── Composite Real Hands Over the 3D Guitar (Feathered Contact Shadow + Video Mask) ──
    function drawForegroundHandsMask(W: number, H: number) {
      gHand.clearRect(0, 0, W, H);
      const p = propsRef.current;
      if (!p.active || video.readyState < 2 || video.videoWidth <= 0) return;

      const strumLm = roleStrum ? lastLm[roleStrum] : undefined;
      const fretLm = roleFret ? lastLm[roleFret] : undefined;
      if (!strumLm && !fretLm) return;

      const strumScale = (roleStrum ? lastHandScale[roleStrum] : undefined) ?? 110;
      const fretScale = (roleFret ? lastHandScale[roleFret] : undefined) ?? 110;

      gHand.save();
      buildForegroundHandsPath(gHand, strumLm, strumScale, fretLm, fretScale);
      gHand.shadowColor = "rgba(0, 0, 0, 0.56)";
      gHand.shadowBlur = 18;
      gHand.shadowOffsetX = 4;
      gHand.shadowOffsetY = 9;
      gHand.fillStyle = "rgba(0, 0, 0, 0.01)";
      gHand.fill();
      gHand.restore();

      const vw = video.videoWidth;
      const vh = video.videoHeight;
      const s = Math.max(W / vw, H / vh);
      const ox = (W - vw * s) / 2;
      const oy = (H - vh * s) / 2;

      gHand.save();
      buildForegroundHandsPath(gHand, strumLm, strumScale, fretLm, fretScale);
      gHand.clip();
      gHand.translate(W, 0);
      gHand.scale(-1, 1);
      gHand.drawImage(video, ox, oy, vw * s, vh * s);
      gHand.restore();
    }

    function drawScene(now: number, W: number, H: number) {
      if (W <= 0 || H <= 0) return;
      const p = propsRef.current;

      if (lastMuteLabelSent === "Muted" && now >= mutedBannerUntil) {
        pushMuteLabel(palmMuteActive ? "Palm mute" : null);
      }
      if (confirmedEntry && now - confirmedEntry.lastSeenAt > CHORD_GRACE_MS) {
        confirmedEntry = null;
        emitChord(songPreviewChordRef.current ?? manualChordRef.current ?? null, null);
      } else if (!confirmedEntry && lastChordEmitSig === "MUTE" && now >= fretMuteUntil) {
        emitChord(songPreviewChordRef.current ?? manualChordRef.current ?? null, null);
      }

      g2.clearRect(0, 0, W, H);

      const { origin, drawAngle, scale } = getCurrentPose(W, H);
      const isPalmMuted = palmMuteActive || palmMuteRef.current;

      guitar3D.updateAndRender(
        origin,
        drawAngle,
        scale,
        geom,
        stringsRef.current,
        now,
        isPalmMuted,
        H,
      );

      drawForegroundHandsMask(W, H);

      g2.save();
      g2.translate(origin.x, origin.y);
      g2.rotate(drawAngle);
      g2.scale(scale, scale);
      g2.translate(-geom.G.NECK_LENGTH_PX / 2, 0);

      drawDynamicElements(g2, now, scale, drawAngle);
      g2.restore();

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
      const W = cachedW;
      const H = cachedH;
      const dpr = cachedDpr;

      syncCanvasAndResolution(W, H, dpr);
      syncTuningIfChanged();
      g2.setTransform(dpr, 0, 0, dpr, 0, 0);
      gHand.setTransform(dpr, 0, 0, dpr, 0, 0);

      if (pointerTracker && pointerTracker.strumBuffer.length > 0) {
        flushPointerStrumBuffer(now);
      }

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

      drawScene(now, W, H);
    };

    const resizeObserver = new ResizeObserver((entries) => {
      if (stopped) return;
      const entry = entries[0];
      if (entry) {
        cachedW = Math.max(1, Math.round(entry.contentRect.width));
        cachedH = Math.max(1, Math.round(entry.contentRect.height));
      } else {
        cachedW = Math.max(1, box.clientWidth);
        cachedH = Math.max(1, box.clientHeight);
      }
      cachedDpr = Math.min(2, window.devicePixelRatio || 1);
      syncCanvasAndResolution(cachedW, cachedH, cachedDpr);
    });
    resizeObserver.observe(box);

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
      resizeObserver.disconnect();
      if (resizeTimer !== null) window.clearTimeout(resizeTimer);
      cancelCalibRef.current = null;
      selectQuickChordRef.current = null;
      pointerStrumHandlerRef.current = null;
      guitar3D.dispose();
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

  const cardChord = hudChord;
  const cardFingers = cardChord ? computeFingerNumbers(cardChord) : null;
  const cardFretted = cardChord ? cardChord.strings.filter((cs) => !cs.muted && cs.fret > 0) : [];
  const cardBaseFret =
    cardFretted.length > 0 ? Math.max(1, Math.min(...cardFretted.map((cs) => cs.fret))) : 1;
  const cardSpanFrets = 4;

  return (
    <div
      ref={boxRef}
      onPointerDown={(e) => {
        if ((e.target as HTMLElement)?.closest("button, input")) return;
        e.currentTarget.setPointerCapture?.(e.pointerId);
        pointerStrumHandlerRef.current?.onDown(e.clientX, e.clientY);
      }}
      onPointerMove={(e) => {
        pointerStrumHandlerRef.current?.onMove(e.clientX, e.clientY);
      }}
      onPointerUp={(e) => {
        if (e.currentTarget.hasPointerCapture?.(e.pointerId)) {
          e.currentTarget.releasePointerCapture(e.pointerId);
        }
        pointerStrumHandlerRef.current?.onUp();
      }}
      onPointerCancel={() => {
        pointerStrumHandlerRef.current?.onUp();
      }}
      className={`guitar-stage relative h-full w-full touch-none select-none overflow-hidden rounded-2xl cursor-grab active:cursor-grabbing ${
        props.active
          ? "bg-transparent"
          : "bg-[radial-gradient(circle_at_50%_48%,#1e222e_0%,#12151d_65%,#0b0d12_100%)]"
      }`}
    >
      {/* Layer 1: Mirrored Live Camera Feed */}
      <video
        ref={videoRef}
        playsInline
        muted
        className={`absolute inset-0 h-full w-full object-cover transition-opacity duration-300 ${
          props.active ? "opacity-100" : "opacity-0"
        }`}
        style={{ transform: "scaleX(-1)" }}
      />

      {/* Layer 2: True 3D PBR Guitar & Vibrating Metallic Strings */}
      <canvas
        ref={webglCanvasRef}
        className="pointer-events-none absolute inset-0 h-full w-full"
      />

      {/* Layer 3: Real-Time Masked Foreground Hands (Strumming Hand + Fretting Fingertips Over Guitar) */}
      <canvas
        ref={handMaskCanvasRef}
        className="pointer-events-none absolute inset-0 h-full w-full"
      />

      {/* Layer 4: Crisp 2D HUD Overlay (#00FF88 Numbered Finger Dots, Red × Mute Markers, Fret Zone Pill) */}
      <canvas
        id="guitar-strings"
        ref={canvasRef}
        className="guitar-strings-canvas pointer-events-none absolute inset-0 h-full w-full"
      />

      {/* 3-second calibration countdown overlay */}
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

      {/* Floating Bottom-Left Liquid Glass Chord Diagram Card + 1–8 Quick Chord Selector */}
      <div className="pointer-events-auto absolute left-4 bottom-4 z-20 flex flex-col gap-2">
        {badgeText && (
          <div className="liquid-glass flex w-fit items-center gap-2 rounded-full px-3 py-1.5">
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
                        : "bg-zinc-500"
              }`}
            />
            <span className="text-[10.5px] font-medium text-white/85">{badgeText}</span>
          </div>
        )}

        <div className="liquid-glass w-[216px] rounded-2xl p-3">
          <div className="mb-1.5 flex items-baseline justify-between">
            <span className="font-sf-display text-sm font-semibold text-white">
              {cardChord ? cardChord.name : "Open / Drag Strings"}
            </span>
            <span className="text-[10px] font-semibold uppercase tracking-wider text-white/55">
              {cardChord ? `${cardBaseFret}fr` : "Keys 1–8"}
            </span>
          </div>

          <svg viewBox="0 0 132 104" className="mx-auto block h-24 w-[124px]">
            {cardBaseFret === 1 ? (
              <rect x="18" y="16" width="96" height="4" rx="1" fill="#e8e2d5" />
            ) : (
              <line x1="18" y1="18" x2="114" y2="18" stroke="rgba(255,255,255,0.35)" strokeWidth="1.5" />
            )}

            {[1, 2, 3, 4].map((f) => {
              const fy = 18 + f * 19;
              return (
                <line
                  key={f}
                  x1="18"
                  y1={fy}
                  x2="114"
                  y2={fy}
                  stroke="rgba(255,255,255,0.22)"
                  strokeWidth="1.2"
                />
              );
            })}

            {[0, 1, 2, 3, 4, 5].map((strIdx) => {
              const sx = 20 + strIdx * 18.4;
              const cs = cardChord?.strings.find((s) => s.stringIndex === strIdx);
              const isMuted = cs ? cs.muted : false;
              const fret = cs && !cs.muted ? cs.fret : 0;
              const finger = cardFingers?.get(strIdx) ?? 1;
              const relFret = fret > 0 ? fret - cardBaseFret + 1 : 0;

              return (
                <g key={strIdx}>
                  <line
                    x1={sx}
                    y1="18"
                    x2={sx}
                    y2={18 + cardSpanFrets * 19}
                    stroke={strIdx < 3 ? "rgba(218,222,235,0.55)" : "rgba(218,222,235,0.35)"}
                    strokeWidth={strIdx < 3 ? 1.6 : 1.0}
                  />

                  {cs && isMuted && (
                    <g stroke="#ff4d6a" strokeWidth="1.8" strokeLinecap="round">
                      <line x1={sx - 3.5} y1="5" x2={sx + 3.5} y2="12" />
                      <line x1={sx + 3.5} y1="5" x2={sx - 3.5} y2="12" />
                    </g>
                  )}

                  {cs && !isMuted && fret === 0 && (
                    <circle
                      cx={sx}
                      cy="8.5"
                      r="3.5"
                      fill="none"
                      stroke="#00FF88"
                      strokeWidth="1.5"
                    />
                  )}

                  {cs && !isMuted && relFret >= 1 && relFret <= cardSpanFrets && (
                    <g>
                      <circle
                        cx={sx}
                        cy={18 + (relFret - 0.5) * 19}
                        r="7.2"
                        fill="#00FF88"
                        stroke="#05140c"
                        strokeWidth="1.1"
                      />
                      <text
                        x={sx}
                        y={18 + (relFret - 0.5) * 19 + 0.6}
                        textAnchor="middle"
                        dominantBaseline="middle"
                        fill="#04130b"
                        fontSize="8.5"
                        fontWeight="800"
                      >
                        {finger}
                      </text>
                    </g>
                  )}
                </g>
              );
            })}
          </svg>

          <div className="mt-2 grid grid-cols-4 gap-1">
            {QUICK_CHORD_BANK.map((preset) => {
              const active = selectedQuickKey === preset.keyNum;
              return (
                <button
                  key={preset.keyNum}
                  type="button"
                  onClick={() =>
                    selectQuickChordRef.current?.(active ? null : preset)
                  }
                  className={`rounded-full px-1.5 py-1 text-[10px] font-semibold transition active:scale-95 ${
                    active
                      ? "bg-[#0066cc] text-white shadow-sm"
                      : "bg-white/10 text-white/80 hover:bg-white/20"
                  }`}
                >
                  <span className="opacity-60">{preset.keyNum}:</span>
                  {preset.name}
                </button>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}