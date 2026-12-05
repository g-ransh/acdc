import { useEffect, useRef, useState } from "react";
import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";
import type { GuitarEngine } from "../lib/audio";
import { CHORDS, TELECASTER, TUNING, chordBySig, type Chord } from "../lib/music";
import {
  HAND_BONES, analyzeHand, clamp, isRelaxedHand, poseRejection, strumIntent,
  type Pt, type Side, type StrumKind,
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

/** Normalised camera coords -> mirrored canvas px (object-cover + CSS mirror). */
function makeMapper(vw: number, vh: number, W: number, H: number) {
  const s = Math.max(W / vw, H / vh);
  const ox = (W - vw * s) / 2;
  const oy = (H - vh * s) / 2;
  return (nx: number, ny: number): Pt => ({ x: W - (nx * vw * s + ox), y: ny * vh * s + oy });
}

function median(a: number[]) {
  const s = [...a].sort((x, y) => x - y);
  const n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

function findChord(id: string | null | undefined): Chord | null {
  if (!id) return null;
  for (const c of Object.values(CHORDS)) if (c.id === id) return c;
  return null;
}

const STRINGS = 6;
const LOCK_FRAMES = 8;        // frames a chord shape must be held
const CHANGE_FRAMES = 10;
const STRUM_REFRACTORY = 150; // same string cannot retrigger from hand jitter
const SIZE_WINDOW_MS = 500;   // watch the fretting hand, then lock Tele size
const ROLE_RELAX_MS = 1000;   // only change/release fret role after a full second
const RELEASE_GONE_MS = 1000; // fretting hand out of frame -> release the neck
const INTENT_ARM_FRAMES = 3;  // a grip must be stable before it can pluck

export type FretPref = "auto" | "left" | "right";

export type NeckState = { spacing: number | null; length: number; locked: boolean };

export type StageProps = {
  engine: GuitarEngine;
  active: boolean;
  sensitivity: number;
  swapHands: boolean;
  showSkeleton: boolean;
  manualChord: string | null;
  fretPref: FretPref;
  /** Increment to forget the calibration and start over. */
  recalibrate: number;
  onChord: (chordId: string | null, locked: boolean) => void;
  onRoles: (fret: Side | null, strum: Side | null, kind: StrumKind | null) => void;
  onStrum: (chordId: string) => void;
  onNeck: (state: NeckState) => void;
};

type Live = {
  lm: Pt[];
  m: ReturnType<typeof analyzeHand>;
  intentKind: StrumKind;
  intentPt: Pt;
  prevPt: { x: number; y: number; t: number } | null;
  speed: number; // palm speed, px/s
  side: Side;
};

type StringState = { vib: number; flash: number; lastHit: number };

function stringSpreadAt(u: number, len: number, ppm: number) {
  const t = clamp(u / Math.max(1, len), 0, 1);
  const spreadAtNut = TELECASTER.stringGapAtNutMm * 5;
  const outerSpread = spreadAtNut + (TELECASTER.stringSpreadAtHeelMm - spreadAtNut) * t;
  return outerSpread * ppm;
}

function stringOffset(index: number, u: number, len: number, ppm: number) {
  return (2.5 - index) * stringSpreadAt(u, len, ppm) / 5;
}

function neckHalfWidthAt(u: number, len: number, ppm: number) {
  const t = clamp(u / Math.max(1, len), 0, 1);
  const widthMm = TELECASTER.nutWidthMm + (TELECASTER.heelWidthMm - TELECASTER.nutWidthMm) * t;
  return widthMm * ppm / 2;
}

export default function GuitarStage(props: StageProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const propsRef = useRef(props);
  propsRef.current = props;
  const [status, setStatus] = useState("");
  const [neckLive, setNeckLive] = useState(false);

  useEffect(() => {
    if (!props.active) { setStatus(""); setNeckLive(false); return; }
    let recalSeen = props.recalibrate;

    const video = videoRef.current!;
    const canvas = canvasRef.current!;
    const box = boxRef.current!;
    const g2 = canvas.getContext("2d")!;
    let raf = 0, stopped = false;
    let stream: MediaStream | null = null;
    let landmarker: HandLandmarker | null = null;
    let lastVideoTime = -1;
    let lastFrame = performance.now();

    const prevPalm: Partial<Record<Side, { x: number; y: number; t: number }>> = {};
    const prevPoint: Partial<Record<Side, { x: number; y: number; t: number; kind: StrumKind }>> = {};
    const lostAt: Partial<Record<Side, number>> = {};
    const lastLm: Partial<Record<Side, Pt[]>> = {};

    // chord lock
    let lockedChord: string | null = null;
    let lockedSig: string | null = null;
    let sigBuf: { sig: string; ok: boolean }[] = [];
    let roleFret: Side | null = null;
    let roleStrum: Side | null = null;
    let activeFretPref = props.fretPref;
    let fretRelaxSince: number | null = null;
    let relaxationHandled = false;
    let alternateRoleSig = "";
    let alternateRoleFrames = 0;

    // Telecaster sizing. pxPerMm is measured once from the hand, then locked.
    let pxPerMm: number | null = null;
    const sizeSamples: { t: number; v: number }[] = [];
    let sp = 0;      // locked string spacing, px
    let L = 0;       // locked neck length, px
    let sized = false;
    let lastPpmEstimate = 0;

    // rigid neck pose: nut position + unit axis, length stays constant
    let nutX = 0, nutY = 0, dirX = 1, dirY = 0;
    let geoInit = false;

    // strum state
    let intentFrames = 0;
    let lastIntentKind: StrumKind = "none";
    const strings: StringState[] = Array.from({ length: STRINGS }, () => ({ vib: 0, flash: 0, lastHit: 0 }));

    let lastChordSent = "";
    let lastNeckSent = "";
    let lastRoleSent = "";

    const say = (_message: string | null) => {};

    function releaseNeck() {
      pxPerMm = null; sizeSamples.length = 0; sized = false; geoInit = false;
      lockedChord = null; lockedSig = null; sigBuf = [];
      intentFrames = 0; lastIntentKind = "none";
      setStatus("Sizing Telecaster…");
      setNeckLive(false);
      reportNeck();
    }

    function reportNeck() {
      const key = `${sp}|${Math.round(L)}|${sized}`;
      if (key !== lastNeckSent) {
        lastNeckSent = key;
        propsRef.current.onNeck({ spacing: sized ? sp : null, length: L, locked: sized });
      }
    }

    const other = (s: Side): Side => (s === "left" ? "right" : "left");

    // The neck in local coordinates: u runs nut -> heel, w runs across strings.
    const perpX = () => -dirY;
    const perpY = () => dirX;
    const localOf = (p: Pt) => {
      const dx = p.x - nutX, dy = p.y - nutY;
      return { u: dx * dirX + dy * dirY, w: dx * perpX() + dy * perpY() };
    };
    function assignRoles(live: Live[], p: StageProps) {
      // A chosen fretting hand never flips because of a single missed frame or
      // a transient gesture. It is released separately after a full second.
      if (roleFret) {
        roleStrum = other(roleFret);
        return;
      }
      if (p.fretPref !== "auto") {
        roleFret = p.fretPref;
        roleStrum = other(roleFret);
        return;
      }
      if (live.length === 0) return;

      const chordLike = (x: Live) =>
        x.intentKind === "none" && x.m.clarity > 0.56 &&
        x.speed < x.m.scale * 3 && chordBySig(x.m.sig) !== null;
      const chordHands = live.filter(chordLike);
      if (chordHands.length === 1) {
        roleFret = chordHands[0].side;
      } else {
        const pickHands = live.filter((x) => x.intentKind !== "none");
        if (pickHands.length === 1) roleFret = other(pickHands[0].side);
        else if (live.length === 1) roleFret = chordHands.length ? live[0].side : "left";
        else roleFret = "left";
      }
      roleStrum = other(roleFret);
    }

    function processFrame(res: ReturnType<HandLandmarker["detectForVideo"]>, now: number, W: number, H: number) {
      const p = propsRef.current;
      const mapPt = makeMapper(video.videoWidth, video.videoHeight, W, H);

      // ---- build the live hands ----------------------------------------
      const live: Live[] = [];
      res.landmarks.forEach((lmRaw, i) => {
        const raw = res.handedness[i]?.[0]?.categoryName === "Left" ? "left" : "right";
        const side: Side = p.swapHands ? other(raw) : raw;
        const lm = lmRaw.map((q) => mapPt(q.x, q.y));
        const m = analyzeHand(lm);
        const intent = strumIntent(lm, m);
        const ppmEstimate = ((m.scale / TELECASTER.wristToKnuckleMm) +
          (m.span / TELECASTER.knuckleSpanMm)) / 2 * TELECASTER.visualScaleBoost;
        const pp = prevPalm[side];
        let speed = 0;
        if (pp && now - pp.t < 200) {
          speed = Math.hypot(m.palm.x - pp.x, m.palm.y - pp.y) / (Math.max(1, now - pp.t) / 1000);
        }
        prevPalm[side] = { x: m.palm.x, y: m.palm.y, t: now };
        const storedPoint = prevPoint[side];
        const prevPt = storedPoint?.kind === intent.kind ? storedPoint : null;
        prevPoint[side] = { x: intent.point.x, y: intent.point.y, t: now, kind: intent.kind };
        delete lostAt[side];
        lastLm[side] = lm;
        live.push({ lm, m, intentKind: intent.kind, intentPt: intent.point, prevPt, speed, side });
        lastPpmEstimate = ppmEstimate;
      });
      (["left", "right"] as Side[]).forEach((s) => {
        if (!live.some((x) => x.side === s)) {
          if (lostAt[s] == null) lostAt[s] = now;
          if (now - (lostAt[s] ?? now) > 400) {
            delete lastLm[s]; delete prevPalm[s]; delete prevPoint[s];
          }
        }
      });

      if (p.recalibrate !== recalSeen) { recalSeen = p.recalibrate; releaseNeck(); }

      if (roleFret) {
        const alternate = live.find((x) => x.side === other(roleFret!));
        const alternateChord = alternate && alternate.intentKind === "none" &&
          alternate.m.clarity > 0.56 && alternate.speed < alternate.m.scale * 3
          ? chordBySig(alternate.m.sig)
          : null;
        const candidate = alternateChord && alternate ? `${alternate.side}:${alternateChord.sig}` : "";
        if (candidate && candidate === alternateRoleSig) alternateRoleFrames += 1;
        else { alternateRoleSig = candidate; alternateRoleFrames = candidate ? 1 : 0; }
      } else {
        alternateRoleSig = "";
        alternateRoleFrames = 0;
      }

      // Keep the current fret hand for a full second of a deliberate open-hand
      // release. A brief open pose while changing chords never changes roles.
      if (roleFret) {
        const currentFret = live.find((x) => x.side === roleFret);
        if (currentFret && isRelaxedHand(currentFret.m)) {
          fretRelaxSince ??= now;
          const relaxedLongEnough = now - fretRelaxSince >= ROLE_RELAX_MS;
          const prefChangedWhileRelaxed = p.fretPref !== activeFretPref;
          const alternateReady = p.fretPref === "auto" && alternateRoleFrames >= LOCK_FRAMES;
          if (relaxedLongEnough && (!relaxationHandled || prefChangedWhileRelaxed || alternateReady)) {
            relaxationHandled = true;
            lockedChord = null;
            lockedSig = null;
            sigBuf = [];
            if (p.fretPref !== activeFretPref) {
              activeFretPref = p.fretPref;
              roleFret = p.fretPref === "auto" ? null : p.fretPref;
              roleStrum = roleFret ? other(roleFret) : null;
            } else if (p.fretPref === "auto") {
              if (alternateReady) {
                roleFret = other(roleFret!);
                roleStrum = other(roleFret);
                alternateRoleSig = "";
                alternateRoleFrames = 0;
              }
            }
            releaseNeck();
          }
        } else if (currentFret) {
          fretRelaxSince = null;
          relaxationHandled = false;
        } else {
          const gone = lostAt[roleFret];
          if (gone != null && now - gone >= RELEASE_GONE_MS) {
            roleFret = null;
            roleStrum = null;
            lockedChord = null;
            lockedSig = null;
            sigBuf = [];
            fretRelaxSince = null;
            relaxationHandled = false;
            releaseNeck();
          }
        }
      }

      // ---- roles (sticky) --------------------------------------------
      assignRoles(live, p);
      const fretH = live.find((x) => x.side === roleFret) ?? null;
      const strumH = live.find((x) => x.side === roleStrum) ?? null;

      const roleKey = `${roleFret}|${roleStrum}|${strumH ? strumH.intentKind : ""}`;
      if (roleKey !== lastRoleSent) {
        lastRoleSent = roleKey;
        p.onRoles(roleFret, roleStrum, strumH ? strumH.intentKind : null);
      }

      // ---- strict chord lock ----------------------------------------
      if (fretH) {
        const sig = fretH.m.sig;
        const ok = poseRejection(fretH.m, fretH.speed) === null && chordBySig(sig) !== null;
        sigBuf.push({ sig, ok });
        if (sigBuf.length > CHANGE_FRAMES) sigBuf = sigBuf.slice(-CHANGE_FRAMES);
        const hold = sigBuf.slice(-CHANGE_FRAMES);
        const cleanFrames = hold.filter((s) => s.sig === sig && s.ok).length;
        const clean = hold.length === CHANGE_FRAMES && cleanFrames >= LOCK_FRAMES;
        if (clean && lockedSig !== sig) {
          const c = chordBySig(sig);
          if (c) { lockedSig = sig; lockedChord = c.id; }
        }
      } else {
        sigBuf.push({ sig: "", ok: false });
        if (sigBuf.length > CHANGE_FRAMES) sigBuf = sigBuf.slice(-CHANGE_FRAMES);
        if (roleFret != null) {
          const gone = lostAt[roleFret];
          if (gone != null && now - gone > RELEASE_GONE_MS) { lockedChord = null; lockedSig = null; }
        }
      }

      const activeChord = p.manualChord ?? lockedChord;
      const chordLocked = activeChord != null;

      // ---- Telecaster sizing: 500ms of the fretting hand -> locked px/mm ----
      if (!sized) {
        const hand = fretH;
        if (hand && !isRelaxedHand(hand.m) && hand.speed < hand.m.scale * 2.2) {
          const wristScale = hand.m.scale / TELECASTER.wristToKnuckleMm;
          const palmScale = hand.m.span / TELECASTER.knuckleSpanMm;
          sizeSamples.push({ t: now, v: ((wristScale + palmScale) / 2) * TELECASTER.visualScaleBoost });
          while (sizeSamples.length && now - sizeSamples[0].t > SIZE_WINDOW_MS) sizeSamples.shift();
          if (sizeSamples.length >= 6 && now - sizeSamples[0].t >= SIZE_WINDOW_MS) {
            const med = median(sizeSamples.map((s) => s.v));
            const fitMax = Math.min(TELECASTER.maxPxPerMm, (W * 0.94) / TELECASTER.neckLengthMm);
            const fitMin = Math.min(TELECASTER.minPxPerMm, fitMax);
            pxPerMm = clamp(med, fitMin, fitMax);
            sp = TELECASTER.stringGapAtNutMm * pxPerMm;
            L = TELECASTER.neckLengthMm * pxPerMm;
            sized = true;
            setStatus("Telecaster sized");
            setNeckLive(true);
            reportNeck();
          }
        } else {
          sizeSamples.length = 0;
        }
      }

      // ---- rigid neck pose: constant length, rotates with the hands --
      const ppmNow = pxPerMm ?? (lastPpmEstimate > 0 ? clamp(lastPpmEstimate, TELECASTER.minPxPerMm, TELECASTER.maxPxPerMm) : null);
      const spNow = ppmNow ? TELECASTER.stringGapAtNutMm * ppmNow : H * 0.05;
      const LNow = sized ? L : ppmNow ? Math.min(TELECASTER.neckLengthMm * ppmNow, W * 0.94) : W * 0.8;
      const hs = (fretH ?? strumH)?.m.scale ?? spNow * 12;

      let tNutX = nutX, tNutY = nutY, tdx = dirX, tdy = dirY;
      if (fretH && strumH) {
        let ax = strumH.m.palm.x - fretH.m.palm.x;
        let ay = strumH.m.palm.y - fretH.m.palm.y;
        const alen = Math.hypot(ax, ay);
        if (alen > hs * 0.5) {
          ax /= alen; ay /= alen;
          if (ax * dirX + ay * dirY < -0.5) { ax = -ax; ay = -ay; }
          tdx = ax; tdy = ay;
          // Nut sits just beyond the fretting hand, like a real grip.
          tNutX = fretH.m.palm.x - tdx * hs * 0.75;
          tNutY = fretH.m.palm.y - tdy * hs * 0.75;
        }
      } else if (sized) {
        // With one hand temporarily lost, freeze the rigid body instead of
        // snapping it to the remaining hand.
        tNutX = nutX; tNutY = nutY; tdx = dirX; tdy = dirY;
      } else if (fretH) {
        tNutX = fretH.m.palm.x - dirX * hs * 0.75;
        tNutY = fretH.m.palm.y - dirY * hs * 0.75;
      } else if (strumH) {
        tNutX = strumH.m.palm.x - dirX * (LNow - hs * 0.6);
        tNutY = strumH.m.palm.y - dirY * (LNow - hs * 0.6);
      } else {
        tNutX = W * 0.1; tNutY = H * 0.55;
      }

      if (!geoInit) {
        nutX = tNutX; nutY = tNutY; dirX = tdx; dirY = tdy; geoInit = true;
      } else if (sized) {
        // Locked: length is fixed; orientation and position follow both hands.
        const a = 0.25;
        let nx = dirX + (tdx - dirX) * a, ny = dirY + (tdy - dirY) * a;
        const nl = Math.hypot(nx, ny) || 1;
        dirX = nx / nl; dirY = ny / nl;
        nutX += (tNutX - nutX) * a;
        nutY += (tNutY - nutY) * a;
      } else {
        // Before sizing the neck tracks the hands loosely.
        const a = 0.18;
        dirX = tdx; dirY = tdy;
        nutX += (tNutX - nutX) * a;
        nutY += (tNutY - nutY) * a;
      }
      nutX = clamp(nutX, -LNow * 0.15, W * 0.85);
      nutY = clamp(nutY, 30, H - 30);

      // ---- picking: only a deliberate grip plays ----------------------
      let fired = false;
      if (!strumH) {
        intentFrames = 0;
        lastIntentKind = "none";
      }
      if (strumH) {
        const sH = strumH;
        if (sH.intentKind !== "none") {
          intentFrames = sH.intentKind === lastIntentKind ? intentFrames + 1 : 1;
          lastIntentKind = sH.intentKind;
        } else {
          intentFrames = 0; lastIntentKind = "none";
        }

        const ready = sized && sH.intentKind !== "none" && intentFrames >= INTENT_ARM_FRAMES && sH.prevPt;
        if (!chordLocked) {
          say("Hold a chord shape with your fretting hand");
        } else if (sH.intentKind === "none") {
          say("Pinch a pick, or extend your thumb");
        } else if (!ready) {
          say(null);
        } else if (sH.prevPt && now - sH.prevPt.t <= 150) {
          const dt = clamp((now - sH.prevPt.t) / 1000, 0.008, 0.15);
          const vx = (sH.intentPt.x - sH.prevPt.x) / dt;
          const vy = (sH.intentPt.y - sH.prevPt.y) / dt;
          const along = vx * dirX + vy * dirY;
          const pvx = vx - along * dirX;
          const pvy = vy - along * dirY;
          const perpSpeed = Math.hypot(pvx, pvy);
          const threshold = Math.max(24, (sH.m.scale * 0.62) / p.sensitivity);
          // A pluck is motion ACROSS the strings, not along the neck.
          const sweeping = perpSpeed > threshold && perpSpeed > Math.abs(along) * 1.15;
          if (!sweeping) {
            say(null);
          } else {
            const a = localOf(sH.prevPt);
            const b = localOf(sH.intentPt);
            const insideNeck = (q: { u: number; w: number }) =>
              q.u >= 0 && q.u <= LNow &&
              Math.abs(q.w) <= neckHalfWidthAt(q.u, LNow, ppmNow ?? 1) + spNow * 0.08;
            const minStroke = Math.max(1.5, spNow * 0.12);
            if (insideNeck(a) && insideNeck(b) && Math.abs(b.w - a.w) > minStroke) {
              const chord = findChord(activeChord);
              const frets = chord ? chord.frets : null;
              const vel = clamp(perpSpeed / (sH.m.scale * 9), 0.25, 1);
              for (let i = 0; i < STRINGS; i++) {
                if (!frets || frets[i] < 0) continue;
                const wa = a.w - stringOffset(i, a.u, LNow, ppmNow ?? 1);
                const wb = b.w - stringOffset(i, b.u, LNow, ppmNow ?? 1);
                if (wa * wb > 0) continue; // didn't cross this string
                if (now - strings[i].lastHit < STRUM_REFRACTORY) continue;
                strings[i].lastHit = now;
                strings[i].vib = 0.6 + vel * 0.4;
                strings[i].flash = 1;
                p.engine.pluckString(TUNING, i, frets[i], vel, false);
                fired = true;
              }
              if (fired) {
                say(null);
                p.onStrum(activeChord!);
              }
            }
          }
        }
      } else if (!chordLocked) {
        say("Hold a chord shape with your fretting hand");
      } else {
        say(null);
      }

      const key = `${activeChord ?? ""}|${chordLocked}`;
      if (key !== lastChordSent) {
        lastChordSent = key;
        p.onChord(activeChord, chordLocked);
      }
    }

    // ---- drawing ---------------------------------------------------------

    function drawScene(now: number, W: number, H: number) {
      const dt = Math.min(0.05, (now - lastFrame) / 1000);
      const p = propsRef.current;
      g2.clearRect(0, 0, W, H);
      if (!geoInit) { nutX = W * 0.12; nutY = H * 0.55; dirX = 1; dirY = 0; geoInit = true; }

      const fitMax = Math.min(TELECASTER.maxPxPerMm, (W * 0.94) / TELECASTER.neckLengthMm);
      const fitMin = Math.min(TELECASTER.minPxPerMm, fitMax);
      const ppmRaw = pxPerMm ?? lastPpmEstimate;
      const ppmNow = ppmRaw > 0 ? clamp(ppmRaw, fitMin, fitMax) : null;
      if (ppmNow) {
        const spD = sized ? sp : TELECASTER.stringGapAtNutMm * ppmNow;
        const LD = sized ? L : TELECASTER.neckLengthMm * ppmNow;
        const px_ = perpX(), py_ = perpY();
        const toScreen = (u: number, w: number): Pt => ({
          x: nutX + dirX * u + px_ * w,
          y: nutY + dirY * u + py_ * w,
        });
        const hw = (u: number) => neckHalfWidthAt(u, LD, ppmNow);

        // fingerboard, tapered like a real Tele neck
        const edgeA = toScreen(LD / 2, -hw(LD / 2));
        const edgeB = toScreen(LD / 2, hw(LD / 2));
        const wood = g2.createLinearGradient(edgeA.x, edgeA.y, edgeB.x, edgeB.y);
        wood.addColorStop(0, "rgba(64,38,22,0.5)");
        wood.addColorStop(0.5, "rgba(30,17,10,0.66)");
        wood.addColorStop(1, "rgba(64,38,22,0.5)");
        g2.fillStyle = wood;
        g2.beginPath();
        const c0 = toScreen(0, -hw(0)), c1 = toScreen(LD, -hw(LD));
        const c2 = toScreen(LD, hw(LD)), c3 = toScreen(0, hw(0));
        g2.moveTo(c0.x, c0.y); g2.lineTo(c1.x, c1.y); g2.lineTo(c2.x, c2.y); g2.lineTo(c3.x, c3.y);
        g2.closePath();
        g2.fill();
        g2.strokeStyle = sized ? "rgba(251,191,36,0.35)" : "rgba(255,255,255,0.08)";
        g2.lineWidth = sized ? 1.6 : 1;
        g2.stroke();
        // nut
        const nA = toScreen(0, -hw(0)), nB = toScreen(0, hw(0));
        g2.strokeStyle = "rgba(240,235,220,0.7)";
        g2.lineWidth = 4;
        g2.beginPath(); g2.moveTo(nA.x, nA.y); g2.lineTo(nB.x, nB.y); g2.stroke();

        // frets, at true Telecaster positions
        g2.strokeStyle = "rgba(215,215,215,0.28)";
        g2.lineWidth = 1.4;
        const fretPos = (n: number) => (TELECASTER.scaleLengthMm * (1 - Math.pow(2, -n / 12)) / TELECASTER.neckLengthMm) * LD;
        for (let n = 1; n <= 21; n++) {
          const u = fretPos(n);
          if (u > LD - 4) break;
          const fA = toScreen(u, -hw(u)), fB = toScreen(u, hw(u));
          g2.beginPath(); g2.moveTo(fA.x, fA.y); g2.lineTo(fB.x, fB.y); g2.stroke();
        }
        // inlays
        g2.fillStyle = "rgba(255,255,255,0.18)";
        const dot = (u: number, wOff: number) => {
          const d = toScreen(u, wOff);
          g2.beginPath(); g2.arc(d.x, d.y, Math.max(2.5, spD * 0.14), 0, Math.PI * 2); g2.fill();
        };
        [3, 5, 7, 9, 15, 17].forEach((n) => {
          const u = (fretPos(n - 1) + fretPos(n)) / 2;
          if (u < LD - 6) dot(u, 0);
        });
        {
          const u = (fretPos(11) + fretPos(12)) / 2;
          if (u < LD - 6) { dot(u, -spD * 0.9); dot(u, spD * 0.9); }
        }

        // strings with taper + vibration
        for (let i = 0; i < STRINGS; i++) {
          const st = strings[i];
          st.vib *= Math.exp(-dt * 6.5);
          st.flash *= Math.exp(-dt * 8);
          const amp = st.vib * spD * 0.25;
          g2.save();
          if (st.flash > 0.05) {
            g2.shadowColor = "rgba(251,146,60,0.85)";
            g2.shadowBlur = 16 * st.flash;
          }
          g2.strokeStyle = i < 3 ? "#d9ae62" : "#dfe6ea";
          g2.lineWidth = Math.max(0.8, 3 - i * 0.45);
          g2.beginPath();
          const steps = 48;
          for (let k = 0; k <= steps; k++) {
            const u = (k / steps) * LD;
            const dy = amp * Math.sin(Math.PI * u / LD) * Math.sin(Math.PI * 3.5 * u / LD) * Math.cos(now * 0.035 + i * 1.7);
            const pt = toScreen(u, stringOffset(i, u, LD, ppmNow) + dy);
            if (k === 0) g2.moveTo(pt.x, pt.y); else g2.lineTo(pt.x, pt.y);
          }
          g2.stroke();
          g2.restore();
        }
      }

      // hands
      if (p.showSkeleton) {
        (["left", "right"] as Side[]).forEach((s) => {
          const lm = lastLm[s];
          if (!lm) return;
          const isStrum = s === roleStrum;
          const isFret = s === roleFret;
          const color = isStrum ? "#38bdf8" : isFret ? "#f59e0b" : "#94a3b8";
          g2.strokeStyle = color;
          g2.lineWidth = 2;
          g2.globalAlpha = 0.85;
          HAND_BONES.forEach(([a, b]) => {
            g2.beginPath(); g2.moveTo(lm[a].x, lm[a].y); g2.lineTo(lm[b].x, lm[b].y); g2.stroke();
          });
          g2.globalAlpha = 1;
          g2.fillStyle = color;
          lm.forEach((pt, i) => {
            g2.beginPath();
            g2.arc(pt.x, pt.y, [4, 8, 12, 16].includes(i) ? 3.4 : 2.4, 0, Math.PI * 2);
            g2.fill();
          });
          if (isFret) {
            [8, 12, 16, 20].forEach((i) => {
              g2.beginPath();
              g2.arc(lm[i].x, lm[i].y, 6, 0, Math.PI * 2);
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
      if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
        canvas.width = Math.round(W * dpr);
        canvas.height = Math.round(H * dpr);
      }
      g2.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (landmarker && video.readyState >= 2 && video.videoWidth > 0 && video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime;
        try { processFrame(landmarker.detectForVideo(video, now), now, W, H); }
        catch { /* skip a bad frame */ }
      }
      drawScene(now, W, H);
      lastFrame = now;
    };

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
        setStatus("Sizing Telecaster…");
        raf = requestAnimationFrame(loop);
      } catch (e) {
        if (stopped) return;
        setStatus(e instanceof Error ? `Error: ${e.message}` : String(e));
      }
    })();

    return () => {
      stopped = true;
      cancelAnimationFrame(raf);
      stream?.getTracks().forEach((t) => t.stop());
      video.srcObject = null;
      propsRef.current.onChord(null, false);
      propsRef.current.onRoles(null, null, null);
      propsRef.current.onNeck({ spacing: null, length: 0, locked: false });
    };
  }, [props.active]);

  return (
    <div ref={boxRef} className="relative h-full w-full overflow-hidden rounded-2xl bg-black ring-1 ring-white/10">
      <video
        ref={videoRef}
        playsInline
        muted
        className="absolute inset-0 h-full w-full object-cover"
        style={{ transform: "scaleX(-1)" }}
      />
      <canvas ref={canvasRef} className="pointer-events-none absolute inset-0 h-full w-full" />
      {status && (
        <div className="absolute left-3 top-3 flex items-center gap-2 rounded-full bg-black/45 px-3 py-1.5 backdrop-blur">
          <span className={`h-1.5 w-1.5 rounded-full ${props.active ? (neckLive ? "bg-amber-400" : "bg-emerald-400") : "bg-zinc-600"}`} />
          <span className="text-[10px] font-medium text-white/75">{status}</span>
        </div>
      )}
    </div>
  );
}
