// Music theory, tunings, Section E fret zone detection, and Section A/D/G chord system.

import * as Tone from "tone";
import {
  CURL_CURLED_DEG,
  CURL_EXTENDED_DEG,
  clamp,
  type FingerCurl,
  type FingerStates,
  type Handedness,
  type ThumbState,
} from "./gestures";

const NOTE_INDEX: Record<string, number> = {
  C: 0, "C#": 1, D: 2, "D#": 3, E: 4, F: 5, "F#": 6, G: 7, "G#": 8, A: 9, "A#": 10, B: 11,
};

const FLAT_TO_SHARP: Record<string, string> = {
  Db: "C#", Eb: "D#", Gb: "F#", Ab: "G#", Bb: "A#",
};

export function noteToMidi(note: string): number {
  const m = /^([A-G][#b]?)(-?\d)$/.exec(note);
  if (!m) throw new Error(`Bad note ${note}`);
  const pc = FLAT_TO_SHARP[m[1]] ?? m[1];
  return (Number(m[2]) + 1) * 12 + NOTE_INDEX[pc];
}

export function midiToFreq(m: number) {
  return 440 * Math.pow(2, (m - 69) / 12);
}

// ── Section G: Tuning Integration ───────────────────────────────────────────

export type TuningId =
  | "standard"
  | "dropD"
  | "halfStepDown"
  | "fullStepDown"
  | "openE"
  | "dropC";

export type Tuning = {
  id: TuningId;
  label: string;
  shortNotes: string;
  strings: readonly [string, string, string, string, string, string];
};

/** Supported guitar tunings, low 6th string -> high 1st string. */
export const TUNINGS: readonly Tuning[] = [
  {
    id: "standard",
    label: "Standard",
    shortNotes: "E A D G B E",
    strings: ["E2", "A2", "D3", "G3", "B3", "E4"],
  },
  {
    id: "dropD",
    label: "Drop D",
    shortNotes: "D A D G B E",
    strings: ["D2", "A2", "D3", "G3", "B3", "E4"],
  },
  {
    id: "halfStepDown",
    label: "Half-step down",
    shortNotes: "Eb Ab Db Gb Bb Eb",
    strings: ["Eb2", "Ab2", "Db3", "Gb3", "Bb3", "Eb4"],
  },
  {
    id: "fullStepDown",
    label: "Full step down",
    shortNotes: "D G C F A D",
    strings: ["D2", "G2", "C3", "F3", "A3", "D4"],
  },
  {
    id: "openE",
    label: "Open E",
    shortNotes: "E B E G# B E",
    strings: ["E2", "B2", "E3", "G#3", "B3", "E4"],
  },
  {
    id: "dropC",
    label: "Drop C",
    shortNotes: "C G C F A D",
    strings: ["C2", "G2", "C3", "F3", "A3", "D4"],
  },
] as const;

export function getTuning(id: TuningId): Tuning {
  return TUNINGS.find((t) => t.id === id) ?? TUNINGS[0];
}

/** Default Standard tuning, low E first. */
export const TUNING: Tuning = TUNINGS[0];

/** Active tuning note array mirror updated whenever tuning changes. */
export let BASE_NOTES: string[] = [...TUNING.strings];

export function setActiveBaseNotes(notes: readonly string[]): string[] {
  BASE_NOTES = [...notes];
  return BASE_NOTES;
}

/** Frequency of string `s` (0 = low E) held down at `fret`. */
export function fretFreq(t: Tuning, s: number, fret: number) {
  return midiToFreq(noteToMidi(t.strings[s]) + fret);
}

/** Transposes a base string note by `fretNumber` semitones using Tone.js. */
export function transposeNote(baseNote: string, fretNumber: number): string {
  return Tone.Frequency(baseNote).transpose(fretNumber).toNote();
}

function pitchClassOf(note: string): string {
  return note.replace(/-?\d+$/, "");
}

export const STRING_NAMES = ["E", "A", "D", "G", "B", "e"];

// ── Section E: Fret Zone Detection (±0.03 hysteresis, handedness-aware) ─────

export type FretZone = 0 | 1 | 2 | 3 | 4;

export const FRET_ZONE_BOUNDARIES = Object.freeze([0.20, 0.35, 0.52, 0.68]);
export const FRET_ZONE_FRETS = Object.freeze([0, 1, 3, 5, 8]);
export const FRET_ZONE_HYSTERESIS = 0.03;

/** Maps a fret zone (0–4) to its primary fret number (0, 1, 3, 5, 8). */
export function zoneToFret(zone: FretZone): number {
  return FRET_ZONE_FRETS[zone];
}

/**
 * Classifies the fretting wrist's normalized X position (0–1) into fret zones 0–4
 * with ±0.03 hysteresis on every boundary. Mirrors via `(1 - wristNormX)` when
 * `handedness === "left"` because the neck extends to the opposite side.
 */
export function detectFretZone(
  wristX: number,
  canvasWidth: number,
  handedness: Handedness,
  prevZone: FretZone | null,
): FretZone {
  const rawNormX = clamp(wristX / Math.max(1, canvasWidth), 0, 1);
  const wristNormX = handedness === "left" ? 1 - rawNormX : rawNormX;

  if (prevZone === null) {
    for (let z = 0; z < FRET_ZONE_BOUNDARIES.length; z++) {
      if (wristNormX < FRET_ZONE_BOUNDARIES[z]) return z as FretZone;
    }
    return 4;
  }

  let zone: number = prevZone;
  while (zone < 4 && wristNormX >= FRET_ZONE_BOUNDARIES[zone] + FRET_ZONE_HYSTERESIS) {
    zone += 1;
  }
  while (zone > 0 && wristNormX < FRET_ZONE_BOUNDARIES[zone - 1] - FRET_ZONE_HYSTERESIS) {
    zone -= 1;
  }
  return zone as FretZone;
}

// ── Section A: Pixel-Space Ready Chord Output Format ────────────────────────

export type ChordStringOutput = {
  stringIndex: number; // 0 = low E, 5 = high e
  fret: number;        // 0 = open, 1–24 = fret number
  note: string;        // Tone.js note name, ready for pluckString() ("" if muted)
  muted: boolean;
  localX: number;      // ALWAYS fretPositions[fret]
  localY: number;      // ALWAYS stringPixelY[stringIndex]
};

export type ConfirmedChord = {
  name: string;
  strings: ChordStringOutput[];
  fretPosition: number;
  fretZoneStartX: number; // fretPositions[chordFret - 1] ?? 0
  fretZoneEndX: number;   // fretPositions[chordFret]
  isBarreChord: boolean;
  barreFret: number | null;
  confidence: number;
};

export type ChordNamingMode =
  | { type: "fixed"; name: string }
  | { type: "power"; rootString: number; fret: number }
  | { type: "single"; stringIndex: number; fret: number };

export type ChordCandidate = {
  key: string;
  name: string;
  naming: ChordNamingMode;
  frets: readonly (number | null)[]; // 6 entries (0–24 or null = muted)
  fretPosition: number;
  isBarreChord: boolean;
  barreFret: number | null;
  isPower: boolean;
  confidence: number;
};

export type FretGestureResult =
  | { kind: "mute"; name: "Mute" }
  | { kind: "palm_mute" }
  | { kind: "chord"; candidate: ChordCandidate }
  | { kind: "none" };

/** Appends or removes the `" pm"` palm-mute suffix cleanly without duplicating it. */
export function withPalmMuteName(name: string, palmMuted: boolean): string {
  const base = name.endsWith(" pm") ? name.slice(0, -3) : name;
  return palmMuted ? `${base} pm` : base;
}

function resolveCandidateName(naming: ChordNamingMode, baseNotes: readonly string[]): string {
  if (naming.type === "fixed") return naming.name;
  if (naming.type === "power") {
    const rootNote = transposeNote(baseNotes[naming.rootString], naming.fret);
    return `${pitchClassOf(rootNote)}5`;
  }
  return transposeNote(baseNotes[naming.stringIndex], naming.fret);
}

/**
 * Builds the exact Section A `ConfirmedChord` object using STRICT lookups into
 * the frozen `fretPositions[]` and `stringPixelY[]` arrays — zero coordinate math.
 */
export function buildChordOutput(
  candidate: Pick<ChordCandidate, "name" | "frets" | "fretPosition" | "isBarreChord" | "barreFret" | "confidence">,
  fretPositions: readonly number[],
  stringPixelY: readonly number[],
  baseNotes: readonly string[] = BASE_NOTES,
  palmMuted = false,
): ConfirmedChord {
  const maxFret = fretPositions.length - 1;
  const chordFret = clamp(candidate.fretPosition, 0, maxFret);

  const strings: ChordStringOutput[] = [];
  for (let i = 0; i < 6; i++) {
    const rawFret = candidate.frets[i];
    const muted = rawFret === null || rawFret < 0;
    const fret = muted ? 0 : clamp(rawFret, 0, maxFret);
    strings.push({
      stringIndex: i,
      fret,
      note: muted ? "" : transposeNote(baseNotes[i], fret),
      muted,
      localX: fretPositions[fret],
      localY: stringPixelY[i],
    });
  }

  return {
    name: withPalmMuteName(candidate.name, palmMuted),
    strings,
    fretPosition: chordFret,
    fretZoneStartX: fretPositions[chordFret - 1] ?? 0,
    fretZoneEndX: fretPositions[chordFret],
    isBarreChord: candidate.isBarreChord,
    barreFret: candidate.barreFret,
    confidence: Math.round(clamp(candidate.confidence, 0, 1) * 100) / 100,
  };
}

/** Recomputes `note` fields (and dynamic power/single-note name) when tuning changes. */
export function recomputeChordForTuning(
  chord: ConfirmedChord,
  baseNotes: readonly string[],
  naming?: ChordNamingMode,
): ConfirmedChord {
  const isPm = chord.name.endsWith(" pm");
  const nextName = naming ? withPalmMuteName(resolveCandidateName(naming, baseNotes), isPm) : chord.name;
  return {
    ...chord,
    name: nextName,
    strings: chord.strings.map((s) => ({
      ...s,
      note: s.muted ? "" : transposeNote(baseNotes[s.stringIndex], s.fret),
    })),
  };
}

/** Rebinds `localX`, `localY`, and zone X coordinates from frozen arrays after resize. */
export function rebindChordCoordinates(
  chord: ConfirmedChord,
  fretPositions: readonly number[],
  stringPixelY: readonly number[],
): ConfirmedChord {
  const chordFret = clamp(chord.fretPosition, 0, fretPositions.length - 1);
  return {
    ...chord,
    fretZoneStartX: fretPositions[chordFret - 1] ?? 0,
    fretZoneEndX: fretPositions[chordFret],
    strings: chord.strings.map((s) => ({
      ...s,
      localX: fretPositions[s.fret],
      localY: stringPixelY[s.stringIndex],
    })),
  };
}

// ── Section D: Nu-Metal / AC/DC Power-Chord & Chord Library Engine ─────────

export const CHORD_CONFIDENCE_THRESHOLD = 0.65;

export type ChordLibraryEntry = {
  id: string;
  label: string;
  pattern: FingerStates; // [Index, Middle, Ring, Pinky]
  frets: readonly (number | null)[]; // low E -> high e, null = muted
  isPower: boolean;
  moveableRootString?: number; // present on moveable power chord shapes (E5=0, A5=1)
  powerRootString?: number;    // open power chord root string for tuning-aware naming
  isBarreChord: boolean;
  barreFret: number | null;
  fretPosition: number;
  preferredThumb?: ThumbState; // disambiguates E major vs A minor (identical 4-finger curl)
};

export const CHORD_LIBRARY: readonly ChordLibraryEntry[] = Object.freeze([
  // ── 2-Finger & 3-Finger Nu-Metal / AC/DC Power Chords (HIGHEST PRIORITY) ──
  // 3-finger power chords (root + 5th + octave)
  {
    id: "E5_3FINGER",
    label: "E5",
    pattern: ["CURLED", "CURLED", "CURLED", "EXTENDED"],
    frets: [0, 2, 2, null, null, null],
    isPower: true,
    moveableRootString: 0,
    powerRootString: 0,
    isBarreChord: false,
    barreFret: null,
    fretPosition: 0,
  },
  {
    id: "A5_3FINGER",
    label: "A5",
    pattern: ["CURLED", "CURLED", "EXTENDED", "EXTENDED"],
    frets: [null, 0, 2, 2, null, null],
    isPower: true,
    moveableRootString: 1,
    powerRootString: 1,
    isBarreChord: false,
    barreFret: null,
    fretPosition: 0,
  },
  {
    id: "D5_3FINGER",
    label: "D5",
    pattern: ["CURLED", "EXTENDED", "CURLED", "CURLED"],
    frets: [null, null, 0, 2, 3, null],
    isPower: true,
    powerRootString: 2,
    isBarreChord: false,
    barreFret: null,
    fretPosition: 0,
  },

  // 2-finger power chords (root + 5th)
  {
    id: "E5",
    label: "E5",
    pattern: ["CURLED", "EXTENDED", "EXTENDED", "EXTENDED"],
    frets: [0, 2, null, null, null, null],
    isPower: true,
    moveableRootString: 0,
    powerRootString: 0,
    isBarreChord: false,
    barreFret: null,
    fretPosition: 0,
  },
  {
    id: "F5",
    label: "F5",
    pattern: ["CURLED", "CURLED", "EXTENDED", "PARTIAL"],
    frets: [1, 3, null, null, null, null],
    isPower: true,
    moveableRootString: 0,
    isBarreChord: false,
    barreFret: null,
    fretPosition: 1,
  },
  {
    id: "G5",
    label: "G5",
    pattern: ["PARTIAL", "CURLED", "EXTENDED", "EXTENDED"],
    frets: [3, 5, null, null, null, null],
    isPower: true,
    moveableRootString: 0,
    isBarreChord: false,
    barreFret: null,
    fretPosition: 3,
  },
  {
    id: "A5",
    label: "A5",
    pattern: ["CURLED", "PARTIAL", "EXTENDED", "EXTENDED"],
    frets: [null, 0, 2, null, null, null],
    isPower: true,
    moveableRootString: 1,
    powerRootString: 1,
    isBarreChord: false,
    barreFret: null,
    fretPosition: 0,
  },
  {
    id: "C5",
    label: "C5",
    pattern: ["PARTIAL", "PARTIAL", "EXTENDED", "EXTENDED"],
    frets: [null, 3, 5, null, null, null],
    isPower: true,
    moveableRootString: 1,
    isBarreChord: false,
    barreFret: null,
    fretPosition: 3,
  },
  {
    id: "D5",
    label: "D5",
    pattern: ["CURLED", "PARTIAL", "CURLED", "EXTENDED"],
    frets: [null, null, 0, 2, null, null],
    isPower: true,
    powerRootString: 2,
    isBarreChord: false,
    barreFret: null,
    fretPosition: 0,
  },

  // ── Open Chords ──
  {
    id: "E",
    label: "E",
    pattern: ["CURLED", "PARTIAL", "PARTIAL", "EXTENDED"],
    frets: [0, 2, 2, 1, 0, 0],
    isPower: false,
    isBarreChord: false,
    barreFret: null,
    fretPosition: 0,
    preferredThumb: "EXTENDED",
  },
  {
    id: "Em",
    label: "Em",
    pattern: ["EXTENDED", "PARTIAL", "PARTIAL", "EXTENDED"],
    frets: [0, 2, 2, 0, 0, 0],
    isPower: false,
    isBarreChord: false,
    barreFret: null,
    fretPosition: 0,
  },
  {
    id: "A",
    label: "A",
    pattern: ["EXTENDED", "PARTIAL", "PARTIAL", "PARTIAL"],
    frets: [null, 0, 2, 2, 2, 0],
    isPower: false,
    isBarreChord: false,
    barreFret: null,
    fretPosition: 0,
  },
  {
    id: "Am",
    label: "Am",
    pattern: ["CURLED", "PARTIAL", "PARTIAL", "EXTENDED"],
    frets: [null, 0, 2, 2, 1, 0],
    isPower: false,
    isBarreChord: false,
    barreFret: null,
    fretPosition: 0,
    preferredThumb: "CURLED",
  },
  {
    id: "D",
    label: "D",
    pattern: ["EXTENDED", "CURLED", "PARTIAL", "PARTIAL"],
    frets: [null, null, 0, 2, 3, 2],
    isPower: false,
    isBarreChord: false,
    barreFret: null,
    fretPosition: 0,
  },
  {
    id: "Dm",
    label: "Dm",
    pattern: ["EXTENDED", "CURLED", "PARTIAL", "CURLED"],
    frets: [null, null, 0, 2, 3, 1],
    isPower: false,
    isBarreChord: false,
    barreFret: null,
    fretPosition: 0,
  },
  {
    id: "G",
    label: "G",
    pattern: ["PARTIAL", "CURLED", "EXTENDED", "PARTIAL"],
    frets: [3, 2, 0, 0, 0, 3],
    isPower: false,
    isBarreChord: false,
    barreFret: null,
    fretPosition: 0,
  },
  {
    id: "C",
    label: "C",
    pattern: ["PARTIAL", "CURLED", "PARTIAL", "EXTENDED"],
    frets: [null, 3, 2, 0, 1, 0],
    isPower: false,
    isBarreChord: false,
    barreFret: null,
    fretPosition: 0,
  },
  {
    id: "Bm",
    label: "Bm",
    pattern: ["CURLED", "CURLED", "PARTIAL", "PARTIAL"],
    frets: [null, 2, 4, 4, 3, 2],
    isPower: false,
    isBarreChord: true,
    barreFret: 2,
    fretPosition: 2,
  },
]);

/** Measures how solidly a finger angle sits inside its expected curl category (0..1). */
function exactAngleClarity(expected: FingerCurl, angleDeg: number): number {
  const midPartial = (CURL_EXTENDED_DEG + CURL_CURLED_DEG) * 0.5; // 125°
  const halfSpan = (CURL_EXTENDED_DEG - CURL_CURLED_DEG) * 0.5;   // 30°
  if (expected === "EXTENDED") {
    return clamp((angleDeg - CURL_EXTENDED_DEG) / 20, 0, 1);
  }
  if (expected === "CURLED") {
    return clamp((CURL_CURLED_DEG - angleDeg) / 35, 0, 1);
  }
  return clamp(1 - Math.abs(angleDeg - midPartial) / halfSpan, 0, 1);
}

/**
 * Measures how strongly a fuzzy PARTIAL finger leans toward an expected
 * EXTENDED or CURLED target (0 = near opposite edge, 0.5 = center 125°, 1 = at target edge).
 */
function partialLeanToward(expected: "EXTENDED" | "CURLED", angleDeg: number): number {
  const span = CURL_EXTENDED_DEG - CURL_CURLED_DEG; // 60°
  if (expected === "EXTENDED") {
    return clamp((angleDeg - CURL_CURLED_DEG) / span, 0, 1);
  }
  return clamp((CURL_EXTENDED_DEG - angleDeg) / span, 0, 1);
}

/**
 * Matches a 4-finger curl state array against `CHORD_LIBRARY` using the exact
 * Section D priority and 1-finger PARTIAL fuzzy matching rules.
 * Returns null whenever confidence < 0.65 (ambiguous gesture = silence).
 */
export function matchChordLibrary(
  curls: FingerStates,
  fretZone: FretZone,
  baseNotes: readonly string[] = BASE_NOTES,
  options?: {
    angles?: readonly [number, number, number, number];
    thumb?: ThumbState;
  },
): ChordCandidate | null {
  const angles = options?.angles;
  const thumb = options?.thumb;

  let best: {
    entry: ChordLibraryEntry;
    mismatches: number;
    confidence: number;
  } | null = null;

  for (const entry of CHORD_LIBRARY) {
    let mismatches = 0;
    let fuzzyLean = 0.5;
    let claritySum = 0;
    let exactCount = 0;
    let valid = true;

    for (let i = 0; i < 4; i++) {
      const actual = curls[i];
      const expected = entry.pattern[i];
      if (actual === expected) {
        exactCount += 1;
        claritySum += angles ? exactAngleClarity(expected, angles[i]) : 0.7;
      } else if (actual === "PARTIAL" && (expected === "EXTENDED" || expected === "CURLED")) {
        mismatches += 1;
        if (mismatches > 1) {
          valid = false;
          break;
        }
        fuzzyLean = angles ? partialLeanToward(expected, angles[i]) : 0.55;
      } else {
        valid = false;
        break;
      }
    }

    if (!valid) continue;

    const avgClarity = exactCount > 0 ? claritySum / exactCount : 0.5;
    let confidence =
      mismatches === 0
        ? 0.88 + avgClarity * 0.12
        : 0.58 + fuzzyLean * 0.24 + avgClarity * 0.04;

    if (entry.isPower) {
      confidence = Math.min(1, confidence + 0.02);
    }

    if (entry.preferredThumb && thumb) {
      if (thumb === entry.preferredThumb) confidence = Math.min(1, confidence + 0.015);
      else confidence = Math.max(0, confidence - 0.025);
    }

    if (confidence < CHORD_CONFIDENCE_THRESHOLD) continue;

    if (!best) {
      best = { entry, mismatches, confidence };
      continue;
    }

    // Ranking: (1) fewest PARTIAL mismatches, (2) power chord wins ties, (3) higher confidence
    const better =
      mismatches < best.mismatches ||
      (mismatches === best.mismatches && entry.isPower && !best.entry.isPower) ||
      (mismatches === best.mismatches && entry.isPower === best.entry.isPower && confidence > best.confidence);

    if (better) {
      best = { entry, mismatches, confidence };
    }
  }

  if (!best) return null;

  const { entry, confidence } = best;
  const zoneFret = zoneToFret(fretZone);

  // Moveable power chord shapes become barre chords in fret zones 1–4
  if (entry.moveableRootString !== undefined && zoneFret > 0) {
    const shiftedFrets = entry.frets.map((f) => (f === null ? null : Math.min(24, f + zoneFret)));
    const naming: ChordNamingMode = {
      type: "power",
      rootString: entry.moveableRootString,
      fret: zoneFret,
    };
    const name = resolveCandidateName(naming, baseNotes);
    return {
      key: `${entry.id}@${zoneFret}`,
      name,
      naming,
      frets: shiftedFrets,
      fretPosition: zoneFret,
      isBarreChord: true,
      barreFret: zoneFret,
      isPower: true,
      confidence,
    };
  }

  const naming: ChordNamingMode =
    entry.powerRootString !== undefined
      ? { type: "power", rootString: entry.powerRootString, fret: 0 }
      : { type: "fixed", name: entry.label };

  return {
    key: `${entry.id}@${entry.fretPosition}`,
    name: resolveCandidateName(naming, baseNotes),
    naming,
    frets: entry.frets,
    fretPosition: entry.fretPosition,
    isBarreChord: entry.isBarreChord,
    barreFret: entry.barreFret,
    isPower: entry.isPower,
    confidence,
  };
}

/**
 * Full Section D classifier: checks Special Gestures FIRST, then Power Chords,
 * then Open Chords (with 1-finger PARTIAL fuzzy matching and 0.65 cutoff).
 */
export function classifyFretGesture(params: {
  curls: FingerStates;
  angles?: readonly [number, number, number, number];
  thumb: ThumbState;
  wristDown: boolean;
  fretZone: FretZone;
  indexTipLocalY: number;
  stringPixelY: readonly number[];
  baseNotes?: readonly string[];
}): FretGestureResult {
  const {
    curls,
    angles,
    thumb,
    wristDown,
    fretZone,
    indexTipLocalY,
    stringPixelY,
    baseNotes = BASE_NOTES,
  } = params;

  const [c0, c1, c2, c3] = curls;

  // 1. Mute fist — ALL 4 fingers CURLED
  if (c0 === "CURLED" && c1 === "CURLED" && c2 === "CURLED" && c3 === "CURLED") {
    return { kind: "mute", name: "Mute" };
  }

  // 2. Palm mute — flat hand (all PARTIAL, wrist facing down)
  if (wristDown && c0 === "PARTIAL" && c1 === "PARTIAL" && c2 === "PARTIAL" && c3 === "PARTIAL") {
    return { kind: "palm_mute" };
  }

  // 3. Open strum — ALL 4 fingers EXTENDED, thumb EXTENDED
  if (
    thumb === "EXTENDED" &&
    c0 === "EXTENDED" && c1 === "EXTENDED" && c2 === "EXTENDED" && c3 === "EXTENDED"
  ) {
    const clarity = angles
      ? (exactAngleClarity("EXTENDED", angles[0]) +
          exactAngleClarity("EXTENDED", angles[1]) +
          exactAngleClarity("EXTENDED", angles[2]) +
          exactAngleClarity("EXTENDED", angles[3])) / 4
      : 0.85;
    return {
      kind: "chord",
      candidate: {
        key: "OPEN@0",
        name: "Open",
        naming: { type: "fixed", name: "Open" },
        frets: [0, 0, 0, 0, 0, 0],
        fretPosition: 0,
        isBarreChord: false,
        barreFret: null,
        isPower: false,
        confidence: 0.90 + clarity * 0.10,
      },
    };
  }

  // 4. Single note point — ONLY index EXTENDED, all others CURLED
  if (c0 === "EXTENDED" && c1 === "CURLED" && c2 === "CURLED" && c3 === "CURLED") {
    let closestIdx = 0;
    let bestDist = Infinity;
    for (let i = 0; i < stringPixelY.length; i++) {
      const d = Math.abs(indexTipLocalY - stringPixelY[i]);
      if (d < bestDist) {
        bestDist = d;
        closestIdx = i;
      }
    }
    const fret = zoneToFret(fretZone);
    const frets: (number | null)[] = [null, null, null, null, null, null];
    frets[closestIdx] = fret;
    const naming: ChordNamingMode = { type: "single", stringIndex: closestIdx, fret };
    const clarity = angles
      ? (exactAngleClarity("EXTENDED", angles[0]) +
          exactAngleClarity("CURLED", angles[1]) +
          exactAngleClarity("CURLED", angles[2]) +
          exactAngleClarity("CURLED", angles[3])) / 4
      : 0.8;
    return {
      kind: "chord",
      candidate: {
        key: `SINGLE:${closestIdx}@${fret}`,
        name: resolveCandidateName(naming, baseNotes),
        naming,
        frets,
        fretPosition: fret,
        isBarreChord: false,
        barreFret: null,
        isPower: false,
        confidence: 0.88 + clarity * 0.12,
      },
    };
  }

  // 5. Chord Library (Power chords first, then Open chords)
  const matched = matchChordLibrary(curls, fretZone, baseNotes, { angles, thumb });
  if (matched) {
    return { kind: "chord", candidate: matched };
  }

  // Ambiguous gesture = silence
  return { kind: "none" };
}

/** Used by Section B auto-handedness detection on first launch. */
export function isRecognizableFretShape(
  curls: FingerStates,
  angles: readonly [number, number, number, number],
  thumb: ThumbState,
): boolean {
  if (curls[0] === "EXTENDED" && curls[1] === "CURLED" && curls[2] === "CURLED" && curls[3] === "CURLED") {
    return true;
  }
  const match = matchChordLibrary(curls, 0, BASE_NOTES, { angles, thumb });
  return match !== null && match.confidence >= 0.72;
}

// ── Legacy song lesson chord dictionary (retained for src/lib/song.ts) ──────

export type Chord = {
  id: string;
  label: string;
  frets: number[];
  sig: string;
  shapeHint: string;
};

export const CHORDS: Record<string, Chord> = {
  "F#m": {
    id: "F#m", label: "F#m", frets: [2, 4, 4, 3, 2, 2], sig: "1111",
    shapeHint: "Curl ALL four fingers into your palm, like a loose fist.",
  },
  Bm: {
    id: "Bm", label: "Bm", frets: [-1, 2, 4, 4, 3, 2], sig: "1110",
    shapeHint: "Curl index, middle and ring. Keep your pinky straight.",
  },
  "C#": {
    id: "C#", label: "C#", frets: [-1, 4, 6, 6, 6, 4], sig: "1101",
    shapeHint: "Curl index, middle and pinky. Keep your ring finger straight.",
  },
  D: {
    id: "D", label: "D", frets: [-1, -1, 0, 2, 3, 2], sig: "1011",
    shapeHint: "Curl index, ring and pinky. Keep your middle finger straight.",
  },
  "A/C#": {
    id: "A/C#", label: "A/C#", frets: [-1, 4, 2, 2, 2, 0], sig: "0111",
    shapeHint: "Curl middle, ring and pinky. Keep your index straight.",
  },
  E: {
    id: "E", label: "E", frets: [0, 2, 2, 1, 0, 0], sig: "1100",
    shapeHint: "Curl index and middle only. Ring and pinky stay straight.",
  },
  OPEN: {
    id: "OPEN", label: "Open", frets: [0, 0, 0, 0, 0, 0], sig: "0000",
    shapeHint: "Flat open hand, all fingers straight.",
  },
};

export function chordById(id: string | null | undefined): Chord | null {
  if (!id) return null;
  return CHORDS[id] ?? null;
}