// Note maths, tuning and the chord shapes used by the song.

const NOTE_INDEX: Record<string, number> = {
  C: 0, "C#": 1, D: 2, "D#": 3, E: 4, F: 5, "F#": 6, G: 7, "G#": 8, A: 9, "A#": 10, B: 11,
};

export function noteToMidi(note: string): number {
  const m = /^([A-G]#?)(-?\d)$/.exec(note);
  if (!m) throw new Error(`Bad note ${note}`);
  return (Number(m[2]) + 1) * 12 + NOTE_INDEX[m[1]];
}

export function midiToFreq(m: number) {
  return 440 * Math.pow(2, (m - 69) / 12);
}

export type Tuning = { id: string; label: string; strings: string[] };

/** Standard tuning, low E first. */
export const TUNING: Tuning = {
  id: "standard",
  label: "Standard",
  strings: ["E2", "A2", "D3", "G3", "B3", "E4"],
};

/** Frequency of string `s` (0 = low E) held down at `fret`. */
export function fretFreq(t: Tuning, s: number, fret: number) {
  return midiToFreq(noteToMidi(t.strings[s]) + fret);
}

/**
 * Real Fender Telecaster dimensions, in millimetres. The camera measures the
 * player's hand, and the whole neck is normalised against it so the virtual
 * guitar keeps the proportions of the real instrument.
 */
export const TELECASTER = {
  nutWidthMm: 42,
  heelWidthMm: 56,
  stringGapAtNutMm: 7,
  stringSpreadAtHeelMm: 52,
  scaleLengthMm: 648,
  neckLengthMm: 465,
  wristToKnuckleMm: 84,
  knuckleSpanMm: 72,
  visualScaleBoost: 1.1,
  minPxPerMm: 0.72,
  maxPxPerMm: 4.5,
};

export const STRING_NAMES = ["E", "A", "D", "G", "B", "e"];

/**
 * A chord the app can play.
 * `frets` is low E -> high E, -1 means "don't play this string".
 * `sig` is the hand pose code: 4 bits for index / middle / ring / pinky,
 * 1 = finger curled (as if pressing a string), 0 = finger extended.
 */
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

/** Look up a chord by pose code — the ONLY way the camera can pick a chord. */
export function chordBySig(sig: string | null | undefined): Chord | null {
  if (!sig) return null;
  for (const c of Object.values(CHORDS)) {
    if (c.id !== "OPEN" && c.sig === sig) return c;
  }
  return null;
}

export function chordById(id: string | null | undefined): Chord | null {
  if (!id) return null;
  return CHORDS[id] ?? null;
}
