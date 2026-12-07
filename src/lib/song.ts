// Electric Guitar Song Database & Input-Driven Convoluted Free-Strum Engine.

import type { PresetId, Stroke } from "./audio";
import { clamp } from "./gestures";
import type { TuningId } from "./music";

export type SongEventStep = {
  label: string;
  /** 6 entries [low E .. high e], null = muted */
  frets: readonly (number | null)[];
  palmMute?: boolean;
  isPower?: boolean;
};

export type ElectricGuitarSong = {
  id: string;
  title: string;
  artist: string;
  genre: "Nu-Metal" | "Heavy Metal" | "Hard Rock" | "Grunge" | "Classic Rock" | "Synth Rock";
  bpm: number;
  recommendedPreset: PresetId;
  recommendedTuning: TuningId;
  steps: readonly SongEventStep[];
};

const s = (
  label: string,
  frets: readonly (number | null)[],
  palmMute = false,
  isPower = false,
): SongEventStep => ({ label, frets, palmMute, isPower });

export const GUITAR_SONGS: readonly ElectricGuitarSong[] = Object.freeze([
  {
    id: "seven-nation-army",
    title: "Seven Nation Army",
    artist: "The White Stripes",
    genre: "Classic Rock",
    bpm: 124,
    recommendedPreset: "crunch",
    recommendedTuning: "standard",
    steps: [
      s("E3", [null, 7, null, null, null, null]),
      s("E3", [null, 7, null, null, null, null]),
      s("G3", [null, 10, null, null, null, null]),
      s("E3", [null, 7, null, null, null, null]),
      s("D3", [null, 5, null, null, null, null]),
      s("C3", [null, 3, null, null, null, null]),
      s("B2", [null, 2, null, null, null, null]),
    ],
  },
  {
    id: "back-in-black",
    title: "Back in Black",
    artist: "AC/DC",
    genre: "Hard Rock",
    bpm: 94,
    recommendedPreset: "crunch",
    recommendedTuning: "standard",
    steps: [
      s("E5", [0, 2, 2, null, null, null], false, true),
      s("D", [null, null, 0, 2, 3, 2]),
      s("D", [null, null, 0, 2, 3, 2]),
      s("D", [null, null, 0, 2, 3, 2]),
      s("A5", [null, 0, 2, 2, null, null], false, true),
      s("A5", [null, 0, 2, 2, null, null], false, true),
      s("A5", [null, 0, 2, 2, null, null], false, true),
      s("G3", [null, null, null, 0, null, null]),
      s("E3", [null, null, 2, null, null, null]),
      s("D3", [null, null, 0, null, null, null]),
      s("B2", [null, 2, null, null, null, null]),
      s("A2", [null, 0, null, null, null, null]),
    ],
  },
  {
    id: "highway-to-hell",
    title: "Highway to Hell",
    artist: "AC/DC",
    genre: "Hard Rock",
    bpm: 116,
    recommendedPreset: "crunch",
    recommendedTuning: "standard",
    steps: [
      s("A5", [null, 0, 2, 2, null, null], false, true),
      s("A5", [null, 0, 2, 2, null, null], false, true),
      s("A5", [null, 0, 2, 2, null, null], false, true),
      s("D/F#", [2, null, 0, 2, 3, null]),
      s("D/F#", [2, null, 0, 2, 3, null]),
      s("G5", [3, 5, 5, null, null, null], false, true),
      s("D/F#", [2, null, 0, 2, 3, null]),
      s("G5", [3, 5, 5, null, null, null], false, true),
      s("D/F#", [2, null, 0, 2, 3, null]),
      s("A5", [null, 0, 2, 2, null, null], false, true),
    ],
  },
  {
    id: "enter-sandman",
    title: "Enter Sandman",
    artist: "Metallica",
    genre: "Heavy Metal",
    bpm: 123,
    recommendedPreset: "metal",
    recommendedTuning: "standard",
    steps: [
      s("E2", [0, null, null, null, null, null], true),
      s("E3", [null, null, 2, null, null, null]),
      s("G3", [null, null, 5, null, null, null]),
      s("A#2", [null, 1, null, null, null, null]),
      s("A2", [null, 0, null, null, null, null]),
      s("E3", [null, null, 2, null, null, null]),
      s("E2", [0, null, null, null, null, null], true),
      s("F#5", [2, 4, 4, null, null, null], false, true),
      s("F5", [1, 3, 3, null, null, null], false, true),
      s("E5", [0, 2, 2, null, null, null], true, true),
    ],
  },
  {
    id: "master-of-puppets",
    title: "Master of Puppets",
    artist: "Metallica",
    genre: "Heavy Metal",
    bpm: 212,
    recommendedPreset: "metal",
    recommendedTuning: "standard",
    steps: [
      s("E5", [0, 2, 2, null, null, null], false, true),
      s("E2", [0, null, null, null, null, null], true),
      s("E2", [0, null, null, null, null, null], true),
      s("E3", [null, null, 2, null, null, null]),
      s("E2", [0, null, null, null, null, null], true),
      s("E2", [0, null, null, null, null, null], true),
      s("D#3", [null, null, 1, null, null, null]),
      s("E2", [0, null, null, null, null, null], true),
      s("E2", [0, null, null, null, null, null], true),
      s("D3", [null, null, 0, null, null, null]),
      s("C#3", [null, 4, null, null, null, null]),
      s("C3", [null, 3, null, null, null, null]),
    ],
  },
  {
    id: "in-the-end",
    title: "In the End",
    artist: "Linkin Park",
    genre: "Nu-Metal",
    bpm: 105,
    recommendedPreset: "metal",
    recommendedTuning: "halfStepDown",
    steps: [
      s("E5", [0, 2, 2, null, null, null], false, true),
      s("E5", [0, 2, 2, null, null, null], true, true),
      s("G5", [3, 5, 5, null, null, null], false, true),
      s("G5", [3, 5, 5, null, null, null], true, true),
      s("D5", [null, 5, 7, 7, null, null], false, true),
      s("D5", [null, 5, 7, 7, null, null], true, true),
      s("C5", [null, 3, 5, 5, null, null], false, true),
      s("C5", [null, 3, 5, 5, null, null], true, true),
    ],
  },
  {
    id: "numb",
    title: "Numb",
    artist: "Linkin Park",
    genre: "Nu-Metal",
    bpm: 110,
    recommendedPreset: "metal",
    recommendedTuning: "standard",
    steps: [
      s("F#5", [2, 4, 4, null, null, null], false, true),
      s("F#5", [2, 4, 4, null, null, null], true, true),
      s("D5", [null, 5, 7, 7, null, null], false, true),
      s("D5", [null, 5, 7, 7, null, null], true, true),
      s("A5", [5, 7, 7, null, null, null], false, true),
      s("A5", [5, 7, 7, null, null, null], true, true),
      s("E5", [0, 2, 2, null, null, null], false, true),
      s("E5", [0, 2, 2, null, null, null], true, true),
    ],
  },
  {
    id: "break-stuff",
    title: "Break Stuff",
    artist: "Limp Bizkit",
    genre: "Nu-Metal",
    bpm: 108,
    recommendedPreset: "metal",
    recommendedTuning: "dropC",
    steps: [
      s("F#5", [4, 4, 4, null, null, null], false, true),
      s("G5", [5, 5, 5, null, null, null], false, true),
      s("F#5", [4, 4, 4, null, null, null], true, true),
      s("C5", [0, 0, 0, null, null, null], true, true),
      s("F#5", [4, 4, 4, null, null, null], false, true),
      s("G5", [5, 5, 5, null, null, null], false, true),
      s("E5", [2, 2, 2, null, null, null], false, true),
      s("C5", [0, 0, 0, null, null, null], true, true),
    ],
  },
  {
    id: "killing-in-the-name",
    title: "Killing in the Name",
    artist: "Rage Against the Machine",
    genre: "Nu-Metal",
    bpm: 89,
    recommendedPreset: "metal",
    recommendedTuning: "dropD",
    steps: [
      s("D5", [0, 0, 0, null, null, null], false, true),
      s("D5", [0, 0, 0, null, null, null], true, true),
      s("Eb3", [null, null, 1, null, null, null]),
      s("D3", [null, null, 0, null, null, null]),
      s("C3", [null, 3, null, null, null, null]),
      s("D5", [0, 0, 0, null, null, null], false, true),
      s("F5", [3, 3, 3, null, null, null], false, true),
      s("G5", [5, 5, 5, null, null, null], false, true),
    ],
  },
  {
    id: "smells-like-teen-spirit",
    title: "Smells Like Teen Spirit",
    artist: "Nirvana",
    genre: "Grunge",
    bpm: 117,
    recommendedPreset: "crunch",
    recommendedTuning: "standard",
    steps: [
      s("F5", [1, 3, 3, null, null, null], false, true),
      s("F5", [1, 3, 3, null, null, null], false, true),
      s("A#5", [null, 1, 3, 3, null, null], false, true),
      s("A#5", [null, 1, 3, 3, null, null], true, true),
      s("G#5", [4, 6, 6, null, null, null], false, true),
      s("G#5", [4, 6, 6, null, null, null], false, true),
      s("C#5", [null, 4, 6, 6, null, null], false, true),
      s("C#5", [null, 4, 6, 6, null, null], true, true),
    ],
  },
  {
    id: "smoke-on-the-water",
    title: "Smoke on the Water",
    artist: "Deep Purple",
    genre: "Classic Rock",
    bpm: 112,
    recommendedPreset: "crunch",
    recommendedTuning: "standard",
    steps: [
      s("G5", [null, null, 0, 0, null, null], false, true),
      s("A#5", [null, null, 3, 3, null, null], false, true),
      s("C5", [null, null, 5, 5, null, null], false, true),
      s("G5", [null, null, 0, 0, null, null], false, true),
      s("A#5", [null, null, 3, 3, null, null], false, true),
      s("C#5", [null, null, 6, 6, null, null], false, true),
      s("C5", [null, null, 5, 5, null, null], false, true),
      s("G5", [null, null, 0, 0, null, null], false, true),
      s("A#5", [null, null, 3, 3, null, null], false, true),
      s("C5", [null, null, 5, 5, null, null], false, true),
      s("A#5", [null, null, 3, 3, null, null], false, true),
      s("G5", [null, null, 0, 0, null, null], false, true),
    ],
  },
  {
    id: "iron-man",
    title: "Iron Man",
    artist: "Black Sabbath",
    genre: "Heavy Metal",
    bpm: 78,
    recommendedPreset: "metal",
    recommendedTuning: "standard",
    steps: [
      s("B5", [null, 2, 4, 4, null, null], false, true),
      s("D5", [null, 5, 7, 7, null, null], false, true),
      s("D5", [null, 5, 7, 7, null, null], false, true),
      s("E5", [null, 7, 9, 9, null, null], false, true),
      s("E5", [null, 7, 9, 9, null, null], false, true),
      s("G5", [null, 10, 12, 12, null, null], false, true),
      s("F#5", [null, 9, 11, 11, null, null], false, true),
      s("G5", [null, 10, 12, 12, null, null], false, true),
      s("F#5", [null, 9, 11, 11, null, null], false, true),
      s("D5", [null, 5, 7, 7, null, null], false, true),
      s("E5", [null, 7, 9, 9, null, null], false, true),
      s("E5", [null, 7, 9, 9, null, null], false, true),
    ],
  },
  {
    id: "paranoid",
    title: "Paranoid",
    artist: "Black Sabbath",
    genre: "Heavy Metal",
    bpm: 163,
    recommendedPreset: "metal",
    recommendedTuning: "standard",
    steps: [
      s("E5", [null, 7, 9, 9, null, null], false, true),
      s("E5", [null, 7, 9, 9, null, null], true, true),
      s("E5", [null, 7, 9, 9, null, null], true, true),
      s("D5", [null, 5, 7, 7, null, null], false, true),
      s("D5", [null, 5, 7, 7, null, null], true, true),
      s("G5", [null, 10, 12, 12, null, null], false, true),
      s("A5", [null, 12, 14, 14, null, null], false, true),
      s("D5", [null, 5, 7, 7, null, null], false, true),
      s("E5", [null, 7, 9, 9, null, null], false, true),
    ],
  },
  {
    id: "sweet-child-o-mine",
    title: "Sweet Child O' Mine",
    artist: "Guns N' Roses",
    genre: "Classic Rock",
    bpm: 125,
    recommendedPreset: "crunch",
    recommendedTuning: "halfStepDown",
    steps: [
      s("D4", [null, null, 12, null, null, null]),
      s("D5", [null, null, null, null, 15, null]),
      s("A4", [null, null, null, 14, null, null]),
      s("G4", [null, null, null, 12, null, null]),
      s("G5", [null, null, null, null, null, 15]),
      s("A4", [null, null, null, 14, null, null]),
      s("F#5", [null, null, null, null, null, 14]),
      s("A4", [null, null, null, 14, null, null]),
    ],
  },
  {
    id: "crazy-train",
    title: "Crazy Train",
    artist: "Ozzy Osbourne",
    genre: "Heavy Metal",
    bpm: 138,
    recommendedPreset: "metal",
    recommendedTuning: "standard",
    steps: [
      s("F#2", [2, null, null, null, null, null]),
      s("F#2", [2, null, null, null, null, null]),
      s("C#3", [null, 4, null, null, null, null]),
      s("F#2", [2, null, null, null, null, null]),
      s("D3", [null, 5, null, null, null, null]),
      s("F#2", [2, null, null, null, null, null]),
      s("C#3", [null, 4, null, null, null, null]),
      s("F#2", [2, null, null, null, null, null]),
      s("B2", [null, 2, null, null, null, null]),
      s("A2", [null, 0, null, null, null, null]),
      s("G#2", [4, null, null, null, null, null]),
      s("A2", [null, 0, null, null, null, null]),
    ],
  },
  {
    id: "seek-and-destroy",
    title: "Seek & Destroy",
    artist: "Metallica",
    genre: "Heavy Metal",
    bpm: 141,
    recommendedPreset: "metal",
    recommendedTuning: "standard",
    steps: [
      s("A2", [null, 0, null, null, null, null], true),
      s("A2", [null, 0, null, null, null, null], true),
      s("G3", [null, null, 5, null, null, null]),
      s("A3", [null, null, 7, null, null, null]),
      s("A2", [null, 0, null, null, null, null], true),
      s("A2", [null, 0, null, null, null, null], true),
      s("A#3", [null, null, 8, null, null, null]),
      s("A3", [null, null, 7, null, null, null]),
      s("G3", [null, null, 5, null, null, null]),
      s("E3", [null, null, 2, null, null, null]),
      s("G5", [3, 5, 5, null, null, null], false, true),
      s("A5", [5, 7, 7, null, null, null], false, true),
    ],
  },
  {
    id: "blasphemous-rumours",
    title: "Blasphemous Rumours",
    artist: "Depeche Mode",
    genre: "Synth Rock",
    bpm: 96,
    recommendedPreset: "crunch",
    recommendedTuning: "standard",
    steps: [
      s("F#m", [2, 4, 4, 2, 2, 2]),
      s("F#m", [2, 4, 4, 2, 2, 2]),
      s("Bm", [null, 2, 4, 4, 3, 2]),
      s("C#", [null, 4, 6, 6, 6, 4]),
      s("D", [null, null, 0, 2, 3, 2]),
      s("A/C#", [null, 4, 2, 2, 2, 0]),
      s("Bm", [null, 2, 4, 4, 3, 2]),
      s("F#m", [2, 4, 4, 2, 2, 2]),
    ],
  },
]);

export function searchGuitarSongs(query: string): ElectricGuitarSong[] {
  const q = query.trim().toLowerCase();
  if (!q) return [...GUITAR_SONGS];
  const tokens = q.split(/\s+/);
  return GUITAR_SONGS.filter((song) => {
    const hay = `${song.title} ${song.artist} ${song.genre}`.toLowerCase();
    return tokens.every((tok) => hay.includes(tok));
  });
}

export type ConvolutedNoteTrigger = {
  stringIndex: number;
  fret: number;
  velocity: number;
  delayMs: number;
  palmMute: boolean;
};

export type ConvolutedStepPlayback = {
  displayLabel: string;
  displayFrets: (number | null)[];
  notes: ConvolutedNoteTrigger[];
};

/**
 * Naturally convolutes a song step based on the user's real-time strum velocity,
 * stroke direction, palm-mute state, and cycle index so repeated runs never sound
 * mechanically identical while preserving the recognizable hook.
 */
export function convoluteSongStep(
  step: SongEventStep,
  options: {
    velocity: number;
    direction: Stroke;
    userPalmMuted: boolean;
    cycleCount: number;
    stepIndex: number;
  },
): ConvolutedStepPlayback {
  const { velocity, direction, userPalmMuted, cycleCount, stepIndex } = options;
  const v = clamp(velocity, 0.25, 1.0);
  const effectivePalmMute = userPalmMuted || Boolean(step.palmMute && v < 0.72);
  const workingFrets: (number | null)[] = [...step.frets];

  const activeIndices: number[] = [];
  for (let i = 0; i < 6; i++) {
    if (workingFrets[i] !== null && workingFrets[i]! >= 0) {
      activeIndices.push(i);
    }
  }

  const seed = ((stepIndex + 1) * 37 + (cycleCount + 1) * 91) % 17;

  if (step.isPower && activeIndices.length >= 2) {
    const rootIdx = activeIndices[0];
    const octaveIdx = rootIdx + 2;
    if (
      activeIndices.length === 2 &&
      octaveIdx < 6 &&
      v > 0.68 &&
      seed % 3 === 0
    ) {
      workingFrets[octaveIdx] = (workingFrets[rootIdx] ?? 0) + 2;
      activeIndices.push(octaveIdx);
    } else if (
      activeIndices.length >= 3 &&
      effectivePalmMute &&
      seed % 2 === 0
    ) {
      const dropIdx = activeIndices[activeIndices.length - 1];
      workingFrets[dropIdx] = null;
      activeIndices.pop();
    }
  }

  const ordered =
    direction === "up" ? [...activeIndices].reverse() : [...activeIndices];

  const baseStaggerMs =
    ordered.length <= 1
      ? 0
      : effectivePalmMute
        ? 6
        : v > 0.78
          ? 9
          : 16 + (seed % 9);

  const notes: ConvolutedNoteTrigger[] = ordered.map((strIdx, orderPos) => {
    const fret = workingFrets[strIdx] ?? 0;
    const microHumanizeMs = orderPos === 0 ? 0 : (seed % 5) - 2;
    const delayMs = Math.max(0, orderPos * baseStaggerMs + microHumanizeMs);
    const accent = orderPos === 0 ? 1.0 : clamp(0.84 + ((seed + orderPos) % 4) * 0.04, 0.78, 1.0);
    return {
      stringIndex: strIdx,
      fret,
      velocity: clamp(v * accent, 0.25, 1.0),
      delayMs,
      palmMute: effectivePalmMute,
    };
  });

  const displayLabel =
    effectivePalmMute && !step.label.endsWith(" pm")
      ? `${step.label} pm`
      : step.label;

  return {
    displayLabel,
    displayFrets: workingFrets,
    notes,
  };
}