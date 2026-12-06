// "Blasphemous Rumours" — Depeche Mode (words & music: Martin L. Gore).
// Chord progression and teaching plan for the virtual guitar.
// Chord names and the section layout only; no lyrics are reproduced here.

import { CHORDS } from "./music";

export const SONG = {
  title: "Blasphemous Rumours",
  artist: "Depeche Mode",
  writer: "Martin L. Gore",
  key: "F# minor",
  bpm: 96,
  strum: "D  D  U  U  D  U",
};

export type Section = {
  name: string;
  note: string;
  bars: string[]; // one chord per bar
};

export const SECTIONS: Section[] = [
  {
    name: "Intro",
    note: "Four bars, repeated twice. Steady and even — this is the riff the synth plays.",
    bars: ["F#m", "F#m", "Bm", "C#", "F#m", "F#m", "Bm", "C#"],
  },
  {
    name: "Verse",
    note: "Long F#m stretches. Change late and let each chord ring.",
    bars: ["F#m", "F#m", "F#m", "Bm", "C#", "F#m", "Bm", "F#m"],
  },
  {
    name: "Chorus",
    note: "The lift. D to A/C# walks the bass down, then Bm pulls it back to F#m.",
    bars: ["D", "A/C#", "Bm", "F#m", "D", "A/C#", "E", "D"],
  },
  {
    name: "Outro",
    note: "Chorus chords on a loop, getting quieter. End on D.",
    bars: ["D", "A/C#", "Bm", "F#m", "D", "A/C#", "Bm", "D"],
  },
];

/** Flat timeline of every bar in the song, for the backing track. */
export const TIMELINE: { section: string; chord: string; index: number }[] = SECTIONS.flatMap((s) =>
  s.bars.map((chord, i) => ({ section: s.name, chord, index: i })),
);

/** Order the chords are taught in. */
export const LESSON_ORDER = ["F#m", "Bm", "C#", "D", "A/C#", "E"];

export type Drill = "hold" | "strum" | "loop" | "none";

export type Step = {
  id: string;
  title: string;
  body: string;
  chord?: string;
  drill: Drill;
  /** Number of repetitions needed to pass a drill. */
  goal?: number;
};

export const STEPS: Step[] = [
  {
    id: "position",
    title: "1 · Get in position",
    body:
      "Stand back so the camera sees both hands and your elbows. Hold your fret hand up as if gripping a neck. In " +
      "your strum hand, pinch your thumb and index together like you're holding a pick. Only that pinch — or a " +
      "pointed index finger — will play strings, so nothing fires by accident.",
    drill: "none",
  },
  {
    id: "width",
    title: "2 · Size the Telecaster",
    body:
      "Hold your hands still for a moment. The camera watches for about a third of a second, measures your hand, " +
      "and sizes the neck as a real Fender Telecaster — 25.5\" scale, 42mm nut — normalised to you. From then the " +
      "neck is rigid: it rotates and moves as your two hands move, but its size never changes, like a real guitar. " +
      "Fully relax your fretting hand to release it and size again.",
    drill: "none",
  },
  ...LESSON_ORDER.map((id, i) => {
    const c = CHORDS[id];
    return {
      id: `chord-${id}`,
      title: `${i + 3} · The ${c.label} shape`,
      body: `${c.shapeHint} Hold it still and clear for two seconds. Bits show index · middle · ring · pinky.`,
      chord: id,
      drill: "hold" as Drill,
      goal: 1,
    };
  }),
  {
    id: "first-strum",
    title: "9 · First strum",
    body:
      "Lock the F#m shape, then sweep your pick pinch across the strings. The tip plucks each string it actually " +
      "crosses — move slowly over one string to pick it alone, or sweep through all six for the full chord. " +
      "Pointing with just your index finger works too. You need 4 clean strums.",
    chord: "F#m",
    drill: "strum",
    goal: 4,
  },
  {
    id: "changes",
    title: "10 · Chord changes",
    body:
      "Strum F#m twice, change to Bm, strum twice, then C#. The chord only swaps once the new shape is held clearly " +
      "— that's on purpose, so nothing fires by accident. Any chord counts here, 6 strums to pass.",
    drill: "strum",
    goal: 6,
  },
  {
    id: "intro",
    title: "11 · Play the intro",
    body:
      "Start the track and follow the highlighted chord. F#m · F#m · Bm · C#, twice through. Hit the strum on the beat.",
    drill: "loop",
    goal: 1,
  },
  {
    id: "full",
    title: "12 · The whole song",
    body:
      "Intro, verse, chorus, outro. The chord you should be on is always shown large at the top. Play along until " +
      "the loop ends.",
    drill: "loop",
    goal: 1,
  },
];
