import * as Tone from "tone";
import { getTuning, setActiveBaseNotes, type Tuning, type TuningId } from "./music";

/** Pick stroke direction. Up-strums are brighter and slightly thinner than down-strums. */
export type Stroke = "down" | "up";

export type PresetId = "clean" | "crunch" | "metal";

export type GuitarPreset = {
  id: PresetId;
  label: string;
  distortion: number;       // 0.0 - 0.9
  distortionWet: number;    // 0 on Clean so Tone.Distortion bypasses cleanly without attenuation
  chebyshevOrder: number;   // 1 (Clean), 3 (Crunch), 5 (Metal)
  chebyshevWet: number;     // upper-harmonic blend into the cabinet
  low: number;              // EQ3 low (dB)
  mid: number;              // EQ3 mid (dB)
  high: number;             // EQ3 high (dB)
  reverbWet: number;        // subtle room wet mix
  attack: number;           // Sampler attack (s)
  release: number;          // Sampler release / sustain duration (s)
  outputGain: number;       // channel loudness balance before limiter
};

export const GUITAR_PRESETS: Record<PresetId, GuitarPreset> = {
  clean: {
    id: "clean",
    label: "Clean",
    distortion: 0.0,
    distortionWet: 0.0,
    chebyshevOrder: 1,
    chebyshevWet: 0.0,
    low: 0,
    mid: 0,
    high: 0,
    reverbWet: 0.15,
    attack: 0.008,
    release: 2.8,
    outputGain: 1.0,
  },
  crunch: {
    id: "crunch",
    label: "Crunch",
    distortion: 0.35,
    distortionWet: 1.0,
    chebyshevOrder: 3,
    chebyshevWet: 0.22,
    low: 2,
    mid: -1,
    high: 2,
    reverbWet: 0.08,
    attack: 0.004,
    release: 2.8,
    outputGain: 0.95,
  },
  metal: {
    id: "metal",
    label: "Metal",
    distortion: 0.85,
    distortionWet: 1.0,
    chebyshevOrder: 5,
    chebyshevWet: 0.34,
    low: 4,
    mid: -4,
    high: 5,
    reverbWet: 0.05,
    attack: 0.002,
    release: 2.8,
    outputGain: 0.84,
  },
};

export const PRESET_LIST: readonly GuitarPreset[] = [
  GUITAR_PRESETS.clean,
  GUITAR_PRESETS.crunch,
  GUITAR_PRESETS.metal,
];

const SAMPLE_URLS: Record<string, string> = {
  E2: "E2.mp3",
  A2: "A2.mp3",
  D3: "D3.mp3",
  G3: "G3.mp3",
  B3: "B3.mp3",
  E4: "E4.mp3",
};

const LOCAL_SAMPLE_BASE_URL = "/samples/guitar/";
const CDN_FALLBACK_BASE_URL =
  "https://cdn.jsdelivr.net/gh/gleitz/midi-js-soundfonts@gh-pages/MusyngKite/electric_guitar_clean-mp3/";

export type AudioEngineState = {
  samplerReady: boolean;
  audioUnlocked: boolean;
  loadError: string | null;
  presetId: PresetId;
  tuningId: TuningId;
  palmMuted: boolean;
};

type StateListener = (state: AudioEngineState) => void;

export type PluckEvent = {
  stringIndex: number;
  fretNumber: number;
  velocity: number;
  direction: Stroke;
  palmMuted: boolean;
  timeMs: number;
};

type PluckListener = (event: PluckEvent) => void;
type MuteListener = () => void;

type ActiveSourceLike = { fadeOut: Tone.Unit.Time };
type SamplerInternals = {
  _activeSources?: Map<number, ActiveSourceLike[]>;
};

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Generates a closed-back 4x12 Celestion V30-inspired speaker cabinet impulse
 * response (deterministic, ~38 ms). Tone.js v15 does not ship a `Tone.Cabinet`
 * class, so `Tone.Convolver` loaded with this IR + speaker HP/LP filters forms
 * the cabinet stage in the exact signal-chain slot.
 */
function buildCabinetIR(sampleRate: number): AudioBuffer {
  const durationSec = 0.038;
  const len = Math.max(256, Math.floor(sampleRate * durationSec));
  const rawCtx = Tone.getContext().rawContext;
  const buf = rawCtx.createBuffer(1, len, sampleRate);
  const d = buf.getChannelData(0);

  // Direct impulse + SM57 close-mic grille/baffle early reflections
  const taps: ReadonlyArray<[number, number]> = [
    [0.0, 1.0],
    [0.00038, 0.22],
    [0.00088, -0.14],
    [0.00165, 0.09],
    [0.0029, -0.05],
  ];
  for (const [sec, amp] of taps) {
    const idx = Math.floor(sec * sampleRate);
    if (idx < len) d[idx] += amp;
  }

  // Damped 12" speaker resonant modes weighted by decay rate so 100 Hz stays tight
  // instead of booming and 2.45 kHz gives true Celestion V30 vocal cut.
  const modes: ReadonlyArray<[number, number, number, number]> = [
    [105, 0.008, 180, 0],       // tight closed-back low chunk
    [220, 0.006, 260, 0.2],     // warm woody body
    [720, -0.012, 420, 0],      // gentle midrange notch
    [2450, 0.032, 620, 0],      // V30 upper-mid presence bite
    [3800, 0.018, 820, 0.3],    // articulate pick attack
  ];

  // Deterministic LCG for subtle cab interior diffusion
  let seed = 0x517cc1b7;
  const rand = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed / 0xffffffff) * 2 - 1;
  };

  for (let i = 0; i < len; i++) {
    const t = i / sampleRate;
    let sum = 0;
    for (const [freq, amp, decay, phase] of modes) {
      sum += amp * Math.exp(-decay * t) * Math.cos(2 * Math.PI * freq * t + phase);
    }
    const diffEnv = Math.exp(-t * 210) * (1 - Math.exp(-t * 2400));
    d[i] += sum + rand() * diffEnv * 0.012;
  }

  // Single-pole cabinet cone pre-smoothing (~4.8 kHz; paired with cabLp -24 dB/oct at 5.4 kHz)
  const rc = 1 / (2 * Math.PI * 4800);
  const dt = 1 / sampleRate;
  const a = dt / (rc + dt);
  let lp = 0;
  for (let i = 0; i < len; i++) {
    lp += a * (d[i] - lp);
    const fade = i > len - 64 ? (len - i) / 64 : 1;
    d[i] = lp * fade;
  }

  // Peak-normalize safely; Tone.Convolver normalize:true also balances RMS energy.
  let peak = 0;
  for (let i = 0; i < len; i++) {
    const v = Math.abs(d[i]);
    if (v > peak) peak = v;
  }
  if (peak > 0) {
    const k = 0.85 / peak;
    for (let i = 0; i < len; i++) d[i] *= k;
  }

  return buf;
}

/**
 * Tone.js Electric Guitar Audio Engine.
 *
 * Signal chain:
 * Tone.Sampler (6 open strings: E2, A2, D3, G3, B3, E4)
 *   -> Tone.Distortion (drive 0.0-0.9, 4x oversample)
 *   -> Tone.Chebyshev (order 1/3/5, 4x oversample)
 *   -> Tone.EQ3 (3-band sculpted EQ)
 *   -> Speaker Cabinet (HP 82 Hz -> Tone.Convolver 4x12 IR -> LP 5.4 kHz)
 *   -> Tone.Compressor (-18 dB, 6:1, 3 ms attack, 100 ms release)
 *   -> Tone.Reverb (1.2 s decay, 0.08 wet)
 *   -> Tone.Gain (master volume + instant click-free mute gate)
 *   -> Tone.Limiter (-1 dB)
 *   -> Tone.Destination
 */
export class GuitarEngine {
  private initialized = false;
  private disposed = false;
  private triedCdnFallback = false;

  private sampler: Tone.Sampler | null = null;
  private distortion: Tone.Distortion | null = null;
  private chebyshev: Tone.Chebyshev | null = null;
  private eq: Tone.EQ3 | null = null;
  private cabHp: Tone.Filter | null = null;
  private cabConvolver: Tone.Convolver | null = null;
  private cabLp: Tone.Filter | null = null;
  private compressor: Tone.Compressor | null = null;
  private reverb: Tone.Reverb | null = null;
  private masterGain: Tone.Gain | null = null;
  private limiter: Tone.Limiter | null = null;

  private currentPreset: GuitarPreset = GUITAR_PRESETS.crunch;
  private currentTuning: Tuning = getTuning("standard");
  private baseNotes: string[] = [...this.currentTuning.strings];
  private palmMuted = false;
  private samplerReady = false;
  private audioUnlocked = false;
  private outputLatency = 0.02;
  private palmMuteReleaseTimer: ReturnType<typeof setTimeout> | null = null;
  private loadError: string | null = null;
  private userVolume = 1.0;
  private lastTriggerTime = 0;
  private lastAppliedDistortion = -1;
  private lastAppliedOrder = -1;

  private listeners = new Set<StateListener>();
  private pluckListeners = new Set<PluckListener>();
  private muteListeners = new Set<MuteListener>();
  private stateChangeHandler: (() => void) | null = null;

  getState(): AudioEngineState {
    return {
      samplerReady: this.samplerReady,
      audioUnlocked: this.isAudioRunning(),
      loadError: this.loadError,
      presetId: this.currentPreset.id,
      tuningId: this.currentTuning.id,
      palmMuted: this.palmMuted,
    };
  }

  subscribe(listener: StateListener): () => void {
    this.listeners.add(listener);
    listener(this.getState());
    return () => {
      this.listeners.delete(listener);
    };
  }

  onPluck(listener: PluckListener): () => void {
    this.pluckListeners.add(listener);
    return () => {
      this.pluckListeners.delete(listener);
    };
  }

  onMute(listener: MuteListener): () => void {
    this.muteListeners.add(listener);
    return () => {
      this.muteListeners.delete(listener);
    };
  }

  private emit() {
    const snap = this.getState();
    this.listeners.forEach((fn) => fn(snap));
  }

  isAudioRunning(): boolean {
    try {
      return Tone.getContext().state === "running";
    } catch {
      return this.audioUnlocked;
    }
  }

  /**
   * Builds the Tone.js signal chain and begins loading the 6 open-string guitar
   * samples immediately so the sampler is ready with minimal delay.
   */
  init(): void {
    if (this.initialized || this.disposed) return;
    this.initialized = true;

    const p = this.currentPreset;

    // 1. Distortion (drive 0.0-0.9, 4x oversampling to prevent aliasing)
    this.distortion = new Tone.Distortion({
      distortion: p.distortion,
      oversample: "4x",
      wet: p.distortionWet,
    });
    this.lastAppliedDistortion = p.distortion;

    // 2. Chebyshev (upper harmonics for crunch & metal)
    this.chebyshev = new Tone.Chebyshev({
      order: p.chebyshevOrder,
      oversample: "4x",
      wet: p.chebyshevWet,
    });
    this.lastAppliedOrder = p.chebyshevOrder;

    // 3. EQ3 (default metal-ready scooped curve, updated by active preset)
    this.eq = new Tone.EQ3({
      low: p.low,
      mid: p.mid,
      high: p.high,
      lowFrequency: 240,
      highFrequency: 2600,
    });

    // 4. Cabinet simulation (4x12 Celestion V30-inspired IR + tight speaker filters)
    this.cabHp = new Tone.Filter({
      type: "highpass",
      frequency: 82,
      rolloff: -12,
      Q: 0.7,
    });
    const cabIr = buildCabinetIR(Tone.getContext().sampleRate);
    this.cabConvolver = new Tone.Convolver({
      url: cabIr,
      normalize: true,
    });
    this.cabLp = new Tone.Filter({
      type: "lowpass",
      frequency: 5400,
      rolloff: -24,
      Q: 0.7,
    });

    // 5. Dynamics Compressor (-18 dB, 6:1, 3 ms attack, 100 ms release)
    this.compressor = new Tone.Compressor({
      threshold: -18,
      ratio: 6,
      attack: 0.003,
      release: 0.1,
      knee: 6,
    });

    // 6. Subtle Room Reverb (1.2 s decay, 0.08 wet)
    this.reverb = new Tone.Reverb({
      decay: 1.2,
      preDelay: 0.008,
      wet: p.reverbWet,
    });

    // 7. Master gain (level balance + Step 8 20 ms -> 0 / 5 ms -> 1 instant mute)
    this.masterGain = new Tone.Gain(this.nominalGain());

    // 8. Safety brickwall Limiter (-1 dB) -> Tone.Destination
    this.limiter = new Tone.Limiter(-1);

    // Wire exact signal chain
    this.distortion.connect(this.chebyshev);
    this.chebyshev.connect(this.eq);
    this.eq.connect(this.cabHp);
    this.cabHp.connect(this.cabConvolver);
    this.cabConvolver.connect(this.cabLp);
    this.cabLp.connect(this.compressor);
    this.compressor.connect(this.reverb);
    this.reverb.connect(this.masterGain);
    this.masterGain.connect(this.limiter);
    this.limiter.toDestination();

    // Measure browser audio output latency for pre-compensation
    const rawCtx = Tone.getContext().rawContext as AudioContext & { outputLatency?: number };
    this.outputLatency = rawCtx.outputLatency ?? 0.02;

    // 9. Polyphonic Sampler (6 open-string MP3s in /public/samples/guitar/)
    this.mountSampler(LOCAL_SAMPLE_BASE_URL);

    // Track browser AudioContext unlock state (including mobile background/resume)
    this.audioUnlocked = rawCtx.state === "running";
    this.stateChangeHandler = () => {
      const running = rawCtx.state === "running";
      if (running !== this.audioUnlocked) {
        this.audioUnlocked = running;
        this.emit();
      }
    };
    rawCtx.addEventListener("statechange", this.stateChangeHandler);
    this.emit();
  }

  private mountSampler(baseUrl: string): void {
    if (!this.distortion || this.disposed) return;
    if (this.sampler) {
      this.sampler.dispose();
      this.sampler = null;
    }

    const p = this.currentPreset;
    const sampler = new Tone.Sampler({
      urls: SAMPLE_URLS,
      baseUrl,
      attack: this.palmMuted ? 0.001 : p.attack,
      release: this.palmMuted ? 0.09 : p.release,
      curve: "exponential",
      onload: () => {
        if (this.disposed || this.sampler !== sampler) return;
        this.samplerReady = true;
        this.loadError = null;
        this.emit();
      },
      onerror: (err) => {
        if (this.disposed || this.sampler !== sampler) return;
        // Fallback if host serves single-file HTML without sibling /samples/guitar/
        if (!this.triedCdnFallback && baseUrl === LOCAL_SAMPLE_BASE_URL) {
          this.triedCdnFallback = true;
          this.mountSampler(CDN_FALLBACK_BASE_URL);
          return;
        }
        this.loadError = err?.message || "Failed to load guitar samples";
        this.emit();
      },
    }).connect(this.distortion);

    this.sampler = sampler;
  }

  private nominalGain(): number {
    return clamp(this.userVolume * this.currentPreset.outputGain, 0, 1.25);
  }

  private setDistortionAmount(amount: number): void {
    if (!this.distortion) return;
    const clamped = clamp(amount, 0, 0.95);
    if (Math.abs(clamped - this.lastAppliedDistortion) < 1e-4) return;
    this.distortion.distortion = clamped;
    this.lastAppliedDistortion = clamped;
  }

  private setChebyshevOrder(order: number): void {
    if (!this.chebyshev) return;
    const rounded = Math.max(1, Math.round(order));
    if (rounded === this.lastAppliedOrder) return;
    this.chebyshev.order = rounded;
    this.lastAppliedOrder = rounded;
  }

  /**
   * Unlocks the Web Audio context inside a user gesture handler (button click,
   * touch, or first detected strum). Resolves true when state is "running".
   */
  async unlock(): Promise<boolean> {
    this.init();
    try {
      await Tone.start();
    } catch {
      // Browser rejected auto-start outside direct user gesture; overlay remains visible.
    }
    this.audioUnlocked = this.isAudioRunning();
    this.emit();
    return this.audioUnlocked;
  }

  /**
   * Switches between Clean, Crunch, and Metal presets in real time using a
   * glitch-free 50 ms rampTo crossfade on all continuous Tone.js parameters.
   */
  setPreset(presetId: PresetId): void {
    const preset = GUITAR_PRESETS[presetId];
    if (!preset) return;
    this.currentPreset = preset;

    if (this.initialized) {
      const ramp = 0.05; // 50 ms crossfade
      const targetDrive = this.palmMuted ? Math.min(0.95, preset.distortion + 0.1) : preset.distortion;
      const targetDistWet = this.palmMuted ? Math.max(preset.distortionWet, 0.28) : preset.distortionWet;

      this.setDistortionAmount(targetDrive);
      this.distortion?.wet.rampTo(targetDistWet, ramp);
      this.setChebyshevOrder(preset.chebyshevOrder);
      this.chebyshev?.wet.rampTo(preset.chebyshevWet, ramp);

      this.eq?.low.rampTo(preset.low, ramp);
      this.eq?.mid.rampTo(preset.mid, ramp);
      this.eq?.high.rampTo(preset.high, ramp);
      this.reverb?.wet.rampTo(preset.reverbWet, ramp);
      this.masterGain?.gain.rampTo(this.nominalGain(), ramp);

      if (this.sampler) {
        this.sampler.attack = this.palmMuted ? 0.001 : preset.attack;
        this.sampler.release = this.palmMuted ? 0.09 : preset.release;
      }
    }

    this.emit();
  }

  /**
   * Switches guitar tuning. Immediately releases all ringing notes first, then
   * updates `baseNotes` used by `pluckString()`.
   */
  setTuning(tuningId: TuningId): void {
    const next = getTuning(tuningId);
    if (next.id === this.currentTuning.id) return;

    if (this.sampler) {
      this.chokeActiveVoices(0.015);
      this.sampler.releaseAll(Tone.now());
    }
    this.muteListeners.forEach((fn) => fn());
    this.currentTuning = next;
    this.baseNotes = setActiveBaseNotes(next.strings);
    this.emit();
  }

  getBaseNotes(): readonly string[] {
    return this.baseNotes;
  }

  setVolume(v: number): void {
    this.userVolume = clamp(v, 0, 1);
    this.masterGain?.gain.rampTo(this.nominalGain(), 0.03);
  }

  getAudioTimeFor(crossingTimeMs: number): number {
    const rawCtx = Tone.getContext().rawContext as AudioContext;
    return rawCtx.currentTime + (crossingTimeMs - performance.now()) / 1000 + this.outputLatency;
  }

  /**
   * Core play interface called by the gesture layer.
   *
   * @param stringIndex  0 (low E) -> 5 (high e)
   * @param fretNumber   0 (open) -> 24
   * @param velocity     0.0 -> 1.0 (from strum speed)
   * @param direction    "down" | "up"
   * @param audioTime    Optional pre-computed AudioContext target time (seconds)
   */
  pluckString(
    stringIndex: number,
    fretNumber: number,
    velocity: number,
    direction: Stroke = "down",
    audioTime?: number,
  ): void {
    if (stringIndex < 0 || stringIndex >= this.baseNotes.length) return;
    if (fretNumber < 0 || fretNumber > 24) return;
    if (!this.sampler || !this.samplerReady) return;

    if (!this.isAudioRunning()) {
      void this.unlock();
    }

    const baseNote = this.baseNotes[stringIndex];
    const note = Tone.Frequency(baseNote).transpose(fretNumber).toNote();
    const v = clamp(velocity, 0, 1);

    // Logarithmic velocity -> volume mapping, converted to linear NormalRange [0.3, 1.0]
    // because Tone.Sampler.triggerAttackRelease's 4th argument expects 0-1 linear gain.
    const volumeDb = (1 - v) * Tone.gainToDb(0.3);
    const voiceGain = clamp(Tone.dbToGain(volumeDb), 0.3, 1.0);

    // Velocity -> brightness: faster strum = brighter attack; up-strums are slightly brighter.
    const brightnessBoost = direction === "up" ? 0.08 : 0;
    const targetHigh = this.currentPreset.high + v * 2.5 + brightnessBoost;
    this.eq?.high.rampTo(targetHigh, 0.01);

    const minPlayableTime = Tone.now();
    const targetTime =
      audioTime !== undefined
        ? Math.max(minPlayableTime, audioTime)
        : minPlayableTime + this.outputLatency;
    const now = Math.max(targetTime, this.lastTriggerTime + 0.0001);
    this.lastTriggerTime = now;
    const duration = this.palmMuted ? 0.09 : this.currentPreset.release;

    this.sampler.triggerAttackRelease(note, duration, now, voiceGain);

    const event: PluckEvent = {
      stringIndex,
      fretNumber,
      velocity: v,
      direction,
      palmMuted: this.palmMuted,
      timeMs: performance.now(),
    };
    this.pluckListeners.forEach((fn) => fn(event));
  }

  /** Convenience helper to audition a full chord strum across all unmuted strings. */
  strumChord(
    frets: readonly number[],
    velocity = 0.78,
    direction: Stroke = "down",
  ): void {
    if (!this.sampler || !this.samplerReady) return;
    const order = direction === "down" ? [0, 1, 2, 3, 4, 5] : [5, 4, 3, 2, 1, 0];
    order.forEach((stringIdx, step) => {
      const fret = frets[stringIdx];
      if (fret == null || fret < 0) return;
      window.setTimeout(() => {
        if (!this.disposed) this.pluckString(stringIdx, fret, velocity, direction);
      }, step * 16);
    });
  }

  /**
   * Step 7 – Palm mute (flat-palm gesture over strings).
   * Engages tight 1 ms attack, 90 ms choked release, and +0.1 distortion grit.
   * Holds release for 50 ms on deactivation so ringing notes finish cleanly.
   */
  setPalmMute(active: boolean): void {
    if (active === this.palmMuted) return;
    this.palmMuted = active;

    if (this.palmMuteReleaseTimer) {
      clearTimeout(this.palmMuteReleaseTimer);
      this.palmMuteReleaseTimer = null;
    }

    if (this.initialized) {
      const p = this.currentPreset;
      if (active) {
        if (this.sampler) {
          this.sampler.attack = 0.001;
          this.sampler.set({ release: 0.09 });
        }
        this.setDistortionAmount(Math.min(0.95, p.distortion + 0.1));
        if (p.distortionWet < 0.28) {
          this.distortion?.wet.rampTo(0.28, 0.03);
        }
      } else {
        if (this.sampler) {
          this.sampler.attack = p.attack;
        }
        this.palmMuteReleaseTimer = setTimeout(() => {
          this.palmMuteReleaseTimer = null;
          if (!this.palmMuted && this.sampler && !this.disposed) {
            this.sampler.set({ release: this.currentPreset.release });
          }
        }, 50);
        this.setDistortionAmount(p.distortion);
        this.distortion?.wet.rampTo(p.distortionWet, 0.03);
        this.chebyshev?.wet.rampTo(p.chebyshevWet, 0.03);
        this.eq?.low.rampTo(p.low, 0.03);
        this.eq?.mid.rampTo(p.mid, 0.03);
        this.eq?.high.rampTo(p.high, 0.03);
        this.reverb?.wet.rampTo(p.reverbWet, 0.03);
      }
    }

    this.emit();
  }

  /**
   * Step 8 – Immediate mute (closed-fist gesture over strings).
   * Stops all active sampler notes and ramps master gain to 0 over 20 ms,
   * then cleanly back to nominal gain over 5 ms so ringing notes die instantly.
   */
  immediateMute(): void {
    if (!this.initialized || !this.sampler || !this.masterGain) return;
    const now = Tone.now();

    // Shorten fadeOut on currently ringing voices so 2.8 s tails don't return after the gate opens.
    this.chokeActiveVoices(0.015);
    this.sampler.releaseAll(now);

    const g = this.masterGain.gain;
    g.cancelScheduledValues(now);
    g.rampTo(0, 0.02, now);
    g.rampTo(this.nominalGain(), 0.005, now + 0.024);
    this.muteListeners.forEach((fn) => fn());
  }

  private chokeActiveVoices(fadeOutSec: number): void {
    const internal = (this.sampler as unknown as SamplerInternals | null)?._activeSources;
    if (!internal) return;
    internal.forEach((sources) => {
      sources.forEach((src) => {
        try {
          src.fadeOut = fadeOutSec;
        } catch {
          // Ignore if source already finalized.
        }
      });
    });
  }

  /** Stops all ringing strings when camera stops (backwards-compatible hook). */
  stopAll(): void {
    this.setPalmMute(false);
    this.immediateMute();
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    if (this.palmMuteReleaseTimer) {
      clearTimeout(this.palmMuteReleaseTimer);
      this.palmMuteReleaseTimer = null;
    }
    if (this.stateChangeHandler) {
      try {
        Tone.getContext().rawContext.removeEventListener("statechange", this.stateChangeHandler);
      } catch {
        // ignore
      }
      this.stateChangeHandler = null;
    }
    this.sampler?.dispose();
    this.distortion?.dispose();
    this.chebyshev?.dispose();
    this.eq?.dispose();
    this.cabHp?.dispose();
    this.cabConvolver?.dispose();
    this.cabLp?.dispose();
    this.compressor?.dispose();
    this.reverb?.dispose();
    this.masterGain?.dispose();
    this.limiter?.dispose();
    this.listeners.clear();
    this.pluckListeners.clear();
    this.muteListeners.clear();
  }
}

/** Shared engine instance and direct core `pluckString()` helper for convenience. */
export const guitarEngine = new GuitarEngine();

export function pluckString(
  stringIndex: number,
  fretNumber: number,
  velocity: number,
  direction: Stroke = "down",
  audioTime?: number,
): void {
  guitarEngine.pluckString(stringIndex, fretNumber, velocity, direction, audioTime);
}