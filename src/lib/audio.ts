import * as Tone from "tone";
import { getTuning, setActiveBaseNotes, type Tuning, type TuningId } from "./music";

/** Pick stroke direction. Up-strums are brighter and slightly thinner than down-strums. */
export type Stroke = "down" | "up";

export type PresetId = "clean" | "crunch" | "metal";

export type GuitarPreset = {
  id: PresetId;
  label: string;
  distortion: number;       // 0.0 - 1.0 (drive intensity)
  distortionWet: number;    // 0 on Clean so amp drive bypasses cleanly
  preGain: number;          // Pre-amp gain multiplier into dual-stage tube saturation
  preMidDb: number;         // Tube-Screamer style pre-clipping mid push (dB at 900 Hz)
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
    preGain: 1.0,
    preMidDb: 0,
    low: 0,
    mid: 0,
    high: 0,
    reverbWet: 0.14,
    attack: 0.008,
    release: 2.8,
    outputGain: 1.0,
  },
  crunch: {
    id: "crunch",
    label: "Crunch",
    distortion: 0.52,
    distortionWet: 1.0,
    preGain: 2.8,
    preMidDb: 4.0,
    low: 2.5,
    mid: 1.5,
    high: 3.0,
    reverbWet: 0.07,
    attack: 0.003,
    release: 2.8,
    outputGain: 0.9,
  },
  metal: {
    id: "metal",
    label: "Metal",
    distortion: 0.92,
    distortionWet: 1.0,
    preGain: 6.2,
    preMidDb: 6.0,
    low: 4.5,
    mid: -5.0,
    high: 4.5,
    reverbWet: 0.04,
    attack: 0.002,
    release: 2.6,
    outputGain: 0.85,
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
 * Asymmetric tube saturation transfer curve.
 * Positive and negative half-cycles clip slightly differently (like a real 12AX7
 * triode), producing warm 2nd-order thickness alongside aggressive 3rd-order grit.
 */
function buildAsymmetricTubeCurve(drive: number, asymmetry: number, samples = 2048): Float32Array {
  const curve = new Float32Array(samples);
  const k = Math.max(0.5, drive);
  const zeroOffset = Math.tanh(asymmetry);
  const norm = Math.max(1e-4, Math.tanh(k + asymmetry) - zeroOffset);

  for (let i = 0; i < samples; i++) {
    const x = (i * 2) / (samples - 1) - 1;
    const shaped = Math.tanh(k * x + asymmetry) - zeroOffset;
    curve[i] = clamp(shaped / norm, -1, 1);
  }
  return curve;
}

/**
 * Generates a closed-back 4x12 Celestion V30-inspired speaker cabinet impulse
 * response (deterministic, ~36 ms, zero harsh white-noise fizz).
 */
function buildCabinetIR(sampleRate: number): AudioBuffer {
  const durationSec = 0.036;
  const len = Math.max(256, Math.floor(sampleRate * durationSec));
  const rawCtx = Tone.getContext().rawContext;
  const buf = rawCtx.createBuffer(1, len, sampleRate);
  const d = buf.getChannelData(0);

  // Direct impulse + SM57 close-mic grille/baffle early reflections
  const taps: ReadonlyArray<[number, number]> = [
    [0.0, 1.0],
    [0.00036, 0.24],
    [0.00084, -0.15],
    [0.00155, 0.08],
    [0.0027, -0.04],
  ];
  for (const [sec, amp] of taps) {
    const idx = Math.floor(sec * sampleRate);
    if (idx < len) d[idx] += amp;
  }

  // Damped 12" speaker resonant modes: tight 105 Hz thump, woody 220 Hz body,
  // 680 Hz box dip, 2.35 kHz V30 vocal bite, and 3.6 kHz pick edge.
  const modes: ReadonlyArray<[number, number, number, number]> = [
    [105, 0.012, 175, 0],
    [220, 0.007, 250, 0.2],
    [680, -0.014, 410, 0],
    [2350, 0.034, 600, 0],
    [3600, 0.014, 860, 0.3],
  ];

  for (let i = 0; i < len; i++) {
    const t = i / sampleRate;
    let sum = 0;
    for (const [freq, amp, decay, phase] of modes) {
      sum += amp * Math.exp(-decay * t) * Math.cos(2 * Math.PI * freq * t + phase);
    }
    d[i] += sum;
  }

  // Smooth cone low-pass (~4.2 kHz) to eliminate digital buzz
  const rc = 1 / (2 * Math.PI * 4200);
  const dt = 1 / sampleRate;
  const a = dt / (rc + dt);
  let lp = 0;
  for (let i = 0; i < len; i++) {
    lp += a * (d[i] - lp);
    const fade = i > len - 64 ? (len - i) / 64 : 1;
    d[i] = lp * fade;
  }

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
 * Tone.js Heavy-Metal Electric Guitar Audio Engine.
 *
 * Signal chain:
 * Tone.Sampler (6 open strings: E2, A2, D3, G3, B3, E4)
 *   + Pick-Attack Transient (bandpass noise burst -> fast envelope -> pre-amp / clean)
 *   ├─(A: Clean bypass)─────────────────────────────────────────────┐
 *   └─(B: High-Gain Amp)                                            │
 *       -> Pre-HP (110 Hz, tightens sub-bass mud)                   │
 *       -> Pre-Mid Boost (900 Hz Tube-Screamer push)                │
 *       -> Pre-Gain -> Tube Stage 1 (asymmetric WaveShaper, 2x)     │
 *       -> Inter-Stage LP (4.8 kHz) -> Tube Stage 2 (WaveShaper, 2x)│
 *   -> Tone.CrossFade (clean vs amp)                                │
 *   -> Tone.EQ3 (3-band post-amp tone stack)
 *   -> Palm-Mute Chug Resonance (125 Hz peaking bump when palmMuted)
 *   -> Speaker Cabinet (HP 85 Hz -> Tone.Convolver 4x12 IR -> LP 4.5 kHz)
 *   -> Tone.Compressor (-16 dB, 5:1, 2 ms attack, 80 ms release)
 *   -> Tone.Reverb (1.1 s decay)
 *   -> Dual-Mic Stereo Spread (L direct + R 6.5 ms room/cab offset)
 *   -> Tone.Gain (master volume + instant click-free mute gate)
 *   -> Tone.Limiter (-1 dB)
 *   -> Tone.Destination
 */
export class GuitarEngine {
  private initialized = false;
  private disposed = false;
  private triedCdnFallback = false;

  private sampler: Tone.Sampler | null = null;
  private pickNoise: Tone.Noise | null = null;
  private pickFilter: Tone.Filter | null = null;
  private pickEnv: Tone.Gain | null = null;
  private preHp: Tone.Filter | null = null;
  private preMidBoost: Tone.Filter | null = null;
  private preGain: Tone.Gain | null = null;
  private tubeStage1: Tone.WaveShaper | null = null;
  private interStageLp: Tone.Filter | null = null;
  private tubeStage2: Tone.WaveShaper | null = null;
  private driveFade: Tone.CrossFade | null = null;
  private eq: Tone.EQ3 | null = null;
  private palmThumpFilter: Tone.Filter | null = null;
  private cabHp: Tone.Filter | null = null;
  private cabConvolver: Tone.Convolver | null = null;
  private cabLp: Tone.Filter | null = null;
  private compressor: Tone.Compressor | null = null;
  private reverb: Tone.Reverb | null = null;
  private stereoSplit: Tone.Split | null = null;
  private stereoRightDelay: Tone.Delay | null = null;
  private stereoMerge: Tone.Merge | null = null;
  private masterGain: Tone.Gain | null = null;
  private limiter: Tone.Limiter | null = null;

  private currentPreset: GuitarPreset = GUITAR_PRESETS.metal;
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

    // 1. Pre-distortion tightening (Tube Screamer style HP + 900 Hz mid push)
    this.preHp = new Tone.Filter({
      type: "highpass",
      frequency: 110,
      rolloff: -12,
      Q: 0.7,
    });
    this.preMidBoost = new Tone.Filter({
      type: "peaking",
      frequency: 900,
      Q: 1.1,
      gain: p.preMidDb,
    });
    this.preGain = new Tone.Gain(p.preGain);

    // 1b. Velocity-scaled pick-attack transient generator (adds realistic plectrum bite)
    this.pickNoise = new Tone.Noise("pink");
    this.pickFilter = new Tone.Filter({
      type: "bandpass",
      frequency: 2400,
      Q: 1.8,
    });
    this.pickEnv = new Tone.Gain(0);
    this.pickNoise.connect(this.pickFilter);
    this.pickFilter.connect(this.pickEnv);
    this.pickNoise.start();

    // 2. Cascaded Dual-Stage Asymmetric Tube Saturation (2x oversample for low CPU)
    this.tubeStage1 = new Tone.WaveShaper(
      buildAsymmetricTubeCurve(2.2 + p.distortion * 3.8, 0.18),
      2048,
    );
    this.tubeStage1.oversample = "2x";

    this.interStageLp = new Tone.Filter({
      type: "lowpass",
      frequency: 4800,
      rolloff: -12,
      Q: 0.7,
    });

    this.tubeStage2 = new Tone.WaveShaper(
      buildAsymmetricTubeCurve(1.8 + p.distortion * 3.2, -0.10),
      2048,
    );
    this.tubeStage2.oversample = "2x";

    this.driveFade = new Tone.CrossFade(p.distortionWet);

    // 3. Post-amp EQ3 + Palm-Mute Cabinet Chug Resonance (125 Hz)
    this.eq = new Tone.EQ3({
      low: p.low,
      mid: p.mid,
      high: p.high,
      lowFrequency: 220,
      highFrequency: 2800,
    });
    this.palmThumpFilter = new Tone.Filter({
      type: "peaking",
      frequency: 125,
      Q: 1.6,
      gain: this.palmMuted ? 3.8 : 0,
    });

    // 4. 4x12 Speaker Cabinet Simulation (HP 85 Hz -> IR -> LP 4.5 kHz)
    this.cabHp = new Tone.Filter({
      type: "highpass",
      frequency: 85,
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
      frequency: 4500,
      rolloff: -24,
      Q: 0.7,
    });

    // 5. Tight Dynamics Compressor (-16 dB, 5:1, 2 ms attack, 80 ms release)
    this.compressor = new Tone.Compressor({
      threshold: -16,
      ratio: 5,
      attack: 0.002,
      release: 0.08,
      knee: 4,
    });

    // 6. Subtle Room Reverb + Dual-Mic Stereo Depth
    this.reverb = new Tone.Reverb({
      decay: 1.1,
      preDelay: 0.008,
      wet: p.reverbWet,
    });
    this.stereoSplit = new Tone.Split();
    this.stereoRightDelay = new Tone.Delay(0.0065, 0.02);
    this.stereoMerge = new Tone.Merge();

    // 7. Master gain + Brickwall Limiter
    this.masterGain = new Tone.Gain(this.nominalGain());
    this.limiter = new Tone.Limiter(-1);

    // Wire pick transient + high-gain amp branch -> CrossFade.b
    this.pickEnv.connect(this.preMidBoost);
    this.pickEnv.connect(this.driveFade.a);
    this.preHp.connect(this.preMidBoost);
    this.preMidBoost.connect(this.preGain);
    this.preGain.connect(this.tubeStage1);
    this.tubeStage1.connect(this.interStageLp);
    this.interStageLp.connect(this.tubeStage2);
    this.tubeStage2.connect(this.driveFade.b);

    // Wire post-amp tone stack -> cabinet -> dynamics -> stereo depth -> output
    this.driveFade.connect(this.eq);
    this.eq.connect(this.palmThumpFilter);
    this.palmThumpFilter.connect(this.cabHp);
    this.cabHp.connect(this.cabConvolver);
    this.cabConvolver.connect(this.cabLp);
    this.cabLp.connect(this.compressor);
    this.compressor.connect(this.reverb);
    this.reverb.connect(this.stereoSplit);
    this.stereoSplit.connect(this.stereoMerge, 0, 0);
    this.stereoSplit.connect(this.stereoRightDelay, 1);
    this.stereoRightDelay.connect(this.stereoMerge, 0, 1);
    this.stereoMerge.connect(this.masterGain);
    this.masterGain.connect(this.limiter);
    this.limiter.toDestination();

    // Measure browser audio output latency for pre-compensation
    const rawCtx = Tone.getContext().rawContext as AudioContext & { outputLatency?: number };
    this.outputLatency = rawCtx.outputLatency ?? 0.02;

    // 8. Polyphonic Sampler
    this.mountSampler(LOCAL_SAMPLE_BASE_URL);

    // Track browser AudioContext unlock state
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
    if (!this.preHp || !this.driveFade || this.disposed) return;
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
        if (!this.triedCdnFallback && baseUrl === LOCAL_SAMPLE_BASE_URL) {
          this.triedCdnFallback = true;
          this.mountSampler(CDN_FALLBACK_BASE_URL);
          return;
        }
        this.loadError = err?.message || "Failed to load guitar samples";
        this.emit();
      },
    });

    // Feed both Clean bypass (CrossFade.a) and High-Gain Amp (preHp -> CrossFade.b)
    sampler.connect(this.driveFade.a);
    sampler.connect(this.preHp);
    this.sampler = sampler;
  }

  private nominalGain(): number {
    return clamp(this.userVolume * this.currentPreset.outputGain, 0, 1.25);
  }

  private applyDriveCurves(distortion: number): void {
    if (this.tubeStage1) {
      this.tubeStage1.curve = buildAsymmetricTubeCurve(2.2 + distortion * 3.8, 0.18);
    }
    if (this.tubeStage2) {
      this.tubeStage2.curve = buildAsymmetricTubeCurve(1.8 + distortion * 3.2, -0.10);
    }
  }

  /**
   * Unlocks the Web Audio context inside a user gesture handler.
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
      const ramp = 0.05;
      const targetDrive = this.palmMuted ? Math.min(1.0, preset.distortion + 0.08) : preset.distortion;
      const targetWet = this.palmMuted ? Math.max(preset.distortionWet, 0.85) : preset.distortionWet;
      const targetPreGain = this.palmMuted ? preset.preGain + 1.2 : preset.preGain;

      this.applyDriveCurves(targetDrive);
      this.driveFade?.fade.rampTo(targetWet, ramp);
      this.preGain?.gain.rampTo(targetPreGain, ramp);
      this.preMidBoost?.gain.rampTo(preset.preMidDb, ramp);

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

    // Logarithmic velocity -> linear gain [0.35, 1.0] (up-strums slightly brighter/snappier)
    const volumeDb = (1 - v) * Tone.gainToDb(0.35);
    const voiceGain = clamp(Tone.dbToGain(volumeDb) * (direction === "up" ? 1.04 : 1.0), 0.35, 1.0);

    const minPlayableTime = Tone.now();
    const targetTime =
      audioTime !== undefined
        ? Math.max(minPlayableTime, audioTime)
        : minPlayableTime + this.outputLatency;
    const now = Math.max(targetTime, this.lastTriggerTime + 0.0001);
    this.lastTriggerTime = now;
    const duration = this.palmMuted ? 0.09 : this.currentPreset.release;

    // Schedule crisp 11 ms plectrum pick-attack transient scaled by velocity & string gauge
    if (this.pickEnv && this.pickFilter) {
      const stringFactor = 0.72 + (stringIndex / 5) * 0.45;
      const centerHz = (direction === "up" ? 2850 : 2150) * stringFactor;
      const peakGain = clamp(v * (this.palmMuted ? 0.14 : 0.10), 0.02, 0.16);
      this.pickFilter.frequency.setValueAtTime(centerHz, now);
      this.pickEnv.gain.cancelScheduledValues(now);
      this.pickEnv.gain.setValueAtTime(0.0001, now);
      this.pickEnv.gain.linearRampToValueAtTime(peakGain, now + 0.0015);
      this.pickEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.011);
    }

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
   * Engages tight 1 ms attack, 90 ms choked release, 125 Hz cabinet thump, and extra pre-gain chunk.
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
        this.applyDriveCurves(Math.min(1.0, p.distortion + 0.08));
        this.preGain?.gain.rampTo(p.preGain + 1.2, 0.02);
        this.palmThumpFilter?.gain.rampTo(3.8, 0.02);
        if (p.distortionWet < 0.85) {
          this.driveFade?.fade.rampTo(0.85, 0.02);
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
        this.applyDriveCurves(p.distortion);
        this.preGain?.gain.rampTo(p.preGain, 0.03);
        this.palmThumpFilter?.gain.rampTo(0, 0.03);
        this.driveFade?.fade.rampTo(p.distortionWet, 0.03);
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
    this.pickNoise?.dispose();
    this.pickFilter?.dispose();
    this.pickEnv?.dispose();
    this.preHp?.dispose();
    this.preMidBoost?.dispose();
    this.preGain?.dispose();
    this.tubeStage1?.dispose();
    this.interStageLp?.dispose();
    this.tubeStage2?.dispose();
    this.driveFade?.dispose();
    this.eq?.dispose();
    this.palmThumpFilter?.dispose();
    this.cabHp?.dispose();
    this.cabConvolver?.dispose();
    this.cabLp?.dispose();
    this.compressor?.dispose();
    this.reverb?.dispose();
    this.stereoSplit?.dispose();
    this.stereoRightDelay?.dispose();
    this.stereoMerge?.dispose();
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