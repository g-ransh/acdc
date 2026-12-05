import { fretFreq, type Tuning } from "./music";

export type Pattern = "chug" | "anthem" | "pop";
export type KitStyle = "gallop" | "blast" | "rock";

export type SequenceBar = { name: string; frets: number[] | null };

export type SequenceConfig = {
  bars: SequenceBar[];
  bpm: number;
  tuning: Tuning;
  pattern: Pattern;
  kick: KitStyle;
  drums: boolean;
  autoStrum: boolean;
  onBar?: (index: number) => void;
};

// 1 = downstroke, 2 = upstroke, 0 = rest. One value per eighth note.
const PATTERNS: Record<Pattern, number[]> = {
  chug: [1, 1, 1, 1, 1, 1, 1, 1],
  anthem: [1, 0, 1, 2, 1, 2, 1, 2],
  // D  D  U  U  D  U  D  rest — the feel of the song.
  pop: [1, 1, 2, 2, 1, 2, 1, 0],
};
// Sixteenth-note steps inside a bar.
const KICKS: Record<KitStyle, number[]> = {
  gallop: [0, 3, 4, 7, 8, 11, 12, 15],
  blast: [0, 2, 4, 6, 8, 10, 12, 14],
  rock: [0, 6, 8, 14],
};
const SNARE_STEPS = [4, 12];

/** Asymmetric soft/hard clipping curve: the "tube" character of a distorted amp. */
function driveCurve(k: number, asym: number) {
  const n = 2048;
  const c = new Float32Array(n);
  const maxY = Math.tanh(k * (1 + asym)) - Math.tanh(k * asym);
  for (let i = 0; i < n; i++) {
    const x = (i / (n - 1)) * 2 - 1;
    c[i] = (Math.tanh(k * (x + asym)) - Math.tanh(k * asym)) / maxY;
  }
  return c;
}

/** Speaker-cabinet style impulse response (short, dark, mid-focused). */
function cabIR(ctx: AudioContext, seconds: number) {
  const len = Math.floor(ctx.sampleRate * seconds);
  const buf = ctx.createBuffer(1, len, ctx.sampleRate);
  const d = buf.getChannelData(0);
  let lp = 0;
  for (let i = 0; i < len; i++) {
    const t = i / len;
    const env = Math.exp(-t * 9);
    lp += 0.3 * ((Math.random() * 2 - 1) - lp);
    d[i] = i === 0 ? 1 : lp * env * 0.5;
  }
  return buf;
}

/** Small room reverb impulse response. */
function roomIR(ctx: AudioContext, seconds: number) {
  const len = Math.floor(ctx.sampleRate * seconds);
  const buf = ctx.createBuffer(2, len, ctx.sampleRate);
  for (let ch = 0; ch < 2; ch++) {
    const d = buf.getChannelData(ch);
    for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.exp((-i / len) * 5);
  }
  return buf;
}

/**
 * Electric guitar + drums synthesiser built on the Web Audio API.
 * Strings: Karplus-Strong plucked-string model (physically modelled, not a sample).
 * Amp: high-gain pre-amp -> mid scoop -> power-amp clip -> cabinet IR -> room reverb.
 */
export class GuitarEngine {
  ctx: AudioContext | null = null;
  private input!: GainNode;
  private pre!: GainNode;
  private wet!: GainNode;
  private master!: GainNode;
  private drumBus!: GainNode;
  private noise!: AudioBuffer;
  private seqTimer: ReturnType<typeof setInterval> | null = null;

  // Settings are kept even before the AudioContext exists, then applied on init.
  private s = { volume: 0.8, drive: 1, reverb: 0.18, drums: 0.6, sustain: 0.9992 };

  get time() {
    return this.ctx ? this.ctx.currentTime : 0;
  }

  get playing() {
    return this.seqTimer !== null;
  }

  async init() {
    if (this.ctx) {
      if (this.ctx.state === "suspended") await this.ctx.resume();
      return;
    }
    const ctx = new AudioContext({ latencyHint: "interactive" });
    this.ctx = ctx;

    this.input = ctx.createGain();
    const hp = ctx.createBiquadFilter();
    hp.type = "highpass";
    hp.frequency.value = 90;
    hp.Q.value = 0.7;

    this.pre = ctx.createGain();
    const clip1 = ctx.createWaveShaper();
    clip1.curve = driveCurve(10, 0.15);
    clip1.oversample = "4x";

    const tight = ctx.createBiquadFilter();
    tight.type = "lowpass";
    tight.frequency.value = 6500;

    const scoop = ctx.createBiquadFilter(); // classic metal mid scoop
    scoop.type = "peaking";
    scoop.frequency.value = 550;
    scoop.gain.value = -5;
    scoop.Q.value = 1;

    const presence = ctx.createBiquadFilter();
    presence.type = "peaking";
    presence.frequency.value = 2800;
    presence.gain.value = 4;
    presence.Q.value = 1.2;

    const clip2 = ctx.createWaveShaper();
    clip2.curve = driveCurve(3, 0.05);
    clip2.oversample = "4x";

    const cab = ctx.createConvolver();
    cab.buffer = cabIR(ctx, 0.03);
    const cabLp = ctx.createBiquadFilter();
    cabLp.type = "lowpass";
    cabLp.frequency.value = 5200;

    const verb = ctx.createConvolver();
    verb.buffer = roomIR(ctx, 1.4);
    this.wet = ctx.createGain();

    const comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -14;
    comp.ratio.value = 4;
    comp.attack.value = 0.003;
    comp.release.value = 0.2;

    this.master = ctx.createGain();
    this.master.connect(ctx.destination);
    comp.connect(this.master);

    // Guitar chain
    this.input.connect(hp).connect(this.pre).connect(clip1).connect(tight)
      .connect(scoop).connect(presence).connect(clip2).connect(cab).connect(cabLp);
    cabLp.connect(comp);
    cabLp.connect(verb).connect(this.wet).connect(comp);

    // Drum chain
    this.drumBus = ctx.createGain();
    this.drumBus.connect(comp);

    // Noise source for snares / hats
    this.noise = ctx.createBuffer(1, ctx.sampleRate, ctx.sampleRate);
    const nd = this.noise.getChannelData(0);
    for (let i = 0; i < nd.length; i++) nd[i] = Math.random() * 2 - 1;

    this.applySettings();
  }

  private applySettings() {
    if (!this.ctx) return;
    const t = this.ctx.currentTime;
    this.master.gain.setTargetAtTime(this.s.volume, t, 0.02);
    this.pre.gain.setTargetAtTime(0.6 + this.s.drive * 1.4, t, 0.02);
    this.wet.gain.setTargetAtTime(this.s.reverb, t, 0.02);
    this.drumBus.gain.setTargetAtTime(this.s.drums, t, 0.02);
  }

  setVolume(v: number) { this.s.volume = v; this.applySettings(); }
  setDrive(v: number) { this.s.drive = v; this.applySettings(); }
  setReverb(v: number) { this.s.reverb = v; this.applySettings(); }
  setDrums(v: number) { this.s.drums = v; this.applySettings(); }
  setSustain(v: number) { this.s.sustain = v; }

  /** Plucks one string. Karplus-Strong: a noise burst circulating in a tuned, lossy delay line. */
  pluck(freq: number, when: number, vel: number, mute = false) {
    const ctx = this.ctx;
    if (!ctx || freq <= 0) return;
    const sr = ctx.sampleRate;
    const N = Math.max(2, Math.round(sr / freq - 0.5));
    const len = Math.floor(sr * (mute ? 0.6 : 2.6));
    const buf = ctx.createBuffer(1, len, sr);
    const y = buf.getChannelData(0);

    // Pick attack: a short, lowpassed noise burst.
    let lp = 0;
    for (let i = 0; i <= N && i < len; i++) {
      lp = lp * 0.35 + (Math.random() * 2 - 1) * 0.65;
      y[i] = lp;
    }
    // Palm mute shortens the decay; otherwise use the sustain setting.
    const decay = mute ? 0.975 : this.s.sustain;
    for (let i = N + 1; i < len; i++) {
      y[i] = decay * 0.5 * (y[i - N] + y[i - N - 1]);
    }
    // Normalise so every string hits at the same level.
    let peak = 0;
    for (let i = 0; i < len; i++) { const a = Math.abs(y[i]); if (a > peak) peak = a; }
    if (peak > 0) {
      const k = 0.6 / peak;
      for (let i = 0; i < len; i++) y[i] *= k;
    }

    const src = ctx.createBufferSource();
    src.buffer = buf;
    const g = ctx.createGain();
    g.gain.value = vel * (mute ? 0.85 : 1);
    src.connect(g).connect(this.input);
    const t = Math.max(when, ctx.currentTime);
    src.start(t);
    src.onended = () => { src.disconnect(); g.disconnect(); };
  }

  pluckString(tuning: Tuning, string: number, fret: number, vel: number, mute = false) {
    if (fret < 0) return;
    this.pluck(fretFreq(tuning, string, fret), this.time, vel, mute);
  }

  /** Strums a whole chord shape (frets for 6 strings, -1 = skipped). */
  strum(tuning: Tuning, frets: number[], when: number, vel: number, dir: "down" | "up", mute = false) {
    const order = dir === "down" ? [0, 1, 2, 3, 4, 5] : [5, 4, 3, 2, 1, 0];
    order.forEach((s, k) => {
      const f = frets[s];
      if (f < 0) return;
      this.pluck(fretFreq(tuning, s, f), when + k * 0.006, vel, mute);
    });
  }

  private kick(t: number, vel: number) {
    const ctx = this.ctx!;
    const o = ctx.createOscillator();
    const g = ctx.createGain();
    o.type = "sine";
    o.frequency.setValueAtTime(150, t);
    o.frequency.exponentialRampToValueAtTime(45, t + 0.12);
    g.gain.setValueAtTime(vel, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.4);
    o.connect(g).connect(this.drumBus);
    o.start(t);
    o.stop(t + 0.45);
  }

  private snare(t: number, vel: number) {
    const ctx = this.ctx!;
    const s = ctx.createBufferSource();
    s.buffer = this.noise;
    const bp = ctx.createBiquadFilter();
    bp.type = "bandpass";
    bp.frequency.value = 1900;
    bp.Q.value = 0.9;
    const g = ctx.createGain();
    g.gain.setValueAtTime(vel * 0.7, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.2);
    s.connect(bp).connect(g).connect(this.drumBus);
    s.start(t, Math.random() * 0.5);
    s.stop(t + 0.25);
  }

  private hat(t: number, vel: number) {
    const ctx = this.ctx!;
    const s = ctx.createBufferSource();
    s.buffer = this.noise;
    const hp = ctx.createBiquadFilter();
    hp.type = "highpass";
    hp.frequency.value = 7000;
    const g = ctx.createGain();
    g.gain.setValueAtTime(vel * 0.25, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.05);
    s.connect(hp).connect(g).connect(this.drumBus);
    s.start(t, Math.random() * 0.5);
    s.stop(t + 0.06);
  }

  /** Plays a looping bar-based sequence: drums + (optional) auto-strummed chords. */
  startSequence(cfg: SequenceConfig) {
    if (!this.ctx) return;
    this.stopSequence();
    const ctx = this.ctx;
    const stepDur = 60 / cfg.bpm / 4; // sixteenth notes
    const barsN = cfg.bars.length;
    let step = 0;
    let nextTime = ctx.currentTime + 0.12;
    const ui: { time: number; bar: number }[] = [];

    const tick = () => {
      while (nextTime < ctx.currentTime + 0.15) {
        const sIn = step % 16;
        const bar = Math.floor(step / 16) % barsN;
        if (sIn === 0) ui.push({ time: nextTime, bar });

        if (cfg.drums) {
          if (KICKS[cfg.kick].includes(sIn)) this.kick(nextTime, 1);
          if (SNARE_STEPS.includes(sIn)) this.snare(nextTime, 1);
          if (sIn % 2 === 0) this.hat(nextTime, sIn % 4 === 0 ? 1 : 0.6);
        }

        if (cfg.autoStrum && sIn % 2 === 0) {
          const e = sIn / 2;
          const p = PATTERNS[cfg.pattern][e];
          const frets = cfg.bars[bar].frets;
          if (p && frets) {
            this.strum(
              cfg.tuning, frets, nextTime,
              p === 1 ? 0.75 : 0.55,
              p === 1 ? "down" : "up",
              cfg.pattern === "chug" && e % 2 === 1, // palm-mute the off-beats
            );
          }
        }
        nextTime += stepDur;
        step++;
      }
      while (ui.length && ui[0].time <= ctx.currentTime + 0.01) {
        const e = ui.shift()!;
        cfg.onBar?.(e.bar);
      }
    };

    tick();
    this.seqTimer = setInterval(tick, 25);
  }

  stopSequence() {
    if (this.seqTimer !== null) clearInterval(this.seqTimer);
    this.seqTimer = null;
  }
}
