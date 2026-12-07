import { useCallback, useEffect, useRef, useState } from "react";
import GuitarStage, {
  DEBUG_STORAGE_KEY,
  DEFAULT_NECK_PERP_OFFSET,
  DEFAULT_PALM_OFFSET_RATIO,
  HANDEDNESS_STORAGE_KEY,
  NECK_PERP_STORAGE_KEY,
  PALM_OFFSET_STORAGE_KEY,
  type NeckState,
  type PreviewChord,
} from "./components/GuitarStage";
import {
  DEFAULT_METAL_RIG,
  PRESET_LIST, guitarEngine,
  type AudioEngineState, type MetalRigSettings, type PresetId, type Stroke,
} from "./lib/audio";
import type { Handedness, Side } from "./lib/gestures";
import { TUNINGS, type ConfirmedChord, type TuningId } from "./lib/music";
import {
  searchGuitarSongs,
  type ElectricGuitarSong,
} from "./lib/song";

function loadSavedHandedness(): Handedness | null {
  try {
    const raw = localStorage.getItem(HANDEDNESS_STORAGE_KEY);
    if (raw === "right" || raw === "left") return raw;
  } catch {
    // Ignore storage access restrictions
  }
  return null;
}

function saveHandedness(h: Handedness): void {
  try {
    localStorage.setItem(HANDEDNESS_STORAGE_KEY, h);
  } catch {
    // Ignore storage access restrictions
  }
}

function loadSavedNumber(key: string, fallback: number, min: number, max: number): number {
  try {
    const raw = localStorage.getItem(key);
    if (raw !== null && raw.trim() !== "") {
      const parsed = parseFloat(raw);
      if (!isNaN(parsed) && isFinite(parsed)) {
        return Math.min(max, Math.max(min, parsed));
      }
    }
  } catch {
    // Ignore storage access restrictions
  }
  return fallback;
}

function saveNumber(key: string, value: number): void {
  try {
    localStorage.setItem(key, value.toString());
  } catch {
    // Ignore storage access restrictions
  }
}

function isDebugEnabled(): boolean {
  try {
    return localStorage.getItem(DEBUG_STORAGE_KEY) === "true";
  } catch {
    return false;
  }
}

type GuideTab = "hands" | "mouse" | "gestures";

function InstructionsGlassSheet({ onClose }: { onClose: () => void }) {
  const [tab, setTab] = useState<GuideTab>("hands");

  return (
    <section
      id="camera-instructions"
      className="glass-popover-sheet"
      aria-label="Playing instructions"
    >
      <div className="settings-heading">
        <h1>Playing Guide</h1>
        <button
          type="button"
          className="settings-close"
          onClick={onClose}
          aria-label="Close instructions"
        >
          <CloseIcon />
        </button>
      </div>

      <p className="font-ny-medium mb-3 text-[13px] leading-relaxed text-white/80">
        Perform on a full-scale 3D electric rig using live camera tracking, song free-strum mode, or mouse and keyboard controls.
      </p>

      <div className="preset-group mb-3.5" role="tablist" aria-label="Instruction mode">
        <button
          type="button"
          role="tab"
          aria-selected={tab === "hands"}
          className={`preset-btn${tab === "hands" ? " is-active" : ""}`}
          onClick={() => setTab("hands")}
        >
          Two Hands
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === "mouse"}
          className={`preset-btn${tab === "mouse" ? " is-active" : ""}`}
          onClick={() => setTab("mouse")}
        >
          Mouse &amp; 1–8
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === "gestures"}
          className={`preset-btn${tab === "gestures" ? " is-active" : ""}`}
          onClick={() => setTab("gestures")}
        >
          Song &amp; Mute
        </button>
      </div>

      {tab === "hands" && (
        <div className="space-y-2.5 text-[12px] leading-relaxed text-white/85">
          <div className="rounded-2xl border border-white/15 bg-white/6 p-3">
            <div className="font-ny-medium text-[13.5px] text-white">1. Hold Playing Posture (3s Lock)</div>
            <p className="mt-1 text-[11.5px] text-white/65">
              Tap the camera icon and hold both hands at playing width for 3 seconds to lock the 3D guitar scale to your body.
            </p>
          </div>
          <div className="rounded-2xl border border-white/15 bg-white/6 p-3">
            <div className="font-ny-medium text-[13.5px] text-white">2. Slide Fret Hand Along Neck</div>
            <p className="mt-1 text-[11.5px] text-white/65">
              Move your fretting hand horizontally across fret zones to shift moveable power chords (E5, F5, G5, A5, C5, D5) and open chords.
            </p>
          </div>
          <div className="rounded-2xl border border-white/15 bg-white/6 p-3">
            <div className="font-ny-medium text-[13.5px] text-white">3. Sweep Across Strings</div>
            <p className="mt-1 text-[11.5px] text-white/65">
              Sweep your strumming hand vertically or diagonally across the strings—fast wrist flicks and downstrokes trigger immediately.
            </p>
          </div>
        </div>
      )}

      {tab === "mouse" && (
        <div className="space-y-2.5 text-[12px] leading-relaxed text-white/85">
          <div className="rounded-2xl border border-white/15 bg-white/6 p-3">
            <div className="font-ny-medium text-[13.5px] text-white">Click &amp; Drag Across Strings</div>
            <p className="mt-1 text-[11.5px] text-white/65">
              No camera needed—click and drag across any of the 6 3D strings on stage to strum downstrokes or upstrokes immediately.
            </p>
          </div>
          <div className="rounded-2xl border border-white/15 bg-white/6 p-3">
            <div className="font-ny-medium text-[13.5px] text-white">Keys 1–8 Instant Chord Bank</div>
            <p className="mt-1 text-[11.5px] text-white/65">
              Press <span className="font-semibold text-[#2997ff]">1–8</span> on your keyboard (or tap pills on the bottom-left chord card) to switch between E5, G5, A5, D5, C5, Em, Am, and G.
            </p>
          </div>
        </div>
      )}

      {tab === "gestures" && (
        <div className="space-y-2.5 text-[12px] leading-relaxed text-white/85">
          <div className="rounded-2xl border border-white/15 bg-white/6 p-3">
            <div className="font-ny-medium text-[13.5px] text-white">Free-Strum Song Search</div>
            <p className="mt-1 text-[11.5px] text-white/65">
              Pick any song from the top search bar—every strum advances one note or chord of that riff regardless of fretting shape.
            </p>
          </div>
          <div className="rounded-2xl border border-white/15 bg-white/6 p-3">
            <div className="font-ny-medium text-[13.5px] text-white">Flat Palm Mute &amp; Closed Fist Choke</div>
            <p className="mt-1 text-[11.5px] text-white/65">
              Rest a flat hand near the bridge for tight 125 Hz chugs, or close into a fist to choke all strings to dead silence.
            </p>
          </div>
        </div>
      )}
    </section>
  );
}

function MetalPedalboardStrip({ rig }: { rig: MetalRigSettings }) {
  const [collapsed, setCollapsed] = useState(false);

  const updateField = <K extends keyof MetalRigSettings>(key: K, value: number) => {
    guitarEngine.setRig({ [key]: value });
  };

  return (
    <div className="liquid-glass pointer-events-auto rounded-2xl px-4 py-2.5 text-white">
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <span className="h-2 w-2 rounded-full bg-[#2997ff] shadow-[0_0_8px_rgba(41,151,255,0.85)]" />
          <span className="font-ny-medium text-[13px] text-white/95">
            Metal Amp &amp; Pedalboard
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => guitarEngine.setRig({ ...DEFAULT_METAL_RIG })}
            className="glass-pill-btn py-1! px-2.5! text-[10.5px]!"
          >
            Reset
          </button>
          <button
            type="button"
            onClick={() => setCollapsed((c) => !c)}
            className="glass-pill-btn py-1! px-2.5! text-[10.5px]!"
          >
            {collapsed ? "Expand" : "Hide"}
          </button>
        </div>
      </div>

      {!collapsed && (
        <div className="mt-2.5 grid grid-cols-2 gap-x-4 gap-y-2 sm:grid-cols-3 lg:grid-cols-6">
          <label className="flex flex-col gap-1">
            <div className="flex justify-between text-[10.5px] font-normal text-white/65">
              <span>Gain</span>
              <span className="font-mono text-[#2997ff]">{Math.round(rig.gain * 100)}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={rig.gain}
              onChange={(e) => updateField("gain", parseFloat(e.target.value))}
              className="h-1.5 w-full cursor-pointer accent-[#0066cc]"
            />
          </label>

          <label className="flex flex-col gap-1">
            <div className="flex justify-between text-[10.5px] font-normal text-white/65">
              <span>Tightness</span>
              <span className="font-mono text-[#2997ff]">{Math.round(rig.tightnessHz)} Hz</span>
            </div>
            <input
              type="range"
              min={60}
              max={260}
              step={2}
              value={rig.tightnessHz}
              onChange={(e) => updateField("tightnessHz", parseFloat(e.target.value))}
              className="h-1.5 w-full cursor-pointer accent-[#0066cc]"
            />
          </label>

          <label className="flex flex-col gap-1">
            <div className="flex justify-between text-[10.5px] font-normal text-white/65">
              <span>Mid Scoop</span>
              <span className="font-mono text-[#2997ff]">
                {rig.midScoopDb > 0 ? `+${rig.midScoopDb.toFixed(1)}` : rig.midScoopDb.toFixed(1)} dB
              </span>
            </div>
            <input
              type="range"
              min={-12}
              max={6}
              step={0.5}
              value={rig.midScoopDb}
              onChange={(e) => updateField("midScoopDb", parseFloat(e.target.value))}
              className="h-1.5 w-full cursor-pointer accent-[#0066cc]"
            />
          </label>

          <label className="flex flex-col gap-1">
            <div className="flex justify-between text-[10.5px] font-normal text-white/65">
              <span>Presence</span>
              <span className="font-mono text-[#2997ff]">
                {rig.presenceDb > 0 ? `+${rig.presenceDb.toFixed(1)}` : rig.presenceDb.toFixed(1)} dB
              </span>
            </div>
            <input
              type="range"
              min={-6}
              max={10}
              step={0.5}
              value={rig.presenceDb}
              onChange={(e) => updateField("presenceDb", parseFloat(e.target.value))}
              className="h-1.5 w-full cursor-pointer accent-[#0066cc]"
            />
          </label>

          <label className="flex flex-col gap-1">
            <div className="flex justify-between text-[10.5px] font-normal text-white/65">
              <span>Gate Thresh</span>
              <span className="font-mono text-emerald-300">{Math.round(rig.gateThreshold * 100)}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={rig.gateThreshold}
              onChange={(e) => updateField("gateThreshold", parseFloat(e.target.value))}
              className="h-1.5 w-full cursor-pointer accent-emerald-400"
            />
          </label>

          <label className="flex flex-col gap-1">
            <div className="flex justify-between text-[10.5px] font-normal text-white/65">
              <span>Gate Hold</span>
              <span className="font-mono text-emerald-300">{Math.round(rig.gateHoldMs)} ms</span>
            </div>
            <input
              type="range"
              min={20}
              max={250}
              step={5}
              value={rig.gateHoldMs}
              onChange={(e) => updateField("gateHoldMs", parseFloat(e.target.value))}
              className="h-1.5 w-full cursor-pointer accent-emerald-400"
            />
          </label>
        </div>
      )}
    </div>
  );
}

export default function App() {
  const [audioState, setAudioState] = useState<AudioEngineState>(() => guitarEngine.getState());
  const [cameraOn, setCameraOn] = useState(false);
  const [cameraBusy, setCameraBusy] = useState(false);
  const [unlocking, setUnlocking] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [showInstructions, setShowInstructions] = useState(false);
  const [tuningMenuOpen, setTuningMenuOpen] = useState(false);
  const [swapHands, setSwapHands] = useState(false);
  const [showSkeleton, setShowSkeleton] = useState(false);
  const [debugMode, setDebugMode] = useState<boolean>(isDebugEnabled);
  const [palmOffsetRatio, setPalmOffsetRatio] = useState<number>(() =>
    loadSavedNumber(PALM_OFFSET_STORAGE_KEY, DEFAULT_PALM_OFFSET_RATIO, 0, 1),
  );
  const [neckPerpOffset, setNeckPerpOffset] = useState<number>(() =>
    loadSavedNumber(NECK_PERP_STORAGE_KEY, DEFAULT_NECK_PERP_OFFSET, -3, 3),
  );
  const [handedness, setHandedness] = useState<Handedness | null>(loadSavedHandedness);
  const [confirmedChord, setConfirmedChord] = useState<ConfirmedChord | null>(null);
  const [specialGesture, setSpecialGesture] = useState<"mute" | null>(null);
  const [recalibrate, setRecalibrate] = useState(0);
  const [neck, setNeck] = useState<NeckState>({
    spacing: null,
    length: 0,
    scale: 0.86,
    locked: false,
    calibrating: false,
  });
  const [previewChord, setPreviewChord] = useState<PreviewChord>(null);

  const [songQuery, setSongQuery] = useState("");
  const [songDropdownOpen, setSongDropdownOpen] = useState(false);
  const [selectedSong, setSelectedSong] = useState<ElectricGuitarSong | null>(null);
  const [songProgress, setSongProgress] = useState<{ step: number; total: number; label: string } | null>(null);

  const tuningDropdownRef = useRef<HTMLDivElement>(null);
  const songSearchRef = useRef<HTMLDivElement>(null);

  const filteredSongs = searchGuitarSongs(songQuery);

  useEffect(() => {
    const unsub = guitarEngine.subscribe(setAudioState);
    guitarEngine.init();
    const onStorage = (ev: StorageEvent) => {
      if (ev.key === null || ev.key === DEBUG_STORAGE_KEY) setDebugMode(isDebugEnabled());
      if (ev.key === PALM_OFFSET_STORAGE_KEY) {
        setPalmOffsetRatio(loadSavedNumber(PALM_OFFSET_STORAGE_KEY, DEFAULT_PALM_OFFSET_RATIO, 0, 1));
      }
      if (ev.key === NECK_PERP_STORAGE_KEY) {
        setNeckPerpOffset(loadSavedNumber(NECK_PERP_STORAGE_KEY, DEFAULT_NECK_PERP_OFFSET, -3, 3));
      }
    };
    const onDocClick = (ev: MouseEvent) => {
      if (tuningDropdownRef.current && !tuningDropdownRef.current.contains(ev.target as Node)) {
        setTuningMenuOpen(false);
      }
      if (songSearchRef.current && !songSearchRef.current.contains(ev.target as Node)) {
        setSongDropdownOpen(false);
      }
    };
    window.addEventListener("storage", onStorage);
    document.addEventListener("mousedown", onDocClick);
    return () => {
      unsub();
      window.removeEventListener("storage", onStorage);
      document.removeEventListener("mousedown", onDocClick);
    };
  }, []);

  const handlePalmOffsetChange = (value: number) => {
    const next = Math.min(1, Math.max(0, value));
    setPalmOffsetRatio(next);
    saveNumber(PALM_OFFSET_STORAGE_KEY, next);
  };

  const handleNeckPerpChange = (value: number) => {
    const next = Math.min(3, Math.max(-3, value));
    setNeckPerpOffset(next);
    saveNumber(NECK_PERP_STORAGE_KEY, next);
  };

  const handleResetAnchorOffsets = () => {
    handlePalmOffsetChange(DEFAULT_PALM_OFFSET_RATIO);
    handleNeckPerpChange(DEFAULT_NECK_PERP_OFFSET);
  };

  const onChord = useCallback((chord: ConfirmedChord | null, special?: "mute" | null) => {
    setConfirmedChord(chord);
    setSpecialGesture(special ?? null);
  }, []);

  const onHandedness = useCallback((next: Handedness) => {
    saveHandedness(next);
    setHandedness(next);
  }, []);

  const onSongChordMatch = useCallback((_chord: ConfirmedChord | null) => {}, []);
  const onRoles = useCallback((_fret: Side | null, _strum: Side | null) => {}, []);
  const onStrum = useCallback((_chordName: string | null, _stroke: Stroke, _intensity: number) => {}, []);
  const onSongProgress = useCallback((step: number, total: number, label: string) => {
    setSongProgress({ step, total, label });
  }, []);

  const handleSelectSong = (song: ElectricGuitarSong) => {
    void guitarEngine.unlock();
    guitarEngine.setPreset(song.recommendedPreset);
    guitarEngine.setTuning(song.recommendedTuning);
    setSelectedSong(song);
    setSongQuery("");
    setSongDropdownOpen(false);
  };

  const handleClearSong = () => {
    setSelectedSong(null);
    setSongProgress(null);
    setConfirmedChord(null);
  };

  const handleFlipHands = () => {
    const next: Handedness = (handedness ?? "right") === "right" ? "left" : "right";
    saveHandedness(next);
    setHandedness(next);
  };

  const enableSound = async () => {
    setUnlocking(true);
    await guitarEngine.unlock();
    setUnlocking(false);
  };

  const startCamera = async () => {
    setCameraBusy(true);
    await guitarEngine.unlock();
    setCameraOn(true);
    setCameraBusy(false);
  };

  const stopCamera = () => {
    guitarEngine.stopAll();
    setConfirmedChord(null);
    setSpecialGesture(null);
    setCameraOn(false);
    setCameraBusy(false);
  };

  const handlePreset = (presetId: PresetId) => {
    void guitarEngine.unlock();
    guitarEngine.setPreset(presetId);
  };

  const handleTuning = (tuningId: TuningId) => {
    void guitarEngine.unlock();
    guitarEngine.setTuning(tuningId);
    setTuningMenuOpen(false);
  };

  const handleRecalibrate = async () => {
    setShowSettings(false);
    setRecalibrate((value) => value + 1);
    if (!cameraOn && canStart) {
      await startCamera();
    }
  };

  const handleTestStrum = async () => {
    await guitarEngine.unlock();
    const isHeavy = audioState.presetId === "metal";
    const isDrop = audioState.tuningId === "dropD" || audioState.tuningId === "dropC";
    const frets = isDrop && isHeavy
      ? [2, 2, 2, -1, -1, -1]
      : isHeavy
        ? [0, 2, 2, -1, -1, -1]
        : [0, 2, 2, 1, 0, 0];
    const label = isDrop && isHeavy
      ? (audioState.tuningId === "dropC" ? "D5" : "E5")
      : isHeavy
        ? "E5"
        : "E";
    setPreviewChord({ label, frets, untilMs: performance.now() + 2200 });
    guitarEngine.strumChord(frets, 0.85, "down");
  };

  const canStart = audioState.samplerReady || audioState.loadError !== null;
  const activeTuning = TUNINGS.find((t) => t.id === audioState.tuningId) ?? TUNINGS[0];

  const handednessCaption =
    handedness === "right"
      ? "Right-handed · L fret / R strum"
      : handedness === "left"
        ? "Left-handed · R fret / L strum"
        : "Auto-detect on first chord";

  const showChordHud = cameraOn || confirmedChord !== null || selectedSong !== null;
  const activeNotesLabel = confirmedChord
    ? confirmedChord.strings
        .filter((s) => !s.muted && s.note)
        .map((s) => s.note)
        .join(" ")
    : "";

  return (
    <main className="studio-shell">
      <div className="camera-frame">
        <GuitarStage
          engine={guitarEngine}
          active={cameraOn}
          swapHands={swapHands}
          showSkeleton={showSkeleton}
          palmOffsetRatio={palmOffsetRatio}
          neckPerpOffset={neckPerpOffset}
          handedness={handedness}
          onHandedness={onHandedness}
          previewChord={previewChord}
          selectedSong={selectedSong}
          onSongProgress={onSongProgress}
          recalibrate={recalibrate}
          onChord={onChord}
          onSongChordMatch={onSongChordMatch}
          onRoles={onRoles}
          onStrum={onStrum}
          onNeck={setNeck}
        />

        {showChordHud && (
          <div className="chord-hud" role="status" aria-live="polite" aria-label="Active chord">
            <span className="chord-hud-label">
              {specialGesture === "mute"
                ? "Gesture"
                : selectedSong
                  ? "Song Riff"
                  : confirmedChord?.isBarreChord
                    ? `Barre · Fret ${confirmedChord.barreFret}`
                    : confirmedChord
                      ? confirmedChord.fretPosition > 0
                        ? `Fret ${confirmedChord.fretPosition}`
                        : "Open Position"
                      : "Chord"}
            </span>
            <span
              className={`chord-hud-name${
                specialGesture === "mute"
                  ? " is-muted"
                  : confirmedChord
                    ? " is-active"
                    : ""
              }`}
            >
              {specialGesture === "mute"
                ? "Mute"
                : confirmedChord
                  ? confirmedChord.name
                  : "—"}
            </span>
            {confirmedChord && (
              <span className="chord-hud-meta">
                {selectedSong && songProgress
                  ? `Step ${songProgress.step}/${songProgress.total}`
                  : `${Math.round(confirmedChord.confidence * 100)}%`}
                {activeNotesLabel ? ` · ${activeNotesLabel}` : ""}
              </span>
            )}
          </div>
        )}

        {/* Top-Center Apple Liquid Glass Song Search Pill */}
        <div
          ref={songSearchRef}
          className="pointer-events-auto absolute top-4 left-1/2 z-20 w-[min(360px,calc(100vw-340px))] -translate-x-1/2"
        >
          {selectedSong ? (
            <div className="liquid-glass flex h-11 items-center justify-between gap-2 rounded-full px-4">
              <div className="min-w-0">
                <div className="font-ny-medium truncate text-[13px] text-white">
                  {selectedSong.title}
                  <span className="ml-1.5 font-sans text-[11px] font-normal text-white/55">
                    · {selectedSong.artist}
                  </span>
                </div>
                {songProgress && (
                  <div className="truncate text-[10px] text-[#2997ff] tabular-nums">
                    Step {songProgress.step}/{songProgress.total} · Next: {songProgress.label}
                  </div>
                )}
              </div>
              <button
                type="button"
                onClick={handleClearSong}
                className="glass-pill-btn shrink-0 py-1! px-2.5! text-[10.5px]!"
              >
                Exit
              </button>
            </div>
          ) : (
            <div className="relative">
              <div className="liquid-glass flex h-11 items-center gap-2.5 rounded-full px-4">
                <svg
                  viewBox="0 0 18 18"
                  className="h-3.5 w-3.5 shrink-0 text-white/55"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.75"
                  strokeLinecap="round"
                >
                  <circle cx="8" cy="8" r="5.25" />
                  <path d="m12 12 3.5 3.5" />
                </svg>
                <input
                  type="text"
                  value={songQuery}
                  onFocus={() => setSongDropdownOpen(true)}
                  onChange={(e) => {
                    setSongQuery(e.target.value);
                    setSongDropdownOpen(true);
                  }}
                  placeholder="Search electric guitar songs & riffs…"
                  aria-label="Search electric guitar songs"
                  className="w-full bg-transparent text-[13px] text-white placeholder-white/45 focus:outline-none"
                />
                {songQuery && (
                  <button
                    type="button"
                    onClick={() => setSongQuery("")}
                    className="text-[11px] text-white/55 hover:text-white"
                  >
                    Clear
                  </button>
                )}
              </div>

              {songDropdownOpen && (
                <div className="liquid-glass-elevated mt-2 max-h-72 overflow-y-auto rounded-2xl p-1.5">
                  {filteredSongs.length === 0 ? (
                    <div className="px-3 py-3 text-center text-[12px] text-white/55">
                      No matching riffs found
                    </div>
                  ) : (
                    filteredSongs.map((song) => (
                      <button
                        key={song.id}
                        type="button"
                        onClick={() => handleSelectSong(song)}
                        className="flex w-full items-center justify-between gap-3 rounded-xl px-3 py-2 text-left transition hover:bg-white/10"
                      >
                        <div className="min-w-0">
                          <div className="font-ny-medium truncate text-[13px] text-white">
                            {song.title}
                          </div>
                          <div className="truncate text-[11px] text-white/55">
                            {song.artist} · {song.genre}
                          </div>
                        </div>
                        <span className="shrink-0 rounded-full bg-[#0066cc]/35 px-2.5 py-0.5 text-[10px] font-semibold text-[#2997ff]">
                          {song.recommendedPreset}
                        </span>
                      </button>
                    ))
                  )}
                </div>
              )}
            </div>
          )}
        </div>

        {!audioState.audioUnlocked && (
          <div className="sound-unlock-overlay">
            <button
              type="button"
              className="sound-unlock-pill"
              onClick={enableSound}
              disabled={unlocking}
            >
              <SpeakerIcon />
              <span>{unlocking ? "Enabling sound…" : "Tap to Enable Sound"}</span>
            </button>
          </div>
        )}

        {/* Top-Right 3 Interactive Circular Liquid Glass Icon Buttons (44 × 44px) */}
        <div className="camera-controls">
          <button
            type="button"
            className={`glass-icon-btn${showInstructions ? " is-selected" : ""}`}
            onClick={() => {
              setShowSettings(false);
              setShowInstructions((shown) => !shown);
            }}
            aria-expanded={showInstructions}
            aria-controls="camera-instructions"
            aria-label="Playing instructions"
            title="Playing instructions"
          >
            <InstructionsIcon />
          </button>

          <button
            type="button"
            className={`glass-icon-btn${showSettings ? " is-selected" : ""}`}
            onClick={() => {
              setDebugMode(isDebugEnabled());
              setPalmOffsetRatio(loadSavedNumber(PALM_OFFSET_STORAGE_KEY, DEFAULT_PALM_OFFSET_RATIO, 0, 1));
              setNeckPerpOffset(loadSavedNumber(NECK_PERP_STORAGE_KEY, DEFAULT_NECK_PERP_OFFSET, -3, 3));
              setShowInstructions(false);
              setShowSettings((shown) => !shown);
            }}
            aria-expanded={showSettings}
            aria-controls="camera-settings"
            aria-label="Settings"
            title="Settings"
          >
            <SettingsIcon />
          </button>

          <button
            type="button"
            className={`glass-icon-btn ${cameraOn ? "is-live" : "is-camera-primary"}`}
            onClick={cameraOn ? stopCamera : startCamera}
            disabled={cameraBusy || (!cameraOn && !canStart)}
            aria-label={cameraOn ? "Stop camera" : "Start camera"}
            title={cameraOn ? "Stop camera" : "Start camera"}
          >
            {cameraOn && <span className="glass-icon-dot" />}
            {cameraOn ? <CameraOffIcon /> : <CameraIcon />}
          </button>
        </div>

        <div className="pointer-events-none absolute inset-x-4 bottom-4 z-20 flex justify-end">
          <div className="w-full max-w-4xl">
            <MetalPedalboardStrip rig={audioState.rig} />
          </div>
        </div>

        {showInstructions && (
          <InstructionsGlassSheet onClose={() => setShowInstructions(false)} />
        )}

        {showSettings && (
          <section id="camera-settings" className="glass-popover-sheet" aria-label="Camera settings">
            <div className="settings-heading">
              <h1>Settings</h1>
              <button
                type="button"
                className="settings-close"
                onClick={() => setShowSettings(false)}
                aria-label="Close settings"
              >
                <CloseIcon />
              </button>
            </div>

            <div className="setting-block">
              <div className="setting-block-head">
                <span>Tone preset</span>
                <span className="setting-meta">
                  {audioState.palmMuted
                    ? "Palm mute"
                    : audioState.samplerReady
                      ? "Ready"
                      : audioState.loadError
                        ? "Offline"
                        : "Loading…"}
                </span>
              </div>
              <div className="preset-group" role="group" aria-label="Guitar tone preset">
                {PRESET_LIST.map((preset) => (
                  <button
                    key={preset.id}
                    type="button"
                    className={`preset-btn${audioState.presetId === preset.id ? " is-active" : ""}`}
                    onClick={() => handlePreset(preset.id)}
                    aria-pressed={audioState.presetId === preset.id}
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Custom Liquid Glass Tuning Dropdown */}
            <div className="setting-row relative" ref={tuningDropdownRef}>
              <div>
                <span className="setting-label">Tuning</span>
                <span className="calibration-state">{activeTuning.shortNotes}</span>
              </div>

              <div className="relative">
                <button
                  type="button"
                  onClick={() => setTuningMenuOpen((o) => !o)}
                  aria-haspopup="listbox"
                  aria-expanded={tuningMenuOpen}
                  className="glass-pill-btn inline-flex items-center gap-1.5 font-semibold"
                >
                  <span>{activeTuning.label}</span>
                  <ChevronDownIcon />
                </button>

                {tuningMenuOpen && (
                  <div
                    role="listbox"
                    aria-label="Guitar tuning"
                    className="liquid-glass-elevated absolute right-0 z-30 mt-2 w-48 overflow-hidden rounded-2xl p-1.5"
                  >
                    {TUNINGS.map((t) => {
                      const active = t.id === audioState.tuningId;
                      return (
                        <button
                          key={t.id}
                          type="button"
                          role="option"
                          aria-selected={active}
                          onClick={() => handleTuning(t.id)}
                          className={`flex w-full items-center justify-between rounded-xl px-3 py-2 text-left text-[11.5px] transition ${
                            active
                              ? "bg-[#0066cc] font-semibold text-white"
                              : "text-white/85 hover:bg-white/10"
                          }`}
                        >
                          <span>{t.label}</span>
                          <span className="font-mono text-[9.5px] opacity-70">{t.shortNotes}</span>
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>

            <div className="calibration-row">
              <div>
                <span className="setting-label">Sound check</span>
                <span className="calibration-state">
                  {audioState.audioUnlocked ? "Audio active" : "Tap to unlock audio"}
                </span>
              </div>
              <div className="inline-actions">
                <button
                  type="button"
                  className="glass-pill-btn"
                  onClick={handleTestStrum}
                  disabled={!audioState.samplerReady}
                >
                  Strum
                </button>
                <button
                  type="button"
                  className="glass-pill-btn"
                  onClick={() => {
                    setPreviewChord(null);
                    guitarEngine.immediateMute();
                  }}
                  disabled={!audioState.samplerReady}
                >
                  Mute
                </button>
              </div>
            </div>

            <div className="calibration-row">
              <div>
                <span className="setting-label">Handedness</span>
                <span className="calibration-state">{handednessCaption}</span>
              </div>
              <button type="button" className="glass-pill-btn" onClick={handleFlipHands}>
                Flip Hands
              </button>
            </div>

            <label className="setting-row setting-checkbox">
              <span>Swap camera hand labels</span>
              <input type="checkbox" checked={swapHands} onChange={(event) => setSwapHands(event.target.checked)} />
            </label>
            <label className="setting-row setting-checkbox">
              <span>Show hand landmarks</span>
              <input type="checkbox" checked={showSkeleton} onChange={(event) => setShowSkeleton(event.target.checked)} />
            </label>

            <div className="setting-block">
              <div className="setting-block-head">
                <span>Guitar size</span>
                <span className="setting-meta">
                  {neck.calibrating
                    ? "Calibrating…"
                    : neck.locked
                      ? `Locked · ${neck.scale.toFixed(2)}×`
                      : "Not calibrated"}
                </span>
              </div>
              <button
                type="button"
                className="recalibrate-btn"
                onClick={handleRecalibrate}
                disabled={(!cameraOn && !canStart) || cameraBusy}
              >
                ↺ Recalibrate Guitar Size
              </button>
            </div>

            {debugMode && (
              <div className="setting-block" aria-label="Debug anchor calibration">
                <div className="setting-block-head">
                  <span>Anchor debug</span>
                  <button
                    type="button"
                    className="debug-reset-link"
                    onClick={handleResetAnchorOffsets}
                  >
                    Reset defaults
                  </button>
                </div>

                <label className="setting-range-compact">
                  <span>
                    <span>palmOffsetRatio</span>
                    <output>{palmOffsetRatio.toFixed(2)}</output>
                  </span>
                  <input
                    type="range"
                    min="0"
                    max="1"
                    step="0.01"
                    value={palmOffsetRatio}
                    onChange={(event) => handlePalmOffsetChange(parseFloat(event.target.value))}
                  />
                </label>

                <label className="setting-range-compact">
                  <span>
                    <span>neckPerpOffset (× sp)</span>
                    <output>{neckPerpOffset >= 0 ? `+${neckPerpOffset.toFixed(2)}` : neckPerpOffset.toFixed(2)}</output>
                  </span>
                  <input
                    type="range"
                    min="-3"
                    max="3"
                    step="0.05"
                    value={neckPerpOffset}
                    onChange={(event) => handleNeckPerpChange(parseFloat(event.target.value))}
                  />
                </label>
              </div>
            )}

            <p className="settings-footer font-ny-medium">
              Slide fret hand along the neck to shift moveable power chords. Flat hand palm-mutes; closed fist mutes.
              {audioState.loadError ? ` (${audioState.loadError})` : ""}
            </p>
          </section>
        )}
      </div>
    </main>
  );
}

function SpeakerIcon() {
  return (
    <svg viewBox="0 0 20 20" aria-hidden="true">
      <path d="M9.5 4.75 5.75 7.75H3.25v4.5h2.5l3.75 3v-10.5Z" />
      <path d="M12.75 7.25a4 4 0 0 1 0 5.5m2.25-7.75a7.2 7.2 0 0 1 0 10" />
    </svg>
  );
}

function InstructionsIcon() {
  return (
    <svg viewBox="0 0 20 20" aria-hidden="true">
      <circle cx="10" cy="10" r="7.25" />
      <path d="M8.1 7.65a2.1 2.1 0 0 1 3.95.95c0 1.35-2.05 1.85-2.05 3.1" />
      <circle cx="10" cy="14.3" r="0.65" fill="currentColor" stroke="none" />
    </svg>
  );
}

function SettingsIcon() {
  return (
    <svg viewBox="0 0 20 20" aria-hidden="true">
      <path d="M10 3.25v1.5m0 10.5v1.5m6.75-6.75h-1.5m-10.5 0h-1.5m11.03-4.78-1.06 1.06m-7.44 7.44-1.06 1.06m9.56 0-1.06-1.06m-7.44-7.44L4.72 5.22" />
      <circle cx="10" cy="10" r="3.15" />
    </svg>
  );
}

function CameraIcon() {
  return (
    <svg viewBox="0 0 20 20" aria-hidden="true">
      <rect x="2.75" y="5.5" width="10.25" height="9" rx="2.2" />
      <path d="m13 8.5 4.25-2.25v7.5L13 11.5" />
    </svg>
  );
}

function CameraOffIcon() {
  return (
    <svg viewBox="0 0 20 20" aria-hidden="true">
      <rect x="2.75" y="5.5" width="10.25" height="9" rx="2.2" />
      <path d="m13 8.5 4.25-2.25v7.5L13 11.5" />
      <path d="M3 3 17 17" />
    </svg>
  );
}

function ChevronDownIcon() {
  return (
    <svg viewBox="0 0 16 16" className="h-3.5 w-3.5" aria-hidden="true">
      <path d="m4 6 4 4 4-4" />
    </svg>
  );
}

function CloseIcon() {
  return (
    <svg viewBox="0 0 18 18" aria-hidden="true">
      <path d="m4 4 10 10M14 4 4 14" />
    </svg>
  );
}