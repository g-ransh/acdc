import { useCallback, useEffect, useState } from "react";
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
  PRESET_LIST, guitarEngine,
  type AudioEngineState, type PresetId, type Stroke,
} from "./lib/audio";
import type { Handedness, Side } from "./lib/gestures";
import { TUNINGS, type ConfirmedChord, type TuningId } from "./lib/music";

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

export default function App() {
  const [audioState, setAudioState] = useState<AudioEngineState>(() => guitarEngine.getState());
  const [cameraOn, setCameraOn] = useState(false);
  const [cameraBusy, setCameraBusy] = useState(false);
  const [unlocking, setUnlocking] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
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
    window.addEventListener("storage", onStorage);
    return () => {
      unsub();
      window.removeEventListener("storage", onStorage);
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

  // Song mode chord matcher hook (ready for Prompt 7 integration)
  const onSongChordMatch = useCallback((_chord: ConfirmedChord | null) => {}, []);
  const onRoles = useCallback((_fret: Side | null, _strum: Side | null) => {}, []);
  const onStrum = useCallback((_chordName: string | null, _stroke: Stroke, _intensity: number) => {}, []);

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
    // Audition an E-style voicing (power chord on Metal/Drop tunings)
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

  const showChordHud = cameraOn || confirmedChord !== null;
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
                : confirmedChord?.isBarreChord
                  ? `Barre · Fret ${confirmedChord.barreFret}`
                  : confirmedChord
                    ? confirmedChord.fretPosition > 0
                      ? `Fret ${confirmedChord.fretPosition}`
                      : "Open pos"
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
                {Math.round(confirmedChord.confidence * 100)}%
                {activeNotesLabel ? ` · ${activeNotesLabel}` : ""}
              </span>
            )}
          </div>
        )}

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

        <div className="camera-controls">
          <button
            type="button"
            className={`control-pill settings-pill${showSettings ? " is-selected" : ""}`}
            onClick={() => {
              setDebugMode(isDebugEnabled());
              setPalmOffsetRatio(loadSavedNumber(PALM_OFFSET_STORAGE_KEY, DEFAULT_PALM_OFFSET_RATIO, 0, 1));
              setNeckPerpOffset(loadSavedNumber(NECK_PERP_STORAGE_KEY, DEFAULT_NECK_PERP_OFFSET, -3, 3));
              setShowSettings((shown) => !shown);
            }}
            aria-expanded={showSettings}
            aria-controls="camera-settings"
          >
            <SettingsIcon />
            Settings
          </button>
          <button
            type="button"
            className={`control-pill camera-pill${cameraOn ? " is-live" : ""}`}
            onClick={cameraOn ? stopCamera : startCamera}
            disabled={cameraBusy || (!cameraOn && !canStart)}
            aria-label={cameraOn ? "Stop camera" : "Start camera"}
          >
            <span className="control-status-dot" />
            {cameraBusy
              ? "Starting"
              : cameraOn
                ? "Stop camera"
                : !canStart
                  ? "Loading…"
                  : "Start camera"}
          </button>
        </div>

        {showSettings && (
          <section id="camera-settings" className="settings-panel" aria-label="Camera settings">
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

            <label className="setting-row">
              <div>
                <span className="setting-label">Tuning</span>
                <span className="calibration-state">{activeTuning.shortNotes}</span>
              </div>
              <select
                value={audioState.tuningId}
                onChange={(event) => handleTuning(event.target.value as TuningId)}
                aria-label="Guitar tuning"
              >
                {TUNINGS.map((t) => (
                  <option key={t.id} value={t.id}>
                    {t.label}
                  </option>
                ))}
              </select>
            </label>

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
                  onClick={handleTestStrum}
                  disabled={!audioState.samplerReady}
                >
                  Strum
                </button>
                <button
                  type="button"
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
              <button type="button" onClick={handleFlipHands}>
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

                <label className="setting-range setting-range-compact">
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

                <label className="setting-range setting-range-compact">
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

            <p className="settings-footer">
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

function SettingsIcon() {
  return (
    <svg viewBox="0 0 20 20" aria-hidden="true">
      <path d="M10 3.25v1.5m0 10.5v1.5m6.75-6.75h-1.5m-10.5 0h-1.5m11.03-4.78-1.06 1.06m-7.44 7.44-1.06 1.06m9.56 0-1.06-1.06m-7.44-7.44L4.72 5.22" />
      <circle cx="10" cy="10" r="3.15" />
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
