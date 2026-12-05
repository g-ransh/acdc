import { useCallback, useState } from "react";
import GuitarStage, { type FretPref, type NeckState } from "./components/GuitarStage";
import { GuitarEngine } from "./lib/audio";
import type { Side, StrumKind } from "./lib/gestures";

export default function App() {
  const [engine] = useState(() => new GuitarEngine());
  const [cameraOn, setCameraOn] = useState(false);
  const [cameraBusy, setCameraBusy] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [swapHands, setSwapHands] = useState(false);
  const [showSkeleton, setShowSkeleton] = useState(false);
  const [fretPref, setFretPref] = useState<FretPref>("auto");
  const [sensitivity, setSensitivity] = useState(1);
  const [recalibrate, setRecalibrate] = useState(0);
  const [neck, setNeck] = useState<NeckState>({ spacing: null, length: 0, locked: false });

  const onChord = useCallback((_id: string | null, _locked: boolean) => {}, []);
  const onRoles = useCallback((_fret: Side | null, _strum: Side | null, _kind: StrumKind | null) => {}, []);
  const onStrum = useCallback((_id: string) => {}, []);

  const startCamera = async () => {
    setCameraBusy(true);
    try {
      await engine.init();
    } catch {
      // The camera and hand tracker still work when audio is unavailable.
    }
    setCameraOn(true);
    setCameraBusy(false);
  };

  const stopCamera = () => {
    engine.stopSequence();
    setCameraOn(false);
    setCameraBusy(false);
  };

  return (
    <main className="studio-shell">
      <div className="camera-frame">
        <GuitarStage
          engine={engine}
          active={cameraOn}
          sensitivity={sensitivity}
          swapHands={swapHands}
          showSkeleton={showSkeleton}
          manualChord={null}
          fretPref={fretPref}
          recalibrate={recalibrate}
          onChord={onChord}
          onRoles={onRoles}
          onStrum={onStrum}
          onNeck={setNeck}
        />

        <div className="camera-controls">
          <button
            type="button"
            className={`control-pill settings-pill${showSettings ? " is-selected" : ""}`}
            onClick={() => setShowSettings((shown) => !shown)}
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
            disabled={cameraBusy}
            aria-label={cameraOn ? "Stop camera" : "Start camera"}
          >
            <span className="control-status-dot" />
            {cameraBusy ? "Starting" : cameraOn ? "Stop camera" : "Start camera"}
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

            <label className="setting-row">
              <span>Fretting hand</span>
              <select value={fretPref} onChange={(event) => setFretPref(event.target.value as FretPref)}>
                <option value="auto">Auto</option>
                <option value="left">Left</option>
                <option value="right">Right</option>
              </select>
            </label>
            <p className="settings-note">Hand roles change only after the fretting hand is fully relaxed for one second.</p>

            <label className="setting-row setting-checkbox">
              <span>Swap camera hand labels</span>
              <input type="checkbox" checked={swapHands} onChange={(event) => setSwapHands(event.target.checked)} />
            </label>
            <label className="setting-row setting-checkbox">
              <span>Show hand landmarks</span>
              <input type="checkbox" checked={showSkeleton} onChange={(event) => setShowSkeleton(event.target.checked)} />
            </label>

            <label className="setting-range">
              <span><span>Pick / thumb sensitivity</span><output>{Math.round(sensitivity * 100)}%</output></span>
              <input
                type="range"
                min="0.6"
                max="1.8"
                step="0.05"
                value={sensitivity}
                onChange={(event) => setSensitivity(Number(event.target.value))}
              />
            </label>

            <div className="calibration-row">
              <div>
                <span className="setting-label">Neck size</span>
                <span className="calibration-state">
                  {neck.locked ? "Telecaster fitted" : cameraOn ? "Waiting for fret hand" : "Camera is off"}
                </span>
              </div>
              <button type="button" onClick={() => setRecalibrate((value) => value + 1)} disabled={!cameraOn}>
                Reset
              </button>
            </div>

            <p className="settings-footer">Only a pick pinch or thumb pluck, moving across a string on the neck, makes a sound.</p>
          </section>
        )}
      </div>
    </main>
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