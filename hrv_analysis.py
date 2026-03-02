import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks
from scipy.stats import zscore
import warnings
import os
warnings.filterwarnings("ignore")

# ─── 1. DATA LOADING ───────────────────────────────────────────────────────────

def load_physionet_ecg(record_path: str, channel: int = 0):
    """Load ECG/PPG from a PhysioNet WFDB record."""
    import wfdb
    record = wfdb.rdrecord(record_path)
    signal = record.p_signal[:, channel]
    fs = record.fs
    return signal, fs


def generate_synthetic_ecg(duration_sec: int = 300, fs: int = 250, seed: int = 42):
    """
    Simulate a realistic ECG-like signal with realistic HRV.
    Useful for testing without a PhysioNet account.
    """
    np.random.seed(seed)
    t = np.arange(0, duration_sec, 1 / fs)

    # Simulate beat-to-beat intervals with some HRV variability
    base_hr = 65  # bpm
    hrv_std = 0.05  # seconds
    beat_times = []
    current_time = 0.0
    while current_time < duration_sec:
        rr = 60 / base_hr + np.random.normal(0, hrv_std)
        rr = np.clip(rr, 0.5, 1.5)
        current_time += rr
        beat_times.append(current_time)

    # Build synthetic signal: Gaussian pulses at beat locations
    signal = np.zeros(len(t))
    for bt in beat_times:
        idx = int(bt * fs)
        if idx < len(signal):
            window = np.arange(max(0, idx - 30), min(len(signal), idx + 30))
            signal[window] += np.exp(-0.5 * ((window - idx) / 8) ** 2)

    # Add mild noise
    signal += np.random.normal(0, 0.02, len(signal))
    return signal, fs, np.array(beat_times)


# ─── 2. PREPROCESSING ──────────────────────────────────────────────────────────

def bandpass_filter(signal: np.ndarray, fs: float,
                    low: float = 0.5, high: float = 45.0, order: int = 4):
    """Butterworth bandpass filter (0.5–45 Hz typical for ECG)."""
    nyq = fs / 2
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, signal)


def detect_r_peaks(signal: np.ndarray, fs: float):
    """
    Pan-Tompkins inspired R-peak detector.
    Works for both ECG and PPG (with appropriate thresholding).
    """
    filtered = bandpass_filter(signal, fs, low=0.5, high=45.0)
    # Derivative + squaring
    diff = np.diff(filtered)
    squared = diff ** 2
    # Moving window integration (~150 ms)
    win = int(0.15 * fs)
    kernel = np.ones(win) / win
    integrated = np.convolve(squared, kernel, mode="same")

    min_distance = int(0.35 * fs)   # 350 ms minimum RR
    threshold = 0.4 * np.max(integrated)
    peaks, props = find_peaks(integrated, height=threshold, distance=min_distance)
    # Refine to original signal maxima within ±50 ms
    refined = []
    half_win = int(0.05 * fs)
    for p in peaks:
        lo, hi = max(0, p - half_win), min(len(signal) - 1, p + half_win)
        refined.append(lo + np.argmax(signal[lo:hi + 1]))
    return np.array(refined)


def rr_intervals(peaks: np.ndarray, fs: float):
    """Convert R-peak sample indices → RR intervals in milliseconds."""
    return np.diff(peaks) / fs * 1000  # ms


# ─── 3. HRV FEATURE EXTRACTION ─────────────────────────────────────────────────

def compute_time_domain(rr_ms: np.ndarray) -> dict:
    """RMSSD, SDNN, NN50, pNN50."""
    diff_rr = np.diff(rr_ms)
    rmssd = np.sqrt(np.mean(diff_rr ** 2))
    sdnn  = np.std(rr_ms, ddof=1)
    nn50  = np.sum(np.abs(diff_rr) > 50)
    pnn50 = nn50 / len(diff_rr) * 100
    return {"RMSSD": rmssd, "SDNN": sdnn, "NN50": int(nn50), "pNN50": pnn50,
            "MeanRR": np.mean(rr_ms), "MeanHR": 60000 / np.mean(rr_ms)}


def compute_frequency_domain(rr_ms: np.ndarray, fs_interp: float = 4.0) -> dict:
    """
    Frequency domain HRV: LF (0.04–0.15 Hz), HF (0.15–0.4 Hz), LF/HF ratio.
    RR series is resampled to uniform grid before FFT.
    """
    from scipy.interpolate import interp1d
    from scipy.signal import welch

    # Cumulative time axis (in seconds)
    rr_sec = rr_ms / 1000
    t_rr = np.cumsum(rr_sec)
    t_rr = np.insert(t_rr, 0, 0)[:-1]  # start at 0

    # Interpolate to uniform grid
    f_interp = interp1d(t_rr, rr_ms, kind="cubic", fill_value="extrapolate")
    t_uniform = np.arange(t_rr[0], t_rr[-1], 1 / fs_interp)
    rr_uniform = f_interp(t_uniform)

    # Welch PSD
    freqs, psd = welch(rr_uniform, fs=fs_interp, nperseg=min(256, len(rr_uniform) // 2))

    lf_mask = (freqs >= 0.04) & (freqs <= 0.15)
    hf_mask = (freqs >= 0.15) & (freqs <= 0.40)
    lf_power = np.trapz(psd[lf_mask], freqs[lf_mask])
    hf_power = np.trapz(psd[hf_mask], freqs[hf_mask])
    lf_hf    = lf_power / (hf_power + 1e-9)

    return {"LF_power": lf_power, "HF_power": hf_power, "LF_HF_ratio": lf_hf,
            "freqs": freqs, "psd": psd}


def extract_all_features(rr_ms: np.ndarray) -> dict:
    td = compute_time_domain(rr_ms)
    fd = compute_frequency_domain(rr_ms)
    return {**td, **{k: v for k, v in fd.items() if k not in ("freqs", "psd")}}


# ─── 4. TIME-SERIES ANALYSIS ───────────────────────────────────────────────────

def rolling_hr(rr_ms: np.ndarray, window: int = 10) -> pd.Series:
    """Rolling mean HR (bpm) over a window of beats."""
    hr = 60000 / rr_ms
    return pd.Series(hr).rolling(window, center=True).mean()


def autocorrelation(rr_ms: np.ndarray, max_lag: int = 100) -> np.ndarray:
    rr_z = zscore(rr_ms)
    n = len(rr_z)
    acf = np.array([np.corrcoef(rr_z[:n - lag], rr_z[lag:])[0, 1]
                    for lag in range(1, max_lag + 1)])
    return acf


def sliding_window_features(rr_ms: np.ndarray, win_beats: int = 60, step: int = 30):
    """Extract features in sliding windows (for segmented analysis)."""
    rows = []
    for start in range(0, len(rr_ms) - win_beats, step):
        seg = rr_ms[start: start + win_beats]
        feats = extract_all_features(seg)
        rows.append(feats)
    return pd.DataFrame(rows)


# ─── 5a. ARIMA FOR HR TREND ────────────────────────────────────────────────────

def fit_arima(hr_series: np.ndarray, order=(2, 1, 2), forecast_steps: int = 60):
    """Fit ARIMA to HR trend and forecast."""
    from statsmodels.tsa.arima.model import ARIMA
    model = ARIMA(hr_series, order=order)
    result = model.fit()
    forecast = result.forecast(steps=forecast_steps)
    return result, forecast


# ─── 5b. LSTM/GRU FOR NEXT-10s HR PREDICTION ──────────────────────────────────

def build_sequences(series: np.ndarray, lookback: int = 40, horizon: int = 10):
    """Slide a window to create (X, y) pairs for sequence modelling."""
    X, y = [], []
    for i in range(len(series) - lookback - horizon):
        X.append(series[i: i + lookback])
        y.append(series[i + lookback: i + lookback + horizon])
    return np.array(X)[..., np.newaxis], np.array(y)


def build_lstm_model(lookback: int, horizon: int, hidden: int = 64):
    """PyTorch LSTM model."""
    import torch
    import torch.nn as nn

    class LSTMModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(1, hidden, num_layers=2, batch_first=True,
                                dropout=0.2)
            self.fc = nn.Linear(hidden, horizon)

        def forward(self, x):
            out, _ = self.lstm(x)          # (B, T, H)
            return self.fc(out[:, -1, :])  # (B, horizon)

    return LSTMModel()


def build_gru_model(lookback: int, horizon: int, hidden: int = 64):
    """PyTorch GRU model."""
    import torch
    import torch.nn as nn

    class GRUModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(1, hidden, num_layers=2, batch_first=True,
                              dropout=0.2)
            self.fc = nn.Linear(hidden, horizon)

        def forward(self, x):
            out, _ = self.gru(x)
            return self.fc(out[:, -1, :])

    return GRUModel()


def train_model(model, X_train, y_train, epochs=30, lr=1e-3, batch_size=32):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    Xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32)
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    loss_history = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(xb)
        epoch_loss /= len(Xt)
        loss_history.append(epoch_loss)
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{epochs}  Loss={epoch_loss:.4f}")

    return model, loss_history


def evaluate_model(model, X_test, y_test):
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    with torch.no_grad():
        Xt = torch.tensor(X_test, dtype=torch.float32).to(device)
        pred = model(Xt).cpu().numpy()
    mse  = np.mean((pred - y_test) ** 2)
    rmse = np.sqrt(mse)
    mae  = np.mean(np.abs(pred - y_test))
    return {"MSE": mse, "RMSE": rmse, "MAE": mae}, pred


# ─── 6. STRESS & SLEEP CLASSIFICATION ─────────────────────────────────────────

def classify_stress(feats: dict) -> str:
    """
    Rule-based stress detector using established HRV thresholds.
    Low RMSSD + High LF/HF → elevated stress.
    """
    rmssd   = feats.get("RMSSD", 50)
    lf_hf   = feats.get("LF_HF_ratio", 1.5)
    stress_score = 0
    if rmssd < 20:   stress_score += 2
    elif rmssd < 35: stress_score += 1
    if lf_hf > 3.0:  stress_score += 2
    elif lf_hf > 2.0: stress_score += 1
    if stress_score >= 3: return "High Stress"
    if stress_score == 2: return "Moderate Stress"
    return "Low Stress / Relaxed"


def classify_sleep_stage(feats: dict) -> str:
    """
    Simple 2-stage sleep classifier:
    Light/REM vs Deep sleep using RMSSD and HF power.
    """
    rmssd    = feats.get("RMSSD", 50)
    hf_power = feats.get("HF_power", 100)
    mean_hr  = feats.get("MeanHR", 65)

    # Deep sleep → lower HR, higher vagal tone (RMSSD & HF↑)
    if mean_hr < 58 and rmssd > 45 and hf_power > 200:
        return "Deep Sleep (N3/N4)"
    return "Light/REM Sleep"


def ml_classify(feature_df: pd.DataFrame, labels: np.ndarray = None):
    """
    Optional: train a Random Forest classifier on windowed features.
    Pass labels=None to get rule-based labels automatically.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import LabelEncoder

    cols = ["RMSSD", "SDNN", "LF_HF_ratio", "MeanHR", "pNN50"]
    X = feature_df[cols].fillna(0).values

    if labels is None:
        labels = np.array([
            0 if classify_stress(row) == "Low Stress / Relaxed" else 1
            for _, row in feature_df.iterrows()
        ])

    le = LabelEncoder()
    y  = le.fit_transform(labels)

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    scores = cross_val_score(clf, X, y, cv=min(5, len(np.unique(y))), scoring="accuracy")
    clf.fit(X, y)
    print(f"\n[RF Classifier] CV Accuracy: {scores.mean():.3f} ± {scores.std():.3f}")
    return clf, le


# ─── 7. VISUALIZATION ──────────────────────────────────────────────────────────

def plot_full_report(signal, fs, peaks, rr_ms, freq_fd, acf_vals,
                     hr_rolling, arima_forecast=None, save_path="hrv_report.png"):
    fig, axes = plt.subplots(3, 3, figsize=(18, 13))
    fig.suptitle("HRV Analysis Dashboard", fontsize=16, fontweight="bold")

    t = np.arange(len(signal)) / fs

    # 1. Raw signal + detected peaks
    ax = axes[0, 0]
    ax.plot(t[:int(10*fs)], signal[:int(10*fs)], lw=0.8, color="steelblue", label="Signal")
    valid_peaks = peaks[peaks < int(10*fs)]
    ax.scatter(valid_peaks / fs, signal[valid_peaks], color="red", s=20, zorder=5, label="Peaks")
    ax.set_title("Raw Signal (first 10 s)"); ax.set_xlabel("Time (s)"); ax.legend(fontsize=8)

    # 2. RR interval tachogram
    ax = axes[0, 1]
    ax.plot(rr_ms, color="darkorange", lw=0.9)
    ax.set_title("RR Tachogram (ms)"); ax.set_xlabel("Beat #"); ax.set_ylabel("RR (ms)")

    # 3. HR trend + rolling mean
    ax = axes[0, 2]
    hr_inst = 60000 / rr_ms
    ax.plot(hr_inst, lw=0.7, alpha=0.6, color="gray", label="Instantaneous")
    ax.plot(hr_rolling.values, lw=1.5, color="royalblue", label="Rolling (10-beat")
    ax.set_title("Heart Rate Trend"); ax.set_xlabel("Beat #"); ax.set_ylabel("HR (bpm)")
    ax.legend(fontsize=8)

    # 4. PSD (LF/HF)
    ax = axes[1, 0]
    freqs, psd = freq_fd["freqs"], freq_fd["psd"]
    ax.semilogy(freqs, psd, color="purple", lw=1)
    ax.axvspan(0.04, 0.15, alpha=0.2, color="blue",  label="LF")
    ax.axvspan(0.15, 0.40, alpha=0.2, color="green", label="HF")
    ax.set_xlim(0, 0.5); ax.set_title("HRV Power Spectral Density")
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("PSD (ms²/Hz)"); ax.legend(fontsize=8)

    # 5. Autocorrelation
    ax = axes[1, 1]
    ax.stem(acf_vals[:50], linefmt="C0-", markerfmt="C0o", basefmt="k-")
    ax.axhline(0.05, ls="--", color="red", lw=0.8); ax.axhline(-0.05, ls="--", color="red", lw=0.8)
    ax.set_title("RR Autocorrelation (lags 1-50)"); ax.set_xlabel("Lag (beats)")

    # 6. Poincaré plot
    ax = axes[1, 2]
    ax.scatter(rr_ms[:-1], rr_ms[1:], s=4, alpha=0.5, color="teal")
    ax.set_title("Poincaré Plot (RRn vs RRn+1)")
    ax.set_xlabel("RR_n (ms)"); ax.set_ylabel("RR_n+1 (ms)")

    # 7. HRV features bar chart
    ax = axes[2, 0]
    td = compute_time_domain(rr_ms)
    labels_ = ["RMSSD", "SDNN", "pNN50"]
    vals_   = [td["RMSSD"], td["SDNN"], td["pNN50"]]
    colors_ = ["#4CAF50", "#2196F3", "#FF9800"]
    ax.bar(labels_, vals_, color=colors_)
    ax.set_title("Time-Domain HRV Features"); ax.set_ylabel("Value (ms or %)")
    for i, v in enumerate(vals_):
        ax.text(i, v + 0.5, f"{v:.1f}", ha="center", fontsize=8)

    # 8. ARIMA forecast
    ax = axes[2, 1]
    ax.plot(hr_inst[-100:], label="Observed", color="steelblue")
    if arima_forecast is not None:
        ax.plot(range(100, 100 + len(arima_forecast)),
                arima_forecast, "--", color="crimson", label="ARIMA forecast")
    ax.set_title("HR Trend + ARIMA Forecast"); ax.set_xlabel("Beat #")
    ax.set_ylabel("HR (bpm)"); ax.legend(fontsize=8)

    # 9. Stress/Sleep summary
    ax = axes[2, 2]
    feats_all = extract_all_features(rr_ms)
    stress    = classify_stress(feats_all)
    sleep     = classify_sleep_stage(feats_all)
    summary = (f"LF/HF ratio : {feats_all['LF_HF_ratio']:.2f}\n"
               f"RMSSD       : {feats_all['RMSSD']:.1f} ms\n"
               f"SDNN        : {feats_all['SDNN']:.1f} ms\n"
               f"NN50        : {feats_all['NN50']}\n"
               f"Mean HR     : {feats_all['MeanHR']:.1f} bpm\n\n"
               f"STRESS  →  {stress}\n"
               f"SLEEP   →  {sleep}")
    ax.axis("off")
    ax.text(0.05, 0.95, summary, transform=ax.transAxes,
            fontsize=11, va="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))
    ax.set_title("Classification Summary")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"\n✅ Report saved → {save_path}")


# ─── 8. MAIN PIPELINE ──────────────────────────────────────────────────────────

def run_pipeline(record_path: str = None, use_synthetic: bool = True,
                 fs_override: int = 250, duration: int = 300):
    print("=" * 60)
    print("  HRV ANALYSIS PIPELINE  –  Stress & Sleep Monitoring")
    print("=" * 60)

    # ── Step 1: Load data ────────────────────────────────────────
    if use_synthetic or record_path is None:
        print("\n[1] Generating synthetic ECG signal …")
        signal, fs, _ = generate_synthetic_ecg(duration_sec=duration, fs=fs_override)
    else:
        print(f"\n[1] Loading PhysioNet record: {record_path}")
        signal, fs = load_physionet_ecg(record_path)

    print(f"    Signal length: {len(signal)} samples  |  fs = {fs} Hz  |"
          f"  Duration: {len(signal)/fs:.1f} s")

    # ── Step 2: Peak detection ───────────────────────────────────
    print("\n[2] Detecting R-peaks …")
    peaks = detect_r_peaks(signal, fs)
    rr_ms = rr_intervals(peaks, fs)
    # Remove physiologically impossible intervals
    rr_ms = rr_ms[(rr_ms > 300) & (rr_ms < 2000)]
    print(f"    Detected {len(peaks)} peaks  |  {len(rr_ms)} valid RR intervals")

    # ── Step 3: HRV features ─────────────────────────────────────
    print("\n[3] Extracting HRV features …")
    td_feats = compute_time_domain(rr_ms)
    fd_feats = compute_frequency_domain(rr_ms)
    print(f"    RMSSD     : {td_feats['RMSSD']:.2f} ms")
    print(f"    SDNN      : {td_feats['SDNN']:.2f} ms")
    print(f"    NN50      : {td_feats['NN50']}")
    print(f"    pNN50     : {td_feats['pNN50']:.2f} %")
    print(f"    LF power  : {fd_feats['LF_power']:.2f} ms²")
    print(f"    HF power  : {fd_feats['HF_power']:.2f} ms²")
    print(f"    LF/HF     : {fd_feats['LF_HF_ratio']:.3f}")

    # ── Step 4: Time-series analysis ─────────────────────────────
    print("\n[4] Time-series analysis …")
    hr_rolling = rolling_hr(rr_ms, window=10)
    acf_vals   = autocorrelation(rr_ms, max_lag=100)
    win_feats  = sliding_window_features(rr_ms, win_beats=60, step=30)
    print(f"    Rolling HR computed  |  ACF computed  |  {len(win_feats)} windows extracted")

    # ── Step 5a: ARIMA ──────────────────────────────────────────
    print("\n[5a] Fitting ARIMA(2,1,2) to HR series …")
    hr_series = 60000 / rr_ms
    try:
        arima_result, arima_fc = fit_arima(hr_series, order=(2, 1, 2), forecast_steps=60)
        arima_aic = arima_result.aic
        print(f"    ARIMA AIC: {arima_aic:.2f}")
    except Exception as e:
        print(f"    ARIMA skipped: {e}")
        arima_fc = None

    # ── Step 5b: LSTM + GRU ────────────────────────────────────
    print("\n[5b] Training LSTM and GRU (PyTorch) …")
    LOOKBACK, HORIZON = 40, 10
    hr_norm = (hr_series - hr_series.mean()) / (hr_series.std() + 1e-9)
    X, y = build_sequences(hr_norm, lookback=LOOKBACK, horizon=HORIZON)

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    results = {}
    for name, model_fn in [("LSTM", build_lstm_model), ("GRU", build_gru_model)]:
        print(f"\n  ── {name} ──")
        model = model_fn(LOOKBACK, HORIZON, hidden=64)
        model, _ = train_model(model, X_train, y_train, epochs=30, lr=1e-3, batch_size=32)
        metrics, preds = evaluate_model(model, X_test, y_test)
        results[name] = metrics
        print(f"  {name} RMSE={metrics['RMSE']:.4f}  MAE={metrics['MAE']:.4f}")

    # Compare
    print("\n  ── Model Comparison ──")
    comp_df = pd.DataFrame(results).T
    print(comp_df.to_string())
    winner = comp_df["RMSE"].idxmin()
    print(f"\n  🏆 Best model (lowest RMSE): {winner}")

    # ── Step 6: Classification ───────────────────────────────────
    print("\n[6] Stress & Sleep Classification …")
    all_feats = {**td_feats, **{k: v for k, v in fd_feats.items()
                                if k not in ("freqs", "psd")}}
    stress_label = classify_stress(all_feats)
    sleep_label  = classify_sleep_stage(all_feats)
    print(f"    Stress Detection : {stress_label}")
    print(f"    Sleep Stage      : {sleep_label}")

    # Optional: ML classifier on windowed features
    if len(win_feats) >= 10:
        print("\n    Training Random Forest on windowed features …")
        ml_classify(win_feats)

    # ── Step 7: Plot ─────────────────────────────────────────────
    print("\n[7] Generating visualisation …")
    plot_full_report(
        signal, fs, peaks, rr_ms,
        fd_feats, acf_vals, hr_rolling,
        arima_forecast=arima_fc,
        save_path="/mnt/user-data/outputs/hrv_report.png"
    )

    print("\n✅ Pipeline complete!\n")
    return {
        "td_features":  td_feats,
        "fd_features":  {k: v for k, v in fd_feats.items() if k not in ("freqs","psd")},
        "model_metrics": results,
        "stress_label":  stress_label,
        "sleep_label":   sleep_label,
        "window_features": win_feats,
    }


# ─── ENTRY POINT ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # ── Option A: Run on synthetic data (no downloads needed) ──
    results = run_pipeline(use_synthetic=True, duration=300, fs_override=250)

    # ── Option B: Run on a real PhysioNet record ──
    # Uncomment and set the path to a downloaded WFDB record:
    #
    # results = run_pipeline(
    #     record_path="/path/to/physionet/mitdb/100",
    #     use_synthetic=False
    # )
    #
    # Download example:
    #   import wfdb
    #   wfdb.dl_database('mitdb', dl_dir='/tmp/mitdb')
    #   results = run_pipeline(record_path='/tmp/mitdb/100', use_synthetic=False)