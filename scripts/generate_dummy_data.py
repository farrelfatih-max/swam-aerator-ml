"""Generator data dummy realistis kolam (Fase 1): 30 hari x 24 jam = 720 baris.

Model fisik sederhana (bukan angka acak murni):
* Siklus diurnal sinus: puncak ~15:00 WIB, titik terendah ~03:00 WIB untuk suhu, DO, pH.
* DO mengikuti proses AR menuju kesetimbangan alami (fotosintesis/respirasi).
* aerator_status KAUSAL: ON pada jam t jika DO terukur jam t-1 < 4.5 mg/L; saat ON,
  aerator menambah DO (+AERATOR_GAIN mg/L per jam pada dinamika DO).
* Episode cuaca (mendung/hujan) menurunkan suhu, pH, dan kesetimbangan DO secara halus,
  menghasilkan kasus Waspada & Kritis — termasuk episode di 20% data terakhir (test set).

Jalankan dari root proyek:  python scripts/generate_dummy_data.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import PROJECT_ROOT  # noqa: E402
from src.rules import RuleEngine  # noqa: E402

SEED = 42
START = "2026-11-01T00:00:00+07:00"
DAYS = 30
TEST_FRACTION = 0.2

AERATOR_THRESHOLD = 4.5  # mg/L, aerator ON jika DO jam sebelumnya di bawah nilai ini
AERATOR_GAIN = 0.55      # mg/L/jam tambahan DO saat aerator ON
DO_RELAX = 0.45          # laju DO menuju kesetimbangan alami per jam

# (hari ke-, jam mulai, durasi jam, severity). severity ~1 = badai (Kritis), ~0.45 = mendung (Waspada)
WEATHER_EPISODES: list[tuple[int, int, int, float]] = [
    (3, 20, 12, 1.00),
    (6, 10, 8, 0.45),
    (10, 19, 14, 1.10),
    (13, 12, 10, 0.40),
    (17, 21, 10, 0.90),
    (21, 9, 9, 0.50),
    (25, 20, 12, 1.00),   # test set
    (26, 11, 8, 0.45),    # test set
    (28, 18, 14, 1.15),   # test set
]
# Penurunan maksimum pada severity 1.0
TEMP_DROP, DO_EQ_DROP, PH_DROP = 5.0, 3.6, 0.9


def weather_envelope(n_hours: int) -> np.ndarray:
    w = np.zeros(n_hours)
    for day, hour, duration, severity in WEATHER_EPISODES:
        start = day * 24 + hour
        for k in range(duration + 1):
            t = start + k
            if 0 <= t < n_hours:
                w[t] = max(w[t], severity * np.sin(np.pi * k / duration) ** 2)
    return w


def ar1(rng: np.random.Generator, n: int, phi: float, sd: float) -> np.ndarray:
    out = np.zeros(n)
    eps = rng.normal(0.0, sd, n)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + eps[i]
    return out


def generate(seed: int = SEED, days: int = DAYS, start: str = START, aerator_enabled: bool = True) -> pd.DataFrame:
    """``aerator_enabled=False`` menghasilkan skenario kontrafaktual (noise identik, tanpa aerator)."""
    rng = np.random.default_rng(seed)
    n = days * 24
    ts = pd.date_range(pd.Timestamp(start), periods=n, freq="h")
    hod = ts.hour.to_numpy()
    diurnal = np.sin(2 * np.pi * (hod - 9) / 24)  # +1 @15:00, -1 @03:00
    w = weather_envelope(n)
    t_idx = np.arange(n)
    slow_drift = 0.4 * np.sin(2 * np.pi * t_idx / (24 * 9))

    # --- Suhu (°C) ---
    temp_true = 28.0 + 1.8 * diurnal + slow_drift - TEMP_DROP * w + ar1(rng, n, 0.7, 0.08)
    temperature = temp_true + rng.normal(0, 0.08, n)

    # --- pH ---
    ph_true = 7.45 + 0.40 * diurnal + 0.05 * slow_drift - PH_DROP * w + ar1(rng, n, 0.6, 0.02)
    ph = ph_true + rng.normal(0, 0.03, n)

    # --- DO (mg/L) dengan aerator kausal ---
    # Fase kesetimbangan DO dimajukan ~1 jam karena dinamika AR menimbulkan lag,
    # sehingga DO TERUKUR tetap memuncak ~15:00-16:00 dan terendah ~03:00-04:00.
    do_diurnal = np.sin(2 * np.pi * (hod - 8) / 24)
    do_eq = 6.3 + 1.7 * do_diurnal + 0.3 * slow_drift - DO_EQ_DROP * w
    proc_noise = rng.normal(0, 0.08, n)
    sensor_noise = rng.normal(0, 0.10, n)
    do_true = np.zeros(n)
    do_meas = np.zeros(n)
    aerator = np.zeros(n, dtype=bool)
    do_true[0] = do_eq[0]
    do_meas[0] = round(do_true[0] + sensor_noise[0], 2)
    for i in range(1, n):
        aerator[i] = aerator_enabled and do_meas[i - 1] < AERATOR_THRESHOLD  # keputusan berbasis jam sebelumnya
        do_true[i] = (
            do_true[i - 1]
            + DO_RELAX * (do_eq[i] - do_true[i - 1])
            + (AERATOR_GAIN if aerator[i] else 0.0)
            + proc_noise[i]
        )
        do_true[i] = max(do_true[i], 0.2)
        do_meas[i] = round(max(do_true[i] + sensor_noise[i], 0.0), 2)

    return pd.DataFrame(
        {
            "recorded_at": [t.isoformat() for t in ts],
            "do_level": do_meas,
            "ph_level": np.round(np.clip(ph, 0, 14), 2),
            "temperature": np.round(np.clip(temperature, 0, 50), 2),
            "aerator_status": aerator,
        }
    )


def summarize(df: pd.DataFrame) -> dict:
    engine = RuleEngine()
    status = df.apply(
        lambda r: engine.overall_status(
            {"do_level": r.do_level, "ph_level": r.ph_level, "temperature": r.temperature}
        ),
        axis=1,
    )
    test_start = int(len(df) * (1 - TEST_FRACTION))
    return {
        "rows": len(df),
        "status_counts": status.value_counts().to_dict(),
        "test_status_counts": status.iloc[test_start:].value_counts().to_dict(),
        "aerator_on_hours": int(df.aerator_status.sum()),
        "status": status,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--days", type=int, default=DAYS)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "dummy_sensor_logs.csv")
    args = parser.parse_args()

    df = generate(seed=args.seed, days=args.days)
    info = summarize(df)
    counts, test_counts = info["status_counts"], info["test_status_counts"]
    # Jaminan skenario evaluasi (spesifikasi + perbaikan wajib #7).
    if args.days == DAYS:
        assert counts.get("Kritis", 0) >= 15, f"Kritis kurang dari 15: {counts}"
        assert counts.get("Waspada", 0) > 0, f"Tidak ada Waspada: {counts}"
        assert test_counts.get("Kritis", 0) > 0, f"Tidak ada anomali Kritis di test set: {test_counts}"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Tersimpan {info['rows']} baris -> {args.output}")
    print(f"Periode: {df.recorded_at.iloc[0]} s/d {df.recorded_at.iloc[-1]} (seed={args.seed})")
    print(f"Status (rule engine, nilai aktual): {counts}")
    print(f"Status di 20% terakhir (test): {test_counts}")
    print(f"Jam aerator ON: {info['aerator_on_hours']}")
    print(df[["do_level", "ph_level", "temperature"]].describe().round(2).to_string())


if __name__ == "__main__":
    main()
