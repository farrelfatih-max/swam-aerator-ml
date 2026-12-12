"""Bukti verifikasi data dummy (tahap 2). Exit code 1 jika ada kriteria gagal.

Jalankan:  python scripts/verify_dummy_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.settings import PROJECT_ROOT  # noqa: E402
from src.rules import RuleEngine  # noqa: E402

TEST_FRACTION = 0.2


def main(path: Path = PROJECT_ROOT / "data" / "dummy_sensor_logs.csv") -> int:
    df = pd.read_csv(path)
    engine = RuleEngine()
    df["status"] = [
        engine.overall_status(r) for r in df[["do_level", "ph_level", "temperature"]].to_dict("records")
    ]
    checks: list[tuple[str, bool]] = []

    print(f"File: {path}")
    print(f"\n[1] Total baris: {len(df)}")
    checks.append(("total baris == 720", len(df) == 720))

    counts = df["status"].value_counts().reindex(["Optimal", "Waspada", "Kritis"], fill_value=0)
    print("\n[2] Status rule engine (nilai aktual, seluruh data):")
    for k, v in counts.items():
        print(f"    {k:<8} {v:>4}")
    checks.append(("Kritis >= 15", counts["Kritis"] >= 15))
    checks.append(("Waspada > 0", counts["Waspada"] > 0))

    start = int(len(df) * (1 - TEST_FRACTION))
    tail = df.iloc[start:]
    tcounts = tail["status"].value_counts().reindex(["Optimal", "Waspada", "Kritis"], fill_value=0)
    kritis_times = tail.loc[tail.status == "Kritis", "recorded_at"].tolist()
    print(f"\n[3] 20% data terakhir: baris {start}..{len(df) - 1} ({len(tail)} baris)")
    print(f"    rentang: {tail.recorded_at.iloc[0]}  s/d  {tail.recorded_at.iloc[-1]}")
    print(f"    Optimal {tcounts['Optimal']}, Waspada {tcounts['Waspada']}, Kritis {tcounts['Kritis']}")
    if kritis_times:
        # kelompokkan jam Kritis berurutan menjadi episode
        ts = pd.to_datetime(pd.Series(kritis_times).str[:19])
        episode_id = (ts.diff() > pd.Timedelta(hours=3)).cumsum()
        for _, grp in ts.groupby(episode_id):
            print(f"    episode Kritis: {grp.iloc[0]} .. {grp.iloc[-1]} ({len(grp)} jam Kritis)")
    checks.append(("ada Kritis di 20% terakhir", tcounts["Kritis"] > 0))

    print("\n[4] Statistik sensor:")
    stats = df[["do_level", "ph_level", "temperature"]].agg(["min", "max", "mean"]).round(3)
    print("    " + stats.to_string().replace("\n", "\n    "))

    prev = df["do_level"].shift(1)
    nxt = df["do_level"].shift(-1)
    d_same = df["do_level"] - prev          # perubahan DO selama jam aerator berjalan (t-1 -> t)
    d_next = nxt - df["do_level"]           # perubahan DO pada jam berikutnya (t -> t+1)
    on = df["aerator_status"].astype(bool)
    causal = bool(((prev < 4.5) == on).iloc[1:].all())
    # Kontrol sebanding: aerator OFF tetapi DO jam sebelumnya juga rendah (< 5.0)
    control = (~on) & (prev < 5.0)
    print("\n[5] Aerator vs DO:")
    print(f"    jam aerator ON: {int(on.sum())} dari {len(df)}")
    print(f"    aturan kausal (ON <=> DO jam sebelumnya < 4.5) terpenuhi: {causal}")
    print("    -- observasional (jam pemicu t-1: DO<4.5 -> jam berikutnya t: aerator ON) --")
    print(f"    rata-rata dDO (t-1 -> t) saat ON                    : {d_same[on].mean():+.3f} mg/L (n={int(on.sum())})")
    print(f"    rata-rata dDO (t-1 -> t) OFF & 4.5<=DO_prev<5.0     : {d_same[control].mean():+.3f} mg/L (n={int(control.sum())})  [kontrol DO mirip]")
    print(f"    rata-rata dDO (t -> t+1) setelah ON          : {d_next[on].mean():+.3f} mg/L")
    print(f"    rata-rata dDO (t -> t+1) setelah kontrol     : {d_next[control].mean():+.3f} mg/L")
    print(f"    % jam ON dengan DO naik (t-1 -> t)           : {100 * (d_same[on] > 0).mean():.1f}%")
    corr = float(np.corrcoef(on.iloc[1:].astype(float), d_same.iloc[1:])[0, 1])
    print(f"    korelasi Pearson(aerator_status_t, dDO_t)    : {corr:+.3f}")
    checks.append(("aturan aerator kausal", causal))
    checks.append(("dDO saat ON > kontrol", d_same[on].mean() > d_same[control].mean()))
    checks.append(("korelasi aerator-dDO positif", corr > 0))

    # Kontrafaktual: seed & noise identik, aerator dimatikan -> efek kausal murni.
    from generate_dummy_data import generate  # noqa: E402 (scripts/ ada di sys.path)

    cf = generate(aerator_enabled=False)
    if len(cf) == len(df) and np.allclose(cf["temperature"], df["temperature"]):
        uplift = df["do_level"] - cf["do_level"]
        on_next = on.shift(1, fill_value=False).astype(bool)
        print("    -- kontrafaktual (seed sama, aerator dimatikan) --")
        print(f"    rata-rata DO(dengan aerator) - DO(tanpa) saat jam ON   : {uplift[on].mean():+.3f} mg/L")
        print(f"    rata-rata DO(dengan aerator) - DO(tanpa) jam setelah ON: {uplift[on_next].mean():+.3f} mg/L")
        print(f"    min DO tanpa aerator: {cf['do_level'].min():.2f} vs dengan aerator: {df['do_level'].min():.2f}")
        checks.append(("kontrafaktual: aerator menaikkan DO", uplift[on].mean() > 0 and uplift[on_next].mean() > 0))
    else:
        print("    (kontrafaktual dilewati: CSV bukan keluaran generator default)")

    print("\nRingkasan kriteria:")
    for name, ok in checks:
        print(f"    [{'LULUS' if ok else 'GAGAL'}] {name}")
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
