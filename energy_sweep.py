#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""کار ۳ بازخوان: تکرار انرژی روی ناوگان با بهره‌وری واقعی — sweep تعداد سرور.

همان simulate_full و همان پنج سیاست energy_controller.py؛ فقط اندازهٔ ناوگان
طی می‌شود تا میانگین بهره‌وری به «چند ده درصد» برسد. برای هر F:
  utilization_% = میانگین رپلیکای طرح پیش‌بین ÷ (F × M) × ۱۰۰
و برای هر سیاست انرژی، نقض و دو نسبت کلیدی مقاله (proactive/reactive-power-machine
و صرفه‌جویی مقابل تحکیم واکنشی) گزارش می‌شود.

اجرا (per-seed):
  python energy_sweep.py --data-dir outputs_bb_seed42/data \
      --pred-file outputs_bb_seed42/revision/preds_test.npz \
      --servers 20,12,8,6,4,3,2,1 --out outputs_bb_seed42/revision/energy_sweep.json
بدون --pred-file همان حالت «حاشیهٔ ثابت» energy_controller استفاده می‌شود.
"""
import argparse
import json
import os

import numpy as np

import energy_controller as E
from preprocess import load_windows
from train_wgangp import load_scale_stats


def main():
    p = argparse.ArgumentParser(description="sweep ناوگان برای بهره‌وری واقعی")
    p.add_argument("--data-dir", default="outputs/data")
    p.add_argument("--pred-file", default=None)
    p.add_argument("--k", type=float, default=1.645)
    p.add_argument("--c", type=float, default=0.2,
                   help="نرخ سرویس هر رپلیکا — همان c_rep=0.2 مقاله (کانال نرمال‌شده)")
    p.add_argument("--rho", type=float, default=0.85)
    p.add_argument("--s-start", type=int, default=60)
    p.add_argument("--horizon", type=int, default=12)
    p.add_argument("--replicas-per-server", type=int, default=4)
    p.add_argument("--p-idle", type=float, default=150.0)
    p.add_argument("--p-peak", type=float, default=350.0)
    p.add_argument("--sleep-frac", type=float, default=0.35)
    p.add_argument("--wake-slots", type=int, default=2)
    p.add_argument("--e-trans-j", type=float, default=25000.0)
    p.add_argument("--f-min", type=float, default=0.35)
    p.add_argument("--guard", type=float, default=0.10)
    p.add_argument("--power-model", default="linear", choices=["linear", "cubic"])
    p.add_argument("--forecast-noise", type=float, default=0.15)
    p.add_argument("--margin", type=float, default=0.30)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--servers", default="20,12,8,6,4,3,2,1")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--out", default="outputs/energy_sweep.json")
    args = p.parse_args()

    x, y = load_windows(args.data_dir, args.split)
    center, scale = load_scale_stats(args.data_dir)
    series = E.rebuild_series(x.numpy(), y.numpy(), float(center[0]), float(scale[0]))
    print(f"[sweep] series n={len(series)} slots, mean={float(np.mean(series)):.2f}, "
          f"max={float(np.max(series)):.1f}")

    if args.pred_file:
        pf = np.load(args.pred_file)
        r_pro, r_fut = E.r_envelope(pf["mu"], pf["sigma"], args.k, args.c, args.rho)
        print(f"[sweep] پیش‌بینی واقعی از {args.pred_file} (k={args.k})")
    else:
        rng = np.random.default_rng(args.seed)
        err = rng.lognormal(0.0, args.forecast_noise, size=len(series))
        r_pro, r_fut = E.r_proactive(series, args.c, args.rho, err, args.margin), None
        print("[sweep] بدون pred-file → حاشیهٔ ثابت")
    r_hpa_f = E.r_hpa(series, args.c, args.rho)
    # سری رپلیکای طرح پیش‌بین برای محاسبهٔ بهره‌وری (r_pro تابع است، نه آرایه)
    r_series = np.array([r_pro(s) for s in range(args.s_start, len(series))],
                        dtype=float)

    jobs = [("always-on", r_hpa_f), ("reactive-power-machine", r_hpa_f),
            ("always-on-proactive", r_pro), ("reactive-consolidation", r_pro),
            ("proactive", r_pro)]
    sweep = []
    for F in [int(s) for s in str(args.servers).split(",") if s.strip()]:
        fleet = E.Fleet(F, args.replicas_per_server, args.p_idle, args.p_peak,
                        args.sleep_frac, args.wake_slots, args.e_trans_j,
                        args.f_min, args.guard, power_model=args.power_model)
        # ظرفیت خودسازگار: ۱ رپلیکا = c واحد بار (ثابت 8 واحد/رپلیکا میراث demo بود
        # و همان ناسازگاری بهره‌وری ~0.1٪ را می‌ساخت؛ مقدار مقاله c_rep=0.2)
        fleet.C = args.replicas_per_server * args.c
        h_plan = max(args.horizon, fleet.wake + 2)
        entry = {"servers": F,
                 "utilization_%": round(100.0 * float(np.mean(series))
                                        / (F * fleet.C), 2),
                 "replica_utilization_%": round(100.0 * float(r_series.mean())
                                                / (F * args.replicas_per_server), 2),
                 "results": {}}
        for name, r_of in jobs:
            mode = "always-on" if name.startswith("always-on") else \
                   ("reactive" if name.startswith("reactive") else "proactive")
            res, _ = E.simulate_full(series, r_of, fleet, mode, args.c, args.rho,
                                     args.s_start, h_plan, r_fut)
            entry["results"][name] = res
        rp = entry["results"]["proactive"]
        rpm = entry["results"]["reactive-power-machine"]
        rco = entry["results"]["reactive-consolidation"]
        entry["pro_vs_reactive_power_machine_x"] = round(
            rp["energy_kwh"] / rpm["energy_kwh"], 3) if rpm["energy_kwh"] else None
        entry["saving_vs_reactive_consolidation_%"] = round(
            100.0 * (1.0 - rp["energy_kwh"] / rco["energy_kwh"]), 1) \
            if rco["energy_kwh"] else None
        sweep.append(entry)
        print(f"[sweep] F={F:3d} load_util={entry['utilization_%']:6.2f}% "
              f"replica_util={entry['replica_utilization_%']:6.2f}% | "
              f"aon={entry['results']['always-on']['energy_kwh']:8.1f} "
              f"rpm={rpm['energy_kwh']:8.1f} rco={rco['energy_kwh']:8.1f} "
              f"pro={rp['energy_kwh']:8.1f} kWh | pro/rpm={entry['pro_vs_reactive_power_machine_x']} "
              f"saving_vs_rco={entry['saving_vs_reactive_consolidation_%']}% | "
              f"viol: aon={entry['results']['always-on']['SLO_violation_%']}% "
              f"pro={rp['SLO_violation_%']}%")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"note": "کار ۳ بازخوان: sweep ناوگان — همان simulate_full؛ "
                           "c_rep=0.2 مقاله؛ ظرفیت خودسازگار C=M·c؛ "
                           "utilization = میانگین بار ÷ (F×C)؛ "
                           "replica_utilization = میانگین رپلیکای proactive ÷ (F×M)",
                   "k": args.k, "c": args.c, "rho": args.rho,
                   "s_start": args.s_start, "pred_file": args.pred_file,
                   "sweep": sweep}, f, indent=2)
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
