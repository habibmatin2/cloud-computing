#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""کار ۲ بازخوان: ورود DLinear و DeepAR به همان حلقهٔ بستهٔ مقاله.

همان معادلهٔ (۱۷): R(t)=ceil((μ_t^a + k·σ_t^a)/(c_rep·ρ_SLO)) با همان ثابت‌ها
(c_rep=8، ρ_SLO=0.85)، همان کف k=z_ε (بدون هیچ تنظیم روی test)، همان گرم‌کردن ۷۲
(بازسازی ۸۵۳ شکافی از پنجره‌های آزمون)، همان گام افق j=11 (یک‌ساعت-جلو) و همان
معیار نقض load > R·c·ρ. برای هر مدل دو ردیف:
  mean_only : k=0 (فقط μ)
  floor     : k=z_ε≈1.6449 (نقطهٔ کار مقاله)

ورودی (per-seed bundle، مثلاً outputs_bb_seed42):
  data/windows_test.pt + data/data_summary.json        ← پنجره‌ها و آمار مقیاس
  benchmarks/{lstm,bilstm,lstm_quantile,dlinear,deepar}.pt
  revision/preds_test.npz                              ← (μ,σ) مدل پیشنهادی، واحد واقعی
    (اگر نبود: train/best.pt از همان root جلو-گذر می‌شود)

اجرا:  python closedloop_baselines.py --root outputs_bb_seed42
خروجی: <root>/revision/closedloop_baselines.json (+ جدول چاپی)
مدلِ بدون چک‌پوینت با هشدار رد می‌شود؛ اجرای بقیه متوقف نمی‌شود.
"""
import argparse
import json
import os

import numpy as np
import torch
from scipy.stats import norm

from benchmarks import build_model, load_generator_from_checkpoint
from preprocess import load_windows
from revision_experiments import closed_loop, rebuild_series
from train_wgangp import load_scale_stats

BASELINES = ["lstm", "bilstm", "lstm_quantile", "dlinear", "deepar"]


def predict_baselines(bench_dir: str, x: torch.Tensor, device: torch.device,
                      t_in: int, t_out: int) -> dict:
    """همان مسیر predict_all_models برای مدل‌های پایه — شامل dlinear و deepar."""
    out = {}
    for name in BASELINES:
        p = os.path.join(bench_dir, f"{name}.pt")
        if not os.path.exists(p):
            print(f"[skip] {name}: چک‌پوینت {p} پیدا نشد")
            continue
        model = build_model(name, x.shape[2], t_out, None, t_in=t_in)
        model.load_state_dict(torch.load(p, map_location=device, weights_only=True))
        model = model.to(device).eval()
        mus, sgs = [], []
        with torch.no_grad():
            for i in range(0, len(x), 512):
                mu, sg = model(x[i:i + 512].to(device))
                mus.append(mu.cpu())
                sgs.append(sg.cpu())
        out[name] = {"mu": torch.cat(mus).numpy(), "sigma": torch.cat(sgs).numpy()}
        print(f"[pred] {name}: mu {out[name]['mu'].shape}")
    return out


def predict_ours(root: str, out_dir: str, x: torch.Tensor, device: torch.device,
                 scale0: float, center0: float) -> dict:
    """(μ,σ) مدل پیشنهادی: اول npz مرحلهٔ revision (واحد واقعی)، وگرنه best.pt."""
    pf = os.path.join(out_dir, "preds_test.npz")
    if os.path.exists(pf):
        z = np.load(pf)
        return {"mu": np.asarray(z["mu"]), "sigma": np.asarray(z["sigma"])}
    ck = os.path.join(root, "train", "best.pt")
    if not os.path.exists(ck):
        print(f"[warn] نه {pf} و نه {ck} — ردیف «ours» رد می‌شود (فقط پایه‌ها)")
        return None
    print(f"[pred] ours از {ck}")
    gen, _ = load_generator_from_checkpoint(ck, device)
    mus, sgs = [], []
    with torch.no_grad():
        for i in range(0, len(x), 512):
            mu, sg = gen(x[i:i + 512].to(device))
            mus.append(mu.cpu())
            sgs.append(sg.cpu())
    return {"mu": torch.cat(mus).numpy()[:, :, 0] * scale0 + center0,
            "sigma": torch.cat(sgs).numpy()[:, :, 0] * scale0}


def main():
    p = argparse.ArgumentParser(description="حلقهٔ بستهٔ مشترک برای همهٔ پیش‌بین‌ها")
    p.add_argument("--root", required=True,
                   help="per-seed bundle مثل outputs_bb_seed42")
    p.add_argument("--k", type=float, default=None,
                   help="پیش‌فرض: کف نظری z_0.95=1.6449")
    p.add_argument("--c", type=float, default=0.2,
                   help="نرخ سرویس هر رپلیکا — همان c_rep=0.2 مقاله (کانال نرمال‌شده)")
    p.add_argument("--rho", type=float, default=0.85)
    p.add_argument("--s-start", type=int, default=72)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)

    data_dir = os.path.join(args.root, "data")
    bench_dir = os.path.join(args.root, "benchmarks")
    out_dir = os.path.join(args.root, "revision")
    z_eps = args.k if args.k is not None else float(norm.ppf(0.95))

    summary = json.load(open(os.path.join(data_dir, "data_summary.json"),
                             encoding="utf-8"))
    t_in, t_out = int(summary["t_in"]), int(summary["t_out"])
    center, scale = load_scale_stats(data_dir)
    center0, scale0 = float(center[0]), float(scale[0])

    x_test, y_test = load_windows(data_dir, "test")
    x_test = x_test.float()
    series = rebuild_series(x_test.numpy(), y_test.numpy(), center0, scale0)
    n_slots = len(series) - args.s_start
    print(f"[series] n={len(series)} slots → loop {n_slots} slots "
          f"(mean={float(np.mean(series)):.2f}, max={float(np.max(series)):.1f})")

    ours = predict_ours(args.root, out_dir, x_test, device, scale0, center0)
    preds = {}
    if ours is not None:
        preds["ours"] = ours
    preds.update(predict_baselines(bench_dir, x_test, device, t_in, t_out))
    if not preds:
        raise SystemExit("[error] هیچ پیش‌بینی‌ای در دسترس نیست")

    results = {}
    for name, pr in preds.items():
        if np.asarray(pr["mu"]).ndim == 3:      # خروجی forward: نرمال‌شدهٔ ۳بعدی
            mu2d = np.asarray(pr["mu"])[:, :, 0] * scale0 + center0
            sg2d = np.asarray(pr["sigma"])[:, :, 0] * scale0
        else:                                   # npz ours: از قبل واحد واقعی و ۲بعدی
            mu2d = np.asarray(pr["mu"])
            sg2d = np.asarray(pr["sigma"])

        def pro(k, j=11):
            def r(s):
                w = s - t_in - j
                return int(np.ceil((mu2d[w, j] + k * sg2d[w, j]) / (args.c * args.rho)))
            return r

        results[name] = {
            "mean_only": closed_loop(series, pro(0.0), args.c, args.rho, args.s_start),
            "floor": closed_loop(series, pro(z_eps), args.c, args.rho, args.s_start)}
        rm, rf = results[name]["mean_only"], results[name]["floor"]
        print(f"[loop] {name:14s} mean_only: viol={rm['SLO_violation_%']:5.2f}% "
              f"cost={rm['total_cost']:6d} | floor(k={z_eps:.4f}): "
              f"viol={rf['SLO_violation_%']:5.2f}% cost={rf['total_cost']:6d} "
              f"actions={rf['scale_actions']:4d} churn={rf['replica_churn_total']:5d}")

    payload = {"note": "کار ۲ بازخوان: همهٔ پیش‌بین‌ها در یک تخصیص‌دهنده؛ معادلهٔ (۱۷)؛ "
                       "کف k=z_ε بدون تنظیم روی test؛ گرم‌کردن ۷۲؛ معیار نقض load>R·c·ρ",
               "z_eps": z_eps, "c": args.c, "rho": args.rho,
               "s_start": args.s_start, "n_loop_slots": n_slots,
               "series_mean": float(np.mean(series)),
               "series_max": float(np.max(series)),
               "results": results}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "closedloop_baselines.json"), "w",
              encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[saved] {out_dir}/closedloop_baselines.json")


if __name__ == "__main__":
    main()
