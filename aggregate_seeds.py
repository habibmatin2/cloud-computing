#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
aggregate_seeds.py — تجمیع خروجی‌های چند-seed پروژه به جدول‌های mean±std مقاله

ورودی: برای هر seed یک پوشه زیر --base (یا فایل‌های با پیشوند <seed>_) شامل:
  benchmark_table.csv, calibration.json, closedloop.json, boot_axis.json,
  controller_results.json, latency_full.json, summary.json, data_summary.json

خروجی: agg_numbers.json (همهٔ اعداد خام + آماره‌ها) و REPORT.md (جدول‌های
mean±std آمادهٔ انتقال به LaTeX) — بدنهٔ جدول‌ها انگلیسی است.
"""

import argparse
import csv
import json
import os
import statistics

# ----------------------------------------------------------- نقش‌ها (role matching)

ROLES_BENCH = ["ours", "ablation", "lstm_quantile", "bilstm", "dlinear", "lstm", "deepar"]
LABEL_BENCH = {
    "ours": "WGAN-GP Transformer (ours)",
    "ablation": "Transformer NLL-only (ours w/o WGAN)",
    "lstm_quantile": "LSTM-Quantile (q10/q50/q90)",
    "bilstm": "BiLSTM",
    "dlinear": "DLinear (retrained)",
    "lstm": "LSTM",
    "deepar": "DeepAR (Gaussian likelihood)",
}
ROLES_ALLOC = ["oracle", "hpa085", "hpa_tuned", "mean_only", "fixed_k1",
               "prop_1step", "prop_12step"]
LABEL_ALLOC = {
    "oracle": "Oracle (clairvoyant lower bound)",
    "hpa085": "Reactive HPA (target 0.85)",
    "hpa_tuned": "Reactive HPA ($\\theta^*$ tuned on val)",
    "mean_only": "Mean-only allocator ($k{=}0$)",
    "fixed_k1": "Fixed margin ($k{=}1$, below floor)",
    "prop_1step": "Proposed, one-step mode",
    "prop_12step": "Proposed, twelve-step mode",
}
ROLES_FORE = ["ours", "ablation", "lstm", "bilstm", "lstm_quantile"]
ROLES_ENERGY = ["always-on", "reactive-power-machine", "always-on-proactive",
                "reactive-consolidation", "proactive"]
ROLES_BOOT = ["prop_1step", "prop_12step", "hpa"]


def role_of_model(label: str) -> str:
    l = str(label).lower()
    if "quantile" in l:
        return "lstm_quantile"
    if "bilstm" in l:
        return "bilstm"
    if "dlinear" in l:
        return "dlinear"
    if "deepar" in l:
        return "deepar"
    if "nll" in l or "w/o wgan" in l or "ablation" in l:
        return "ablation"
    if "wgan" in l or "ours" in l or "proposed" in l:
        return "ours"
    if "lstm" in l:
        return "lstm"
    return l


def role_of_controller(key: str) -> str:
    l = str(key).lower()
    if l.startswith("oracle"):
        return "oracle"
    if "target" in l:
        return "hpa085"
    if "tuned on val" in l or ("θ*" in key and "hpa" in l):
        return "hpa_tuned"
    if "mean-only" in l:
        return "mean_only"
    if "fixed margin" in l:
        return "fixed_k1"
    if "1-step" in l:
        return "prop_1step"
    if "12-step" in l:
        return "prop_12step"
    return l


def role_of_forecaster(key: str) -> str:
    return role_of_model(key)


def role_of_boot(key: str) -> str:
    l = str(key).lower()
    if "1-step" in l:
        return "prop_1step"
    if "12-step" in l:
        return "prop_12step"
    if "hpa" in l:
        return "hpa"
    return l


# ----------------------------------------------------------- ابزار

def find_file(base: str, seed: str, name: str):
    for cand in (os.path.join(base, seed, name),
                 os.path.join(base, f"{seed}_{name}"),
                 os.path.join(base, f"{seed}-{name}")):
        if os.path.isfile(cand):
            return cand
    return None


def rload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def collect(per_seed: dict) -> dict:
    vals = [v for v in per_seed.values() if v is not None]
    if not vals:
        return {}
    m = sum(vals) / len(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else None
    return {"mean": m, "std": sd, "n": len(vals), "per_seed": per_seed}


def ms(c: dict, nd: int = 2) -> str:
    """قلم mean±std برای جدول."""
    if not c:
        return "—"
    if c.get("std") is None:
        return f"{c['mean']:.{nd}f}"
    return f"{c['mean']:.{nd}f} ± {c['std']:.{nd}f}"


def key_at(d: dict, *path):
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return None
        cur = cur[p]
    return cur


# ----------------------------------------------------------- بارگذاری هر seed

def load_seed(base: str, seed: str, warnings: list) -> dict:
    d = {}
    p = find_file(base, seed, "benchmark_table.csv")
    if p:
        d["bench"] = {}
        with open(p, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                d["bench"][role_of_model(row["Model"])] = row
    else:
        p = find_file(base, seed, "benchmark_results.json")
        if p:
            d["bench"] = {role_of_model(r["Model"]): r
                          for r in rload(p).get("rows", [])}
        else:
            warnings.append(f"[{seed}] benchmark (csv/json) نیست")

    p = find_file(base, seed, "calibration.json")
    if p:
        d["calib"] = {role_of_model(k): v for k, v in rload(p).items()}
    else:
        warnings.append(f"[{seed}] calibration.json نیست")

    p = find_file(base, seed, "closedloop.json")
    if p:
        r = rload(p)
        d["closedloop"] = {
            "k_star_val": r.get("k_star_val"),
            "theta_star_val": r.get("theta_star_val"),
            "alloc": {role_of_controller(k): v for k, v in r.get("allocator_axis", {}).items()},
            "fore": {role_of_forecaster(k): v for k, v in r.get("forecaster_axis", {}).items()},
        }
    else:
        warnings.append(f"[{seed}] closedloop.json نیست")

    p = find_file(base, seed, "boot_axis.json")
    if p:
        ba = rload(p).get("boot_axis", {})
        d["boot"] = {b: {role_of_boot(k): v for k, v in ctrl.items()}
                     for b, ctrl in ba.items()}
    else:
        warnings.append(f"[{seed}] boot_axis.json نیست")

    p = find_file(base, seed, "controller_results.json")
    if p:
        d["energy"] = rload(p)
    else:
        warnings.append(f"[{seed}] controller_results.json نیست")

    p = find_file(base, seed, "latency_full.json")
    if p:
        d["latency"] = rload(p)
    else:
        warnings.append(f"[{seed}] latency_full.json نیست")

    p = find_file(base, seed, "summary.json")
    if p:
        d["summary"] = rload(p)

    p = find_file(base, seed, "data_summary.json")
    if p:
        d["data"] = rload(p)
    return d


# ----------------------------------------------------------- سازندگان جدول

def table_benchmark(data: dict, agg: dict):
    rows = ["| Model | RMSE | MAPE % | WAPE % | P90 Coverage % | Params |",
            "|---|---|---|---|---|---|"]
    for role in ROLES_BENCH:
        if role not in agg["bench_rmse"]:
            continue
        params = ""
        for seed in data:
            b = data[seed].get("bench", {}).get(role)
            if b and b.get("Params"):
                params = b["Params"]
                break
        rows.append(f"| {LABEL_BENCH.get(role, role)} | {ms(agg['bench_rmse'][role])} "
                    f"| {ms(agg['bench_mape'][role], 1)} | {ms(agg['bench_wape'][role], 1)} "
                    f"| {ms(agg['bench_cov'][role], 1)} | {params} |")
    return "\n".join(rows)


def table_calibration(data: dict, agg: dict):
    head = ("| Model | native P80 | native P90 | ECE nat. % | conf. P80 | conf. P90 "
            "| ECE conf. % | width rel P90 conf. % |")
    sep = "|---|---|---|---|---|---|---|---|"
    rows = [head, sep]
    order = ["ours", "ablation", "lstm_quantile", "bilstm", "dlinear", "lstm", "deepar"]
    for role in order:
        if role not in agg["calib_np80"]:
            continue
        rows.append(
            f"| {LABEL_BENCH.get(role, role)} | {ms(agg['calib_np80'][role], 1)} "
            f"| {ms(agg['calib_np90'][role], 1)} | {ms(agg['calib_ece'][role], 2)} "
            f"| {ms(agg['calib_cp80'][role], 1)} | {ms(agg['calib_cp90'][role], 1)} "
            f"| {ms(agg['calib_cece'][role], 2)} | {ms(agg['calib_cw90'][role], 1)} |")
    return "\n".join(rows)


def _closedloop_rows(agg, roles, labels, metric_keys):
    """ردیف‌های مشترک محورهای تخصیص/پیش‌بین: viol% و cost و ..."""
    rows = []
    for role in roles:
        if role not in agg.get(metric_keys[0], {}):
            continue
        cells = [ms(agg[metric_keys[0]][role], 2),
                 f"{agg[metric_keys[1]][role]['mean']:.1f}" if agg[metric_keys[1]].get(role) else "—",
                 ms(agg[metric_keys[2]][role], 0)]
        if len(metric_keys) > 3:
            cells.append(ms(agg[metric_keys[3]][role], 2))
        if len(metric_keys) > 4:
            cells.append(ms(agg[metric_keys[4]][role], 2))
        rows.append(f"| {labels.get(role, role)} | " + " | ".join(cells) + " |")
    return rows


def table_allocator(data: dict, agg: dict):
    rows = ["| Controller | Violations % | (count) | Cost | Avg. replicas | Actions/h |",
            "|---|---|---|---|---|---|"]
    rows += _closedloop_rows(
        agg, ROLES_ALLOC, LABEL_ALLOC,
        ["alloc_viol", "alloc_count", "alloc_cost", "alloc_replicas", "alloc_actions"])
    return "\n".join(rows)


def table_forecaster(agg: dict):
    rows = ["| Forecaster (same allocator) | Violations % | (count) | Cost | Actions/h |",
            "|---|---|---|---|---|"]
    labels = {"ours": "Proposed (WGAN-GP)", "ablation": "Ablation (no WGAN)",
              "lstm": "LSTM", "bilstm": "BiLSTM", "lstm_quantile": "LSTM-Quantile"}
    rows += _closedloop_rows(agg, ROLES_FORE, labels,
                             ["fore_viol", "fore_count", "fore_cost", "fore_actions"])
    return "\n".join(rows)


def table_boot(agg: dict):
    rows = ["| Boot delay | Controller | Violations % | Cost |",
            "|---|---|---|---|"]
    labels = {"prop_1step": "Proposed 1-step", "prop_12step": "Proposed 12-step",
              "hpa": "Reactive HPA (θ* val-tuned)"}
    for b in ("boot=0", "boot=1", "boot=2"):
        for role in ROLES_BOOT:
            k = f"{b}|{role}"
            if k not in agg["boot_viol"]:
                continue
            rows.append(f"| {b.split('=')[1]} | {labels.get(role, role)} "
                        f"| {ms(agg['boot_viol'][k], 2)} | {ms(agg['boot_cost'][k], 0)} |")
    return "\n".join(rows)


def table_energy(agg: dict):
    rows = ["| Policy | Energy kWh | Avg power W | Viol % | Wakes | Sav. vs always-on % "
            "| Sav. vs re-cons % | E/E_rpm | Δviol vs rpm pp |",
            "|---|---|---|---|---|---|---|---|---|"]
    for role in ROLES_ENERGY:
        if role not in agg["en_kwh"]:
            continue
        rows.append(
            f"| {role} | {ms(agg['en_kwh'][role], 2)} | {ms(agg['en_pow'][role], 1)} "
            f"| {ms(agg['en_viol'][role], 2)} | {agg['en_wakes'][role]['mean']:.1f} "
            f"| {ms(agg['en_sav_ao'][role], 1)} | {ms(agg['en_sav_rc'][role], 1)} "
            f"| {ms(agg['en_ratio_rpm'][role], 3)} | {ms(agg['en_dviol_rpm'][role], 2)} |")
    return "\n".join(rows)


def table_latency(agg: dict):
    rows = ["| Metric | mean±std over seeds |", "|---|---|"]
    items = [("Forward d128 mean ms", "lat_g128_mean", 2), ("Forward d128 p95 ms", "lat_g128_p95", 2),
             ("Forward d64 mean ms", "lat_g64_mean", 2), ("Forward LSTM mean ms", "lat_lstm_mean", 2),
             ("End-to-end decision mean ms", "lat_e2e_mean", 2),
             ("End-to-end decision p95 ms", "lat_e2e_p95", 2),
             ("End-to-end decision p99 ms", "lat_e2e_p99", 2),
             ("Peak RSS MB", "lat_rss", 1), ("Training epochs", "lat_epochs", 0),
             ("Training total min", "lat_train_min", 1)]
    for label, key, nd in items:
        if key in agg:
            rows.append(f"| {label} | {ms(agg[key], nd)} |")
    return "\n".join(rows)


# ----------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="تجمیع چند seed به جدول‌های مقاله")
    ap.add_argument("--base", default="/home/z/my-project/upload",
                    help="پوشهٔ پایه؛ هر seed یک زیرپوشه یا فایل‌های <seed>_*.json")
    ap.add_argument("--seeds", required=True, help="جداشده با کاما: seed7,seed2026,seed42")
    ap.add_argument("--out", default="/home/z/my-project/download/paper/tables_seedagg")
    args = ap.parse_args()
    seeds = [s.strip() for s in args.seeds.split(",") if s.strip()]
    os.makedirs(args.out, exist_ok=True)
    warnings = []

    data = {s: load_seed(args.base, s, warnings) for s in seeds}
    agg = {}

    # ---- Table II (benchmarks)
    for metric, jkey in (("bench_rmse", "RMSE"), ("bench_mape", "MAPE_%"),
                         ("bench_wape", "WAPE_%"), ("bench_cov", "P90_coverage_%")):
        d = {}
        for role2 in ROLES_BENCH:
            cells = {}
            for s in seeds:
                b = data[s].get("bench", {}).get(role2)
                if b and b.get(jkey):
                    try:
                        cells[s] = float(b[jkey])
                    except ValueError:
                        pass
            if cells:
                d[role2] = collect(cells)
        agg[metric] = d

    # ---- Calibration
    calib_specs = [
        ("calib_np80", "PICP_two_sided_%", "P80"), ("calib_np90", "PICP_two_sided_%", "P90"),
        ("calib_ece", "interval_ECE_%", None),
        ("calib_cp80", "PICP_test_conformal_%", "P80"), ("calib_cp90", "PICP_test_conformal_%", "P90"),
        ("calib_cece", "interval_ECE_test_conformal_%", None),
        ("calib_cw90", "width_test_conformal_relative_%", "P90"),
    ]
    for out_key, sub, leaf in calib_specs:
        d = {}
        for s in seeds:
            cal = data[s].get("calib", {})
            for role, v in cal.items():
                val = key_at(v, sub) if leaf is None else key_at(v, sub, leaf)
                if val is not None:
                    d.setdefault(role, {})[s] = float(val)
        agg[out_key] = {role: collect(cells) for role, cells in d.items()}

    # ---- Closed-loop (allocator + forecaster)
    cl_specs = [
        ("alloc_viol", "alloc", "SLO_violation_%", ROLES_ALLOC),
        ("alloc_count", "alloc", "violations", ROLES_ALLOC),
        ("alloc_cost", "alloc", "total_cost", ROLES_ALLOC),
        ("alloc_replicas", "alloc", "avg_replicas", ROLES_ALLOC),
        ("alloc_actions", "alloc", "actions_per_hour", ROLES_ALLOC),
        ("fore_viol", "fore", "SLO_violation_%", ROLES_FORE),
        ("fore_count", "fore", "violations", ROLES_FORE),
        ("fore_cost", "fore", "total_cost", ROLES_FORE),
        ("fore_actions", "fore", "actions_per_hour", ROLES_FORE),
    ]
    for out_key, branch, metric, roles in cl_specs:
        d = {}
        for s in seeds:
            cl = data[s].get("closedloop", {})
            for role in roles:
                v = key_at(cl, branch, role, metric)
                if v is not None:
                    d.setdefault(role, {})[s] = float(v)
        agg[out_key] = {role: collect(cells) for role, cells in d.items()}

    # theta* و k* به تفکیک seed
    agg["theta_star_per_seed"] = {s: data[s].get("closedloop", {}).get("theta_star_val")
                                  for s in seeds}
    agg["k_star_per_seed"] = {s: data[s].get("closedloop", {}).get("k_star_val")
                              for s in seeds}

    # ---- Boot axis
    bv, bc = {}, {}
    for s in seeds:
        for b, ctrl in data[s].get("boot", {}).items():
            for role, v in ctrl.items():
                k = f"{b}|{role}"
                if v.get("SLO_violation_%") is not None:
                    bv.setdefault(k, {})[s] = float(v["SLO_violation_%"])
                if v.get("total_cost") is not None:
                    bc.setdefault(k, {})[s] = float(v["total_cost"])
    agg["boot_viol"] = {k: collect(d) for k, d in bv.items()}
    agg["boot_cost"] = {k: collect(d) for k, d in bc.items()}

    # ---- Energy
    en_specs = [
        ("en_kwh", "energy_kwh"), ("en_pow", "avg_power_w"), ("en_viol", "SLO_violation_%"),
        ("en_wakes", "wake_transitions"), ("en_sav_ao", "energy_saving_vs_alwayson_%"),
        ("en_sav_rc", "energy_saving_vs_reactive_consolidation_%"),
        ("en_ratio_rpm", "energy_ratio_vs_reactive_power_machine"),
        ("en_dviol_rpm", "violation_gap_pp_vs_reactive_power_machine"),
    ]
    for out_key, metric in en_specs:
        d = {}
        for s in seeds:
            pol = key_at(data[s], "energy", "policies") or {}
            for role in ROLES_ENERGY:
                v = key_at(pol, role, metric)
                if v is not None:
                    d.setdefault(role, {})[s] = float(v)
        agg[out_key] = {role: collect(cells) for role, cells in d.items()}
    agg["energy_series_per_seed"] = {s: key_at(data[s], "energy", "series") for s in seeds}
    agg["energy_config_per_seed"] = {s: key_at(data[s], "energy", "config") for s in seeds}

    # ---- Latency
    lat_specs = [
        ("lat_g128_mean", "forward_gen128", "mean_ms"), ("lat_g128_p95", "forward_gen128", "p95_ms"),
        ("lat_g64_mean", "forward_gen64", "mean_ms"), ("lat_lstm_mean", "forward_lstm", "mean_ms"),
        ("lat_e2e_mean", "end_to_end_decision", "mean_ms"),
        ("lat_e2e_p95", "end_to_end_decision", "p95_ms"),
        ("lat_e2e_p99", "end_to_end_decision", "p99_ms"),
    ]
    for out_key, sub, leaf in lat_specs:
        d = {s: key_at(data[s], "latency", sub, leaf) for s in seeds}
        d = {s: float(v) for s, v in d.items() if v is not None}
        if d:
            agg[out_key] = collect(d)
    for out_key, path in (("lat_rss", ("latency", "peak_rss_mb")),
                          ("lat_epochs", ("latency", "training", "epochs")),
                          ("lat_train_min", ("latency", "training", "total_min"))):
        d = {s: key_at(data[s], *path) for s in seeds}
        d = {s: float(v) for s, v in d.items() if v is not None}
        if d:
            agg[out_key] = collect(d)

    # ---- Protocol (data_summary یکسان؟)
    agg["protocol_per_seed"] = {s: {
        "source": key_at(data[s], "data", "source"),
        "n_slots_total": key_at(data[s], "data", "n_slots_total"),
        "n_windows": key_at(data[s], "data", "n_windows"),
        "features": key_at(data[s], "data", "features"),
        "cpu_util_scale": key_at(data[s], "data", "scale_stats", "cpu_util"),
    } for s in seeds}

    # ------------------------------------------------ خروجی
    with open(os.path.join(args.out, "agg_numbers.json"), "w", encoding="utf-8") as f:
        json.dump({"seeds": seeds, "aggregate": agg, "warnings": warnings}, f,
                  indent=2, ensure_ascii=False, default=str)

    rep = [f"# Multi-seed aggregate ({', '.join(seeds)})\n"]
    rep.append("## Table II — Forecast accuracy (mean ± std over seeds)\n")
    rep.append(table_benchmark(data, agg) + "\n")
    rep.append("## Calibration (native vs conformal-on-val, test eval)\n")
    rep.append(table_calibration(data, agg) + "\n")
    rep.append("## Allocator axis (closed-loop factorial)\n")
    rep.append(table_allocator(data, agg) + "\n")
    rep.append("## Forecaster axis\n")
    rep.append(table_forecaster(agg) + "\n")
    rep.append("## Boot-delay sensitivity (checkpoint-matched)\n")
    rep.append(table_boot(agg) + "\n")
    rep.append("## Energy-aware fleet evaluation\n")
    rep.append(table_energy(agg) + "\n")
    rep.append("## Latency (per-decision, CPU)\n")
    rep.append(table_latency(agg) + "\n")
    rep.append("## Protocol per seed\n```json\n"
               + json.dumps(agg["protocol_per_seed"], indent=2, ensure_ascii=False)
               + "\n```\n")
    if warnings:
        rep.append("## هشدارها\n" + "\n".join(f"- {w}" for w in warnings) + "\n")
    with open(os.path.join(args.out, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(rep))

    # چاپ خلاصه
    print(f"[agg] seeds={seeds} → {args.out}")
    for w in warnings:
        print(" ", w)
    print("\n" + table_benchmark(data, agg))
    print("\n" + table_allocator(data, agg))
    print("\n" + table_energy(agg))


if __name__ == "__main__":
    main()
