import argparse
import csv
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jrepro.runlog import read_run  # noqa: E402
from jrepro.stats import describe, fmt  # noqa: E402

COMPAT_KEYS = [
    ("upstream.jenga_src_sha256", lambda m: m.get("upstream", {}).get("jenga_src_sha256")),
    ("upstream.commit", lambda m: m.get("upstream", {}).get("commit")),
    ("gpu", lambda m: m.get("software", {}).get("gpu_name")),
    ("torch", lambda m: m.get("software", {}).get("torch")),
    ("transformers", lambda m: m.get("software", {}).get("transformers")),
    ("flash_attn", lambda m: m.get("software", {}).get("flash_attn")),
    ("peft", lambda m: m.get("software", {}).get("peft")),
]


def load_selection(path):
    root = os.environ.get("RUNS_ROOT", "")
    out = []
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                out.append(line if os.path.isabs(line) else os.path.join(root, line))
    if len(set(out)) != len(out):
        raise SystemExit("selection lists a run twice")
    return out


def split_runs(paths):
    ok, excluded = [], []
    for p in paths:
        if not os.path.isdir(p):
            excluded.append({"dir": p, "status": "missing"})
            continue
        r = read_run(p)
        st = r.get("status", {}).get("status", "unknown")
        if st == "completed" and "metrics" in r:
            ok.append(r)
        else:
            excluded.append({"dir": p, "status": st, "error": r.get("status", {}).get("error"),
                             "name": r.get("manifest", {}).get("name")})
    return ok, excluded


def check_compat(runs, allow):
    warnings = []
    for key, fn in COMPAT_KEYS:
        vals = {fn(r["manifest"]) for r in runs}
        if len(vals) > 1:
            warnings.append(f"incompatible {key}: {sorted(map(str, vals))}")
    pred = {(r["manifest"].get("model") or {}).get("predictor", {}).get("predictor_pth_sha256")
            for r in runs if (r["manifest"].get("model") or {}).get("method") == "jenga"
            and (r["manifest"].get("model") or {}).get("model_family") == "llama"}
    if len(pred) > 1:
        warnings.append(f"different predictor checkpoints: {pred}")
    if warnings and not allow:
        raise SystemExit("compatibility check failed:\n  " + "\n  ".join(warnings) +
                         "\n(use --allow_incompatible to override; warnings will be shown in the report)")
    return warnings


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)



def agg_bench(runs, excluded_all):
    BENCH = ["alloc_after_forward_GiB", "peak_alloc_step_GiB", "peak_reserved_step_GiB", "reserved_after_step_GiB",
             "wall_ms", "authors_total_ms", "event_total_ms", "forward_ms", "backward_ms", "optimizer_ms",
             "throughput_tokens_per_s_wall"]
    groups = defaultdict(lambda: defaultdict(dict))
    for r in runs:
        m, c = r["metrics"], r["manifest"]["config"]
        inputs = r["manifest"].get("inputs", {}).get("tokens_sha256")
        g = (c["stage"], m["purpose"], m["model_tag"], m["seq_len"], bool(m["grad_ckpt"]), inputs)
        variant = m["method"] if m["method"] != "jenga" else (
            "jenga" + ("" if m["policy"] == "fixed" and abs(m["sparse"] - 0.4) < 1e-9 else
                       f"-{m['policy']}" + ("" if m["policy"] != "fixed" else f"-s{m['sparse']:.4f}")))
        if m["trial"] in groups[g][variant]:
            raise SystemExit(f"duplicate trial {m['trial']} for {g} {variant}")
        groups[g][variant][m["trial"]] = m

    fails = defaultdict(list)
    for e in excluded_all:
        r = read_run(e["dir"]) if os.path.isdir(e["dir"]) else {}
        c = r.get("manifest", {}).get("config")
        if c and "purpose" in c:
            fails[(c["stage"], c["purpose"], c["model_tag"], c["seq_len"], bool(c.get("grad_ckpt")))].append(
                (c["method"], c.get("trial"), e["status"]))
    rows, out = [], []
    for g, variants in sorted(groups.items(), key=lambda kv: str(kv[0])):
        stage, purpose, model, L, gc, _ = g
        gfails = fails.get(g[:5], [])
        lora_oom = any(meth == "lora" for meth, _, st in gfails)
        block = {"stage": stage, "purpose": purpose, "model": model, "seq_len": L, "grad_ckpt": gc,
                 "inputs_sha256": g[5], "failed_or_oom_runs": gfails, "variants": {}}
        for v, trials in sorted(variants.items()):
            d = {k: describe([trials[t][k] for t in sorted(trials) if k in trials[t]]) for k in BENCH}
            d["trials"] = sorted(trials)
            if "lora" in variants and v != "lora" and not lora_oom:
                lt = variants["lora"]
                common = sorted(set(trials) & set(lt))
                d["memory_reduction_vs_lora_pct_alloc_after_forward"] = describe(
                    [100 * (1 - trials[t]["alloc_after_forward_GiB"] / lt[t]["alloc_after_forward_GiB"]) for t in common])
                d["memory_reduction_vs_lora_pct_peak_reserved"] = describe(
                    [100 * (1 - trials[t]["peak_reserved_step_GiB"] / lt[t]["peak_reserved_step_GiB"]) for t in common])
                d["speedup_vs_lora_wall"] = describe([lt[t]["wall_ms"] / trials[t]["wall_ms"] for t in common])
                d["speedup_vs_lora_authors_total"] = describe(
                    [lt[t]["authors_total_ms"] / trials[t]["authors_total_ms"] for t in common])
                d["paired_trials"] = common
            elif v != "lora":
                d["comparison_note"] = "no LoRA baseline (missing or OOM): no reduction / speedup reported"
            block["variants"][v] = d
            row = {"stage": stage, "purpose": purpose, "model": model, "seq_len": L, "grad_ckpt": gc, "variant": v,
                   "n_trials": len(trials)}
            for k in BENCH:
                row[k + "_mean"] = d[k].get("mean")
                row[k + "_sd"] = d[k].get("sd")
            for k in ("memory_reduction_vs_lora_pct_alloc_after_forward", "memory_reduction_vs_lora_pct_peak_reserved",
                      "speedup_vs_lora_wall", "speedup_vs_lora_authors_total"):
                if k in d:
                    row[k + "_mean"], row[k + "_sd"] = d[k].get("mean"), d[k].get("sd")
            rows.append(row)
        out.append(block)
    md = ["| stage | purpose | model | L | gc | variant | n | after-fwd GiB | peak alloc GiB | peak reserved GiB | "
          "wall ms/step | tok/s | mem. red. vs LoRA (after-fwd) | speedup vs LoRA (wall) |", "|" + "---|" * 14]
    for b in out:
        for v, d in b["variants"].items():
            md.append(f"| {b['stage']} | {b['purpose']} | {b['model']} | {b['seq_len']} | {b['grad_ckpt']} | {v} | "
                      f"{len(d['trials'])} | {fmt(d['alloc_after_forward_GiB'], 2)} | {fmt(d['peak_alloc_step_GiB'], 2)} | "
                      f"{fmt(d['peak_reserved_step_GiB'], 2)} | {fmt(d['wall_ms'], 1)} | "
                      f"{fmt(d['throughput_tokens_per_s_wall'], 0)} | "
                      f"{fmt(d.get('memory_reduction_vs_lora_pct_alloc_after_forward'), 1) if v != 'lora' else '-'} | "
                      f"{fmt(d.get('speedup_vs_lora_wall'), 3) if v != 'lora' else '-'} |")
        if b["failed_or_oom_runs"]:
            md.append(f"| | | | | | failed/OOM: {b['failed_or_oom_runs']} | | | | | | | | |")
    return {"groups": out}, rows, md


def agg_ppl(runs):
    rows = []
    for r in runs:
        m, c = r["metrics"], r["manifest"]["config"]
        rows.append({"stage": c["stage"], "name": c["name"], "adapter_origin": m["adapter_origin"],
                     "data": r["manifest"].get("inputs", {}).get("artifact") or r["manifest"].get("inputs", {}).get("raw_bin"),
                     "data_sha256": r["manifest"].get("inputs", {}).get("tokens_sha256") or r["manifest"].get("inputs", {}).get("sha256"),
                     "seq_len": m["seq_len"], "stride": m["stride"], "ppl": m["ppl_exp"],
                     "ppl_authors_formula": m["ppl_authors_formula"], "loss": m["val_loss"], "windows": m["n_windows"],
                     "tokens_scored": m["tokens_scored"], "adapter_sha256": (r["manifest"].get("adapter") or {}).get("state_sha256"),
                     "experiment_id": r["manifest"]["experiment_id"]})
    rows.sort(key=lambda x: (x["stage"], x["data"] or "", x["seq_len"], x["name"]))
    md = ["| stage | data | L | adapter | PPL | loss | windows | tokens scored |", "|---|---|---|---|---|---|---|---|"]
    for x in rows:
        md.append(f"| {x['stage']} | {x['data']} | {x['seq_len']} | {x['name']} ({x['adapter_origin']}) | "
                  f"{x['ppl']:.4f} | {x['loss']:.5f} | {x['windows']} | {x['tokens_scored']} |")
    return {"rows": rows}, rows, md


def agg_finetune(runs, ppl_runs):
    ft = {}
    for r in runs:
        ft[r["manifest"]["experiment_id"]] = r
    ppl_by_ft = defaultdict(list)
    for p in ppl_runs:
        ar = (p["manifest"].get("adapter_run") or {}).get("experiment_id")
        if ar:
            ppl_by_ft[ar].append(p)
    table = defaultdict(dict)
    problems = []
    for eid, r in ft.items():
        m = r["metrics"]
        rec = {"experiment_id": eid, "train_loss_mean": m["final_train_loss_mean"], "loss_last50": m["mean_loss_last_50"],
               "step_time_s": m["mean_step_time_s_excl_first5"], "peak_reserved_GiB": m["finetune_peak_reserved_GiB_gradckpt"],
               "lora_init": m["lora_init_sha256"], "order": m["sample_order_sha256"], "seq_len": m["seq_len"],
               "predictor_sha256": m.get("predictor_sha256"),
               "jenga_mlp_mode": r["manifest"].get("config", {}).get("jenga_mlp_mode"),
               "train_data": r["manifest"].get("inputs", {}).get("tokens_sha256"),
               "retention_mean": (m.get("retention") or {}).get("mean_retention"),
               "retention": m.get("retention")}
        for p in ppl_by_ft.get(eid, []):
            key = f"ppl_{p['manifest']['config']['stage']}_L{p['metrics']['seq_len']}"
            if key in rec:
                problems.append(f"two PPL runs for {eid} {key}")
            rec[key] = p["metrics"]["ppl_exp"]
        if m["seed"] in table[m["label"]]:
            problems.append(f"duplicate {m['label']} seed {m['seed']}")
        table[m["label"]][m["seed"]] = rec

    seeds = sorted({s for v in table.values() for s in v})
    for s in seeds:
        recs = {lab: v[s] for lab, v in table.items() if s in v}
        for fld in ("lora_init", "order", "train_data", "seq_len"):
            vals = {str(x[fld]) for x in recs.values()}
            if len(vals) > 1:
                problems.append(f"seed {s}: {fld} differs between methods {vals}")
        modes = {x["jenga_mlp_mode"] for lab, x in recs.items() if lab != "lora"}
        if len(modes) > 1:
            problems.append(f"seed {s}: Jenga runs use different MLP variants {modes} (do not mix)")
        preds = {x["predictor_sha256"] for lab, x in recs.items() if lab != "lora"}
        if len(preds) > 1:
            problems.append(f"seed {s}: different predictor checkpoints {preds}")
    ppl_keys = sorted({k for v in table.values() for r in v.values() for k in r if k.startswith("ppl_")})
    summary = {"labels": {}, "paired": {}, "pairing_problems": problems}
    rows = []
    for lab, v in sorted(table.items()):
        summary["labels"][lab] = {k: describe([v[s].get(k) for s in sorted(v)]) for k in
                                  ppl_keys + ["train_loss_mean", "loss_last50", "step_time_s", "peak_reserved_GiB",
                                              "retention_mean"]}
        summary["labels"][lab]["seeds"] = sorted(v)
        for s in sorted(v):
            rows.append({"label": lab, "seed": s, **{k: x for k, x in v[s].items() if k != "retention"}})
    refs = [x for x in ("lora", "jenga-fixed", "jenga-fixed-matched") if x in table]
    for ref in refs:
        for lab in table:
            if lab == ref:
                continue
            common = sorted(set(table[lab]) & set(table[ref]))
            summary["paired"][f"{lab} - {ref}"] = {
                k: describe([table[lab][s][k] - table[ref][s][k] for s in common
                             if table[lab][s].get(k) is not None and table[ref][s].get(k) is not None])
                for k in ppl_keys} | {"seeds": common}
    md = ["| method | seeds | " + " | ".join(ppl_keys) + " | train loss (last 50) | retention | step s | peak reserved GiB |",
          "|" + "---|" * (6 + len(ppl_keys))]
    for lab, d in summary["labels"].items():
        md.append(f"| {lab} | {d['seeds']} | " + " | ".join(fmt(d[k], 4) for k in ppl_keys) +
                  f" | {fmt(d['loss_last50'], 4)} | {fmt(d['retention_mean'], 3)} | {fmt(d['step_time_s'], 3)} | "
                  f"{fmt(d['peak_reserved_GiB'], 2)} |")
    md += ["", "Paired differences (same seed; negative PPL difference = better than the reference):", "",
           "| comparison | seeds | " + " | ".join(ppl_keys) + " |", "|" + "---|" * (2 + len(ppl_keys))]
    for k, d in summary["paired"].items():
        md.append(f"| {k} | {d['seeds']} | " + " | ".join(
            (f"{d[p]['mean']:+.4f}" + (f" [{d[p]['min']:+.4f}, {d[p]['max']:+.4f}]" if d[p]['n'] > 1 else "") +
             f" (n={d[p]['n']})" + (f", 95% t-CI [{d[p]['ci95_low']:+.4f}, {d[p]['ci95_high']:+.4f}]"
                                    if "ci95_low" in d[p] else "")) if d[p].get("n") else "n/a" for p in ppl_keys) + " |")
    if problems:
        md += ["", "**Pairing problems:**", *[f"- {p}" for p in problems]]
    return summary, rows, md


def agg_calibration(runs):
    rows = []
    for r in runs:
        m = r["metrics"]
        rows.append({"experiment_id": r["manifest"]["experiment_id"], "seq_len": m["seq_len"], "n_chunks": m["n_chunks"],
                     "adaptive_mean_retention": m["adaptive_mean_retention"],
                     "adaptive_mean_kept_blocks": m["adaptive_mean_kept_blocks"],
                     "per_input_sd": m["adaptive"]["per_input_mean_retention"]["sd"],
                     "bound_hit_min_frac": m["adaptive"]["bound_hit_min_frac"],
                     "bound_hit_max_frac": m["adaptive"]["bound_hit_max_frac"],
                     "matched_kept_blocks": m["matched_kept_blocks"], "matched_sparse": m["matched_sparse"]})
    md = ["| L | chunks | adaptive retention | per-input SD | hit min | hit max | matched blocks | matched sparse |",
          "|---|---|---|---|---|---|---|---|"]
    for x in rows:
        md.append(f"| {x['seq_len']} | {x['n_chunks']} | {x['adaptive_mean_retention']:.4f} | {x['per_input_sd']:.4f} | "
                  f"{x['bound_hit_min_frac']:.3f} | {x['bound_hit_max_frac']:.3f} | {x['matched_kept_blocks']} | "
                  f"{x['matched_sparse']:.6f} |")
    return {"rows": rows}, rows, md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["bench", "ppl", "finetune", "calibration"], required=True)
    ap.add_argument("--select", required=True)
    ap.add_argument("--ppl_select", default=None, help="finetune: selection of the PPL runs of these adapters")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow_incompatible", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    paths = load_selection(a.select)
    runs, excluded = split_runs(paths)
    if not runs:
        raise SystemExit("no completed runs in the selection")
    warnings = check_compat(runs, a.allow_incompatible)
    if a.kind == "bench":
        summary, rows, md = agg_bench(runs, excluded)
    elif a.kind == "ppl":
        summary, rows, md = agg_ppl(runs)
    elif a.kind == "calibration":
        summary, rows, md = agg_calibration(runs)
    else:
        pruns, pex = split_runs(load_selection(a.ppl_select)) if a.ppl_select else ([], [])
        excluded += pex
        summary, rows, md = agg_finetune(runs, pruns)
    summary.update(kind=a.kind, selection_file=os.path.abspath(a.select), n_selected=len(paths),
                   n_included=len(runs), excluded=excluded, compatibility_warnings=warnings,
                   included=[r["manifest"]["experiment_id"] for r in runs])
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    write_csv(os.path.join(a.out, f"{a.kind}.csv"), rows)
    head = [f"# {a.kind} summary", "", f"Selection: `{a.select}` — {len(runs)} completed runs included, "
            f"{len(excluded)} excluded.", ""]
    if warnings:
        head += ["**Compatibility warnings:**", *[f"- {w}" for w in warnings], ""]
    tail = ["", "## Excluded runs", ""] + [f"- `{e['dir']}`: {e['status']} {e.get('error') or ''}" for e in excluded] \
        if excluded else []
    with open(os.path.join(a.out, "SUMMARY.md"), "w") as f:
        f.write("\n".join(head + md + tail) + "\n")
    print("\n".join(head + md + tail))


if __name__ == "__main__":
    main()
