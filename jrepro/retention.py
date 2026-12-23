import csv
import statistics as st


class RetentionRecorder:
    def __init__(self, policy=None):
        self.policy = policy
        self.step = 0
        self.rows = []
        self._seen = {}
        self.duplicate_calls = 0
        self.duplicate_mismatch = 0
        self.enabled = True

    def begin_step(self, step):
        self.step = int(step)

    def __call__(self, layer_idx, kept, n_blocks):
        if not self.enabled:
            return
        key = (self.step, layer_idx)
        if key in self._seen:
            self.duplicate_calls += 1
            if self._seen[key] != kept:
                self.duplicate_mismatch += 1
            return
        self._seen[key] = kept
        flag = getattr(self.policy, "last_flag", None) if self.policy is not None else None
        self.rows.append((self.step, layer_idx, kept, n_blocks, flag or ""))


    def write_csv(self, path):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "layer", "kept_blocks", "n_blocks", "bound_hit"])
            w.writerows(self.rows)

    def summary(self, min_frac=None, max_frac=None):
        if not self.rows:
            return {"n_records": 0}
        fr = [k / n for _, _, k, n, _ in self.rows]
        by_layer, by_step = {}, {}
        for s, l, k, n, _ in self.rows:
            by_layer.setdefault(l, []).append(k / n)
            by_step.setdefault(s, []).append(k / n)
        step_means = [sum(v) / len(v) for v in by_step.values()]
        n_blocks = sorted({r[3] for r in self.rows})
        out = {
            "n_records": len(self.rows),
            "n_steps": len(by_step),
            "layers": sorted(by_layer),
            "n_blocks_values": n_blocks,
            "mean_retention": sum(fr) / len(fr),
            "min_retention": min(fr),
            "max_retention": max(fr),
            "per_layer_mean": {str(l): sum(v) / len(v) for l, v in sorted(by_layer.items())},
            "per_layer_min": {str(l): min(v) for l, v in sorted(by_layer.items())},
            "per_layer_max": {str(l): max(v) for l, v in sorted(by_layer.items())},
            "per_input_mean_retention": {"mean": st.mean(step_means),
                                         "sd": st.stdev(step_means) if len(step_means) > 1 else 0.0,
                                         "min": min(step_means), "max": max(step_means)},
            "mean_kept_blocks": sum(r[2] for r in self.rows) / len(self.rows),
            "kept_blocks_histogram": _hist([r[2] for r in self.rows]),
            "bound_hit_min_frac": sum(r[4] == "min" for r in self.rows) / len(self.rows),
            "bound_hit_max_frac": sum(r[4] == "max" for r in self.rows) / len(self.rows),
            "duplicate_calls_ignored": self.duplicate_calls,
            "duplicate_calls_with_different_k": self.duplicate_mismatch,
        }
        return out


def _hist(vals):
    h = {}
    for v in vals:
        h[v] = h.get(v, 0) + 1
    return {str(k): h[k] for k in sorted(h)}
