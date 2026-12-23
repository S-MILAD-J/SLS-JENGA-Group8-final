import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jrepro.checkpoints import CheckpointError, check_predictor_report, inspect_adapter, inspect_predictor  # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictor", required=True)
    ap.add_argument("--adapters", nargs="*", default=[])
    ap.add_argument("--num_layers", type=int, default=32)
    ap.add_argument("--pin", action="store_true")
    ap.add_argument("--report", default=None, help="write the JSON report here")
    a = ap.parse_args()
    out = {"predictor": None, "adapters": {}}
    ok = True
    try:
        rep, _, _ = inspect_predictor(a.predictor, a.num_layers)
        out["predictor"] = rep
        check_predictor_report(rep, a.num_layers)
        print(f"OK   predictor {rep['predictor_dir']}\n     predictor.pth sha256 {rep['predictor_pth_sha256']}\n"
              f"     pruned_config sha256 {rep['pruned_config_sha256']}\n     tensors {rep['tensor_count']} "
              f"(weights {rep['weight_tensors']}, biases {rep['bias_tensors']}), parameters {rep['parameter_count']:,}"
              f", dtypes {rep['dtypes']}, pin_verified={rep['pin_verified']}")
    except CheckpointError as e:
        ok = False
        print(f"FAIL predictor: {e}")
    for d in a.adapters:
        try:
            rep, _ = inspect_adapter(d)
            out["adapters"][os.path.realpath(d)] = rep
            exp = 2 * 4 * a.num_layers
            flag = "OK  " if rep["lora_tensor_count"] == exp and rep["r"] == 8 else "WARN"
            if flag != "OK  ":
                ok = False
            print(f"{flag} adapter {d}\n     r={rep['r']} alpha={rep['lora_alpha']} targets={rep['target_modules']} "
                  f"lora tensors {rep['lora_tensor_count']} (expected {exp}), params {rep['lora_parameter_count']:,}, "
                  f"non-LoRA tensors {len(rep['non_lora_tensors'])}, state sha256 {rep['state_sha256']}")
            if rep["extra_files_not_loaded_by_peft"]:
                print(f"     NOTE extra weight files not loaded by PeftModel (as in the authors' ppl.py): "
                      f"{rep['extra_files_not_loaded_by_peft']}")
        except Exception as e:      # noqa: BLE001
            ok = False
            print(f"FAIL adapter {d}: {e}")
    if a.report:
        os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
        with open(a.report, "w") as f:
            json.dump(out, f, indent=2, default=str)
    if a.pin and ok:
        pin = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs",
                           "pinned_checkpoints.json")
        if os.path.exists(pin):
            sys.exit(f"{pin} exists; not overwriting (delete it deliberately if the checkpoints really changed)")
        p = out["predictor"]
        data = {"predictor": {"llama2-7b-released": {k: p[k] for k in ("predictor_pth_sha256", "pruned_config_sha256",
                                                                        "tensor_count", "parameter_count", "state_sha256")}},
                "adapter": {k: {"state_sha256": v["state_sha256"], "files": v["files"]} for k, v in out["adapters"].items()}}
        with open(pin, "w") as f:
            json.dump(data, f, indent=2)
        print(f"pinned -> {pin}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
