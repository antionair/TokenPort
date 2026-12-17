"""Build the E1 pilot plan and analyze paired run summaries."""
# TokenPort (antionair), E1 contribution by Deepf1sh233. See E1_DEMO.md.
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
import argparse
import json
import math
import re
import statistics
from collections import defaultdict

N_VALUES = 1_000_000
MICRO_BATCH = 2
SEQ_LEN = 1000
TOKENS_PER_MICRO_BATCH = MICRO_BATCH * SEQ_LEN
FIXED = {
    "d_model": 1024, "layers": 36, "heads": 16, "ff_mult": 4,
    "pkm_layer": 18, "pkm_heads": 4, "top_k": 8, "d_query": 64,
    "pkm_dv": 512, "lr": 3e-4, "value_lr_mult": 5.0,
    "eval_batches": 8, "log_every": 25,
}
INPUTS = {"train_slice", "eval_in_domain", "eval_domain", "metadata", "qa"}
SCHEMES = {"8k": (4736, 8000, 4), "128k": (296, 128000, 64)}
ARMS = (
    ("A", "real", "cpu", "8k"),
    ("B", "real", "cuda", "8k"),
    ("C", "real", "cpu", "128k"),
    ("D", "real", "cuda", "128k"),
    ("B0", "cross-sequence", "cuda", "8k"),
    ("D0", "cross-sequence", "cuda", "128k"),
)
FIELDS = (
    "schema_version", "seed", "control", "values_device", "micro_batch", "seq_len",
    "grad_accum", "tokens_per_step", "consumed_tokens", "steps", "n_values",
    "mean_relative_displacement_all", "mean_coherence", "eligible_rows",
)
METRICS = ("mean_relative_displacement_all", "mean_coherence")
CONTRASTS = (
    ("primary_(D-D0)-(B-B0)", {"D": 1, "D0": -1, "B": -1, "B0": 1}),
    ("D-B", {"D": 1, "B": -1}), ("C-A", {"C": 1, "A": -1}),
    ("B-A", {"B": 1, "A": -1}), ("D-C", {"D": 1, "C": -1}),
    ("device_x_batch_(D-C)-(B-A)", {"D": 1, "C": -1, "B": -1, "A": 1}),
    ("B-B0", {"B": 1, "B0": -1}), ("D-D0", {"D": 1, "D0": -1}),
)


def plan(seeds):
    if not seeds or any(type(s) is not int for s in seeds):
        raise ValueError("seeds must be nonempty integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate seed")
    if any(not 0 <= s <= 2**32 - 1 for s in seeds):
        raise ValueError("seed must be in [0, 2**32-1]")
    runs = []
    for seed in seeds:
        for arm, control, device, batch in ARMS:
            steps, tokens_per_step, grad_accum = SCHEMES[batch]
            params = {
                **{"--" + key.replace("_", "-"): value for key, value in FIXED.items()},
                "--value-update-ledger": True,
                "--e1-control": control,
                "--pkm-values-device": device,
                "--micro-batch": MICRO_BATCH,
                "--seq-len": SEQ_LEN,
                "--grad-accum": grad_accum,
                "--train-tokens": 37_888_000,
                "--n-values": N_VALUES,
                "--device": "cuda",
                "--seed": seed,
            }
            runs.append({
                "seed": seed, "arm": arm, "control": control,
                "values_device": device, "model_device": "cuda", "n_values": N_VALUES,
                "tokens_per_step": tokens_per_step, "steps": steps,
                "consumed_tokens": steps * tokens_per_step, "parameters": params,
            })
    return {
        "schema_version": 1, "kind": "e1_experiment_plan",
        "fixed": {"N": N_VALUES, "micro_batch": MICRO_BATCH, "seq_len": SEQ_LEN,
                  "tokens_per_micro_batch": TOKENS_PER_MICRO_BATCH,
                  "tokens_per_run": 37_888_000},
        "seeds": list(seeds), "runs": runs,
        "note": "Parameter differences only; not complete training commands. No training executed.",
    }


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def load_groups(paths):
    groups = defaultdict(dict)
    data_hashes = None
    for path in paths:
        with open(path, encoding="utf-8") as stream:
            row = json.load(stream, parse_constant=lambda x: (_ for _ in ()).throw(
                ValueError("non-finite JSON number: " + x)))
        if not isinstance(row, dict):
            raise ValueError(f"{path}: expected a summary object")
        missing = set(FIELDS) - row.keys()
        if missing:
            raise ValueError(f"{path}: missing fields {sorted(missing)}")
        if type(row["schema_version"]) is not int or row["schema_version"] != 1:
            raise ValueError(f"{path}: schema_version must equal integer 1")
        if type(row["seed"]) is not int or not 0 <= row["seed"] <= 2**32 - 1:
            raise ValueError(f"{path}: seed must be integer in [0, 2**32-1]")
        if row["control"] not in ("real", "cross-sequence"):
            raise ValueError(f"{path}: invalid control")
        if row["values_device"] not in ("cpu", "cuda"):
            raise ValueError(f"{path}: invalid values_device")
        if type(row["n_values"]) is not int or row["n_values"] != N_VALUES:
            raise ValueError(f"{path}: n_values must equal {N_VALUES}")
        if row.get("model_device") != "cuda":
            raise ValueError(f"{path}: E1 requires a CUDA model")
        for key, expected_value in FIXED.items():
            if not finite_number(row.get(key)) or row[key] != expected_value:
                raise ValueError(f"{path}: {key} must equal {expected_value}")
        hashes = row.get("input_sha256")
        if (not isinstance(hashes, dict) or hashes.keys() != INPUTS
                or any(not isinstance(h, str) or not re.fullmatch("[a-f0-9]{64}", h)
                       for h in hashes.values())):
            raise ValueError(f"{path}: missing or invalid input SHA256")
        if data_hashes is None:
            data_hashes = hashes
        elif data_hashes != hashes:
            raise ValueError(f"{path}: input SHA256 mismatch across E1 runs")
        if (type(row.get("cursor")) is not int or row["cursor"] != 37_925_888
                or type(row.get("train_length")) is not int or row["train_length"] != 152_000_000):
            raise ValueError(f"{path}: unexpected training data length or cursor")
        arm = next((a for a, c, d, b in ARMS
                    if c == row["control"] and d == row["values_device"]
                    and SCHEMES[b][1] == row["tokens_per_step"]), None)
        if arm is None:
            raise ValueError(f"{path}: invalid arm configuration")
        if arm in groups[row["seed"]]:
            raise ValueError(f"duplicate arm {arm} for seed {row['seed']}")
        batch = next(b for b, values in SCHEMES.items() if values[1] == row["tokens_per_step"])
        steps, tokens, accum = SCHEMES[batch]
        expected = {"micro_batch": MICRO_BATCH, "seq_len": SEQ_LEN,
                    "grad_accum": accum, "tokens_per_step": tokens,
                    "steps": steps, "consumed_tokens": steps * tokens}
        for key, value in expected.items():
            if type(row[key]) is not int or row[key] != value:
                raise ValueError(f"{path}: {key} must equal {value}")
        if type(row["eligible_rows"]) is not int or not 0 <= row["eligible_rows"] <= N_VALUES:
            raise ValueError(f"{path}: invalid eligible_rows")
        displacement = row["mean_relative_displacement_all"]
        coherence = row["mean_coherence"]
        if not finite_number(displacement) or displacement < 0:
            raise ValueError(f"{path}: displacement must be finite and nonnegative")
        if coherence is not None and (not finite_number(coherence) or not 0 <= coherence <= 1):
            raise ValueError(f"{path}: coherence must be finite in [0,1] or null")
        if (coherence is None) != (row["eligible_rows"] == 0):
            raise ValueError(f"{path}: null coherence requires exactly zero eligible rows")
        groups[row["seed"]][arm] = row
    expected_arms = {arm for arm, *_ in ARMS}
    for seed, arms in groups.items():
        if set(arms) != expected_arms:
            raise ValueError(f"seed {seed}: expected exactly six arms, got {sorted(arms)}")
    if not groups:
        raise ValueError("at least one summary file required")
    return groups


def analyze(paths):
    groups = load_groups(paths)
    analysis = {}
    for metric in METRICS:
        contrasts = {}
        for name, weights in CONTRASTS:
            differences, unavailable = [], []
            for seed, arms in sorted(groups.items()):
                values = [arms[arm][metric] for arm in weights]
                if any(value is None for value in values):
                    unavailable.append(seed)
                    differences.append(None)
                else:
                    differences.append(math.fsum(weight * arms[arm][metric]
                                                 for arm, weight in weights.items()))
            contrasts[name] = {
                "seeds": sorted(groups), "seed_differences": differences,
                "unavailable_seeds": unavailable, "n": len(groups) - len(unavailable),
                "mean": None if unavailable else statistics.mean(differences),
                "sample_sd": (statistics.stdev(differences)
                              if not unavailable and len(groups) >= 2 else None),
            }
        analysis[metric] = contrasts
    per_seed = [
        {"seed": seed, "arms": {arm: {key: row[key] for key in (*METRICS, "eligible_rows")}
                                for arm, row in sorted(arms.items())}}
        for seed, arms in sorted(groups.items())
    ]
    return {"schema_version": 1, "per_seed": per_seed, "analysis": analysis, "interpretation": [
        "mean_coherence contrasts are exploratory only.",
        "No significance decision or claim of coherence, learning, or equivalence.",
        "Three-seed pilot cannot confirm; effect threshold and power data are unspecified.",
        "Externally verify data provenance, frozen code/config/hash, and machine.",
    ]}


def main(argv=None):
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    plan_parser = subparsers.add_parser("plan")
    plan_parser.add_argument("--seeds", nargs="+", type=int, required=True)
    analyze_parser = subparsers.add_parser("analyze")
    analyze_parser.add_argument("files", nargs="+")
    args = parser.parse_args(argv)
    try:
        result = plan(args.seeds) if args.command == "plan" else analyze(args.files)
    except (ValueError, OSError, json.JSONDecodeError) as error:
        parser.error(str(error))
    print(json.dumps(result, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
