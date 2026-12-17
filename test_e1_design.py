# TokenPort (antionair), E1 contribution by Deepf1sh233. See research/E1_DEMO.md.
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "research"))
import e1_design


class E1DesignTests(unittest.TestCase):
    def make_row(self, seed, arm, displacement=1.0, coherence=0.5, eligible=3):
        _, control, device, batch = next(item for item in e1_design.ARMS if item[0] == arm)
        steps, tokens, accum = e1_design.SCHEMES[batch]
        return {
            "schema_version": 1, "seed": seed, "control": control,
            "values_device": device, "micro_batch": 2, "seq_len": 1000,
            "grad_accum": accum, "tokens_per_step": tokens,
            "consumed_tokens": steps * tokens, "steps": steps,
            "n_values": 1_000_000,
            "model_device": "cuda", "cursor": 37_925_888, "train_length": 152_000_000,
            "d_model": 1024, "layers": 36, "heads": 16, "ff_mult": 4,
            "pkm_layer": 18, "pkm_heads": 4, "top_k": 8, "d_query": 64,
            "pkm_dv": 512, "lr": 0.0003, "value_lr_mult": 5.0,
            "eval_batches": 8, "log_every": 25,
            "input_sha256": {key: "a" * 64 for key in (
                "train_slice", "eval_in_domain", "eval_domain", "metadata", "qa")},
            "mean_relative_displacement_all": displacement,
            "mean_coherence": coherence, "eligible_rows": eligible,
        }

    def write_rows(self, directory, seeds=(1, 2)):
        paths = []
        for seed in seeds:
            for arm in ("A", "B", "C", "D", "B0", "D0"):
                path = os.path.join(directory, f"{seed}-{arm}.json")
                with open(path, "w", encoding="utf-8") as stream:
                    json.dump(self.make_row(seed, arm), stream)
                paths.append(path)
        return paths

    def test_plan_budget_and_parameters(self):
        plan = e1_design.plan([2, 1])
        self.assertEqual(len(plan["runs"]), 12)
        self.assertEqual([r["consumed_tokens"] for r in plan["runs"][:6]],
                         [37_888_000, 37_888_000, 37_888_000, 37_888_000,
                          37_888_000, 37_888_000])
        self.assertEqual([r["steps"] for r in plan["runs"][:6]],
                         [4736, 4736, 296, 296, 4736, 296])
        params = plan["runs"][0]["parameters"]
        self.assertEqual(params["--train-tokens"], 37_888_000)
        self.assertEqual(params["--n-values"], 1_000_000)
        self.assertEqual(params["--device"], "cuda")
        self.assertEqual(params["--seed"], 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            e1_design.plan([1, 1])
        for seed in (-1, 2**32):
            with self.assertRaisesRegex(ValueError, "seed"):
                e1_design.plan([seed])

    def test_known_paired_difference_and_null_exclusion(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.write_rows(directory)
            for path in paths:
                with open(path, encoding="utf-8") as stream:
                    row = json.load(stream)
                arm = os.path.basename(path).split("-")[1].split(".")[0]
                row["mean_relative_displacement_all"] = {
                    "A": 1.0, "B": 2.0, "C": 4.0, "D": 7.0,
                    "B0": 1.0, "D0": 3.0,
                }[arm]
                with open(path, "w", encoding="utf-8") as stream:
                    json.dump(row, stream)
            result = e1_design.analyze(reversed(paths))
            self.assertEqual([item["seed"] for item in result["per_seed"]], [1, 2])
            arms = result["per_seed"][0]["arms"]
            self.assertEqual(set(arms), {"A", "B", "C", "D", "B0", "D0"})
            self.assertEqual(arms["D0"]["mean_relative_displacement_all"], 3.0)
            primary = result["analysis"]["mean_relative_displacement_all"][
                "primary_(D-D0)-(B-B0)"]
            self.assertEqual(primary["seed_differences"], [3.0, 3.0])
            self.assertEqual(primary["mean"], 3.0)
            self.assertEqual(primary["sample_sd"], 0.0)
            self.assertEqual(primary["n"], 2)
            a_path = os.path.join(directory, "1-A.json")
            with open(a_path, encoding="utf-8") as stream:
                row = json.load(stream)
            row["mean_coherence"] = None
            row["eligible_rows"] = 0
            with open(a_path, "w", encoding="utf-8") as stream:
                json.dump(row, stream)
            out = e1_design.analyze(paths)["analysis"]["mean_coherence"]["C-A"]
            self.assertEqual(out["unavailable_seeds"], [1])
            self.assertEqual(out["n"], 1)
            self.assertEqual(out["seeds"], [1, 2])
            self.assertEqual(out["seed_differences"], [None, 0.0])
            self.assertIsNone(out["mean"])
            self.assertIsNone(out["sample_sd"])

    def test_invalid_groups_config_nonfinite_negative_and_range(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.write_rows(directory, seeds=(1,))
            with self.assertRaisesRegex(ValueError, "six arms"):
                e1_design.analyze(paths[:-1])
            with self.assertRaisesRegex(ValueError, "duplicate arm"):
                e1_design.analyze(paths + [paths[0]])
            with open(paths[0], "w", encoding="utf-8") as stream:
                stream.write('{"schema_version":1,"x":NaN}')
            with self.assertRaisesRegex(ValueError, "non-finite"):
                e1_design.analyze(paths)
            for field, bad in (("steps", 5), ("n_values", 8_000),
                               ("cursor", 38_000_000), ("model_device", "cpu"),
                               ("pkm_dv", 16), ("lr", 0.0006), ("eval_batches", 4),
                               ("train_length", 37_888_000), ("input_sha256", {}),
                               ("input_sha256", {**self.make_row(1, "A")["input_sha256"],
                                                 "train_slice": "b" * 64}),
                               ("mean_relative_displacement_all", -1.0),
                               ("eligible_rows", 1_000_001), ("eligible_rows", 0),
                               ("mean_coherence", None), ("mean_coherence", -0.1),
                               ("tokens_per_step", 2_000), ("consumed_tokens", 38_000_000),
                               ("mean_coherence", 1.1)):
                row = self.make_row(1, "A")
                row[field] = bad
                with open(paths[0], "w", encoding="utf-8") as stream:
                    json.dump(row, stream)
                with self.assertRaises(ValueError):
                    e1_design.analyze(paths)
            row = self.make_row(1, "A", displacement=None, coherence=None, eligible=0)
            with open(paths[0], "w", encoding="utf-8") as stream:
                json.dump(row, stream)
            with self.assertRaisesRegex(ValueError, "displacement"):
                e1_design.analyze(paths)

    def test_cli_json(self):
        script = os.path.join(os.path.dirname(__file__), "research", "e1_design.py")
        result = subprocess.run([sys.executable, script, "plan", "--seeds", "1"],
                                check=True, capture_output=True, text=True)
        self.assertEqual(len(json.loads(result.stdout)["runs"]), 6)


if __name__ == "__main__":
    unittest.main()
