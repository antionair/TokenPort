"""Exercise the E1 design CLI using synthetic summaries only; never train."""
# TokenPort (antionair), E1 contribution by Deepf1sh233. See E1_DEMO.md.
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

from e1_design import FIXED, INPUTS

DESIGN = Path(__file__).resolve().with_name("e1_design.py")
PRIMARY = "primary_(D-D0)-(B-B0)"
SEEDS = (1, 2, 3)


def design(*args):
    child = subprocess.run([sys.executable, "-B", str(DESIGN), *map(str, args)],
                           check=True, capture_output=True, encoding="utf-8", timeout=30)
    return json.loads(child.stdout)


def write_json(path, payload):
    path.write_text(json.dumps({**payload, "synthetic": True}, indent=2,
                               sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def summary(run):
    params = run["parameters"]
    return {
        **{key: run[key] for key in ("seed", "control", "values_device", "model_device",
                                    "n_values", "tokens_per_step", "steps", "consumed_tokens")},
        **{key: params["--" + key.replace("_", "-")] for key in FIXED},
        "schema_version": 1,
        "micro_batch": params["--micro-batch"], "seq_len": params["--seq-len"],
        "grad_accum": params["--grad-accum"],
        "input_sha256": {key: hashlib.sha256(f"synthetic:{key}".encode()).hexdigest()
                         for key in INPUTS},
        "cursor": run["steps"] * params["--grad-accum"] * params["--micro-batch"]
                  * (params["--seq-len"] + 1),
        "train_length": 152_000_000,
        "mean_relative_displacement_all": 0.25 + (run["seed"] / 16 if run["arm"] == "D" else 0),
        "mean_coherence": 0.5,
        "eligible_rows": 16,
    }


def write_svg(path, analysis):
    contrast = analysis["analysis"]["mean_relative_displacement_all"][PRIMARY]
    differences = contrast["seed_differences"]
    low, high = min(0, *differences), max(0, *differences)
    span = high - low or 1
    svg = ET.Element("svg", {"xmlns": "http://www.w3.org/2000/svg", "viewBox": "0 0 600 235",
                             "role": "img", "aria-labelledby": "chart-title"})

    def add(tag, text=None, **attrs):
        ET.SubElement(svg, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()}).text = text

    def x(value):
        return 110 + 360 * (value - low) / span

    title = "Synthetic E1: paired displacement contrast"
    add("title", title, id="chart-title")
    add("rect", width=600, height=235, fill="white")
    add("text", title, x=18, y=28, font_size=20)
    add("text", "(D-D0)-(B-B0), by seed; not experimental evidence", x=18, y=52, font_size=14)
    add("line", x1=x(0), x2=x(0), y1=69, y2=196, stroke="#64748b")
    for index, (seed, difference) in enumerate(zip(contrast["seeds"], differences)):
        y = 89 + index * 42
        add("text", f"Seed {seed}", x=18, y=y + 4, font_size=14)
        add("line", x1=x(0), x2=x(difference), y1=y, y2=y, stroke="#99c6c3")
        add("circle", cx=x(difference), cy=y, r=5, fill="#087f78")
        add("text", f"{difference:.4f}", x=x(difference) + 11, y=y + 4, font_size=14)
    add("text", "0", x=x(0), y=215, text_anchor="middle", font_size=12)
    ET.ElementTree(svg).write(path, encoding="utf-8", xml_declaration=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.output_dir
    try:
        output.mkdir()  # Exclusive creation: even an empty pre-existing directory is refused.
        plan = design("plan", "--seeds", *SEEDS)
        write_json(output / "plan.json", plan)
        (output / "summaries").mkdir()
        paths = []
        for run in plan["runs"]:
            path = output / "summaries" / f"seed-{run['seed']}-{run['arm']}.json"
            write_json(path, summary(run))
            paths.append(path)
        analysis = design("analyze", *paths)
        write_json(output / "analysis.json", analysis)
        write_svg(output / "paired-displacement.svg", analysis)
    except subprocess.CalledProcessError as exc:
        parser.error(exc.stderr.strip() or str(exc))
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
