"""Run the fixed-bounds stacks A/B and body-count sweep through the Vulkan app."""

import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from generate_avbd_demo import build_scene, stack_layout


SCENES = ROOT / "scenes" / "exported"
RESULTS = Path(__file__).with_name("results")
RAW = ROOT / "outputs" / "avbd" / "timing_only"
COUNTS = (5_000, 10_000, 30_000, 60_000, 100_000)
AB_COUNTS = (10_000, 60_000)
FRICTION = (0.0, 0.6)
STEPS = 600
BATCH = 60
REPORT = re.compile(r"^\w+ average \(.*?\): (.*)$")


def read_scene(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def make_scene(count, mu):
    source = SCENES / f"avbd_stacks_{count}_fixed.s72"
    if source.exists():
        scene = read_scene(source)
    else:
        template = read_scene(SCENES / "one_body.s72")
        scene = build_scene(template, stack_layout(count, 0.75, 16), 0.75, 2048, False)
    config, = (record for record in scene[1:] if record["type"] == "SCENE")
    bodies = [r for r in scene[1:] if r.get("rigidBody") and r.get("mass", 1) > 0]
    if config["mortonBounds"]["dynamic"] or len(bodies) != count:
        raise ValueError(f"Expected {count} dynamic boxes and fixed Morton bounds in {source}")

    config["friction"] = mu
    label = str(mu).replace(".", "p")
    path = SCENES / f"avbd_bench_stacks_{count}_fixed_mu{label}.s72"
    with path.open("w", encoding="utf-8") as out:
        out.write("[\n")
        for i, record in enumerate(scene):
            if i:
                out.write(",\n")
            json.dump(record, out, separators=(",", ":"), ensure_ascii=True)
        out.write("\n]\n")
    return path


def batches(log):
    pending = {}
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        match = REPORT.match(line)
        if not match:
            continue
        fields = dict(part.split("=", 1) for part in match[1].split())
        if line.startswith("Frame average"):
            pending["physics_wall_ms"] = fields["physics"]
            pending["frame_wall_ms"] = fields["total"]
            yield pending
            pending = {}
        else:
            pending.update(fields)


def run(exe, scene, count, mu, repeat):
    log = RAW / f"stacks_{count}_{mu:g}_rep{repeat}.log"
    command = [str(exe), "--headless", "--no-debug", "--profile-stacks", "--scene", str(scene)]
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=ROOT, input="AVAILABLE 0.016666667\n" * STEPS,
                                text=True, stdout=stream, stderr=subprocess.STDOUT)
    measured = list(batches(log))
    overflow = "pair buffer overflow" in log.read_text(encoding="utf-8", errors="replace")
    for index, row in enumerate(measured):
        if float(row["mu"]) != mu:
            raise ValueError(f"Unexpected friction coefficient in {log}")
        row.update(bodies=count, repeat=repeat, first_step=index * BATCH + 1,
                   last_step=(index + 1) * BATCH)
    completed = len(measured) * BATCH
    ok = result.returncode == 0 and completed == STEPS and not overflow
    status = {"bodies": count, "mu": mu, "repeat": repeat, "reported_steps": completed,
              "pair_buffer_overflow": overflow, "exit_code": result.returncode,
              "log": str(log.relative_to(ROOT)), "ok": ok}
    return measured, status


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=ROOT / "bin" / "main.exe")
    parser.add_argument("--repeats", type=int, default=1,
                        help="Number of A/B runs per size. The other scaling sizes run once.")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("At least one repeat is required.")

    RAW.mkdir(parents=True, exist_ok=True)
    cases = [(count, mu, 1) for count in AB_COUNTS for mu in FRICTION]
    cases += [(count, 0.0, 1) for count in COUNTS if count not in AB_COUNTS]
    cases += [(count, mu, repeat) for repeat in range(2, args.repeats + 1)
              for count in AB_COUNTS for mu in reversed(FRICTION)]
    scenes = {(count, mu): make_scene(count, mu) for count, mu, repeat in cases if repeat == 1}
    rows, statuses = [], []
    for count, mu, repeat in cases:
        print(f"Running {count:,} boxes, mu={mu:g}, repeat {repeat}", flush=True)
        measured, status = run(args.exe.resolve(), scenes[count, mu], count, mu, repeat)
        rows.extend(measured)
        statuses.append(status)
        write_csv(RAW / "stacks_batches.csv", rows)
        write_csv(RAW / "stacks_runs.csv", statuses)
        print(f"  {status['reported_steps']} reported steps, exit {status['exit_code']}, "
              f"pair-buffer overflow={status['pair_buffer_overflow']}", flush=True)
    return 0 if all(status["ok"] for status in statuses) else 1


if __name__ == "__main__":
    raise SystemExit(main())
