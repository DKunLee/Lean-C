"""Drive-backed Colab supervisor. Only the bootstrap and this module need stdlib."""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

from optimal_c.baselines.storage import (
    SharedFailure,
    digest,
    read_json,
    retry_io,
    save,
    transient,
    writer,
)

LOCAL = ["qwen1.5b_nft", "qwen1.5b_ft", "qwen7b_nft", "qwen7b_ft"]
SYSTEMS = ["original", "clang-tidy", *LOCAL, "comparator"]


def stream(cmd, env, logfile, secret):
    """Merge stderr into stdout in arrival order. Replay failed writes at the same offset."""
    with (
        logfile.open("xb") as log,
        subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env) as child,
    ):
        assert child.stdout is not None
        offset = 0
        try:
            for line in child.stdout:
                if secret:
                    line = line.replace(secret.encode(), b"[REDACTED]")
                print(line.decode(errors="replace"), end="", flush=True)

                def write(offset=offset, line=line):
                    log.seek(offset)
                    log.write(line)
                    log.flush()

                retry_io(write)
                offset += len(line)
        except BaseException:
            child.kill()
            raise
        return child.wait()


class Session:
    def __init__(self, args):
        self.args = args
        self.root = Path(args.root)
        self.folder = self.root / "results" / "runs" / args.run_id
        self.logs = self.folder / "logs"
        self.key = (
            sys.stdin.readline().strip()
            if args.key_stdin
            else os.environ.pop("OPENROUTER_API_KEY", "")
        )
        self.state = {
            "run_id": args.run_id,
            "status": "partial",
            "stages": [],
            "systems": {name: "incomplete" for name in SYSTEMS},
        }

    def persist(self):
        ledger = self.folder / "systems" / "comparator" / "requests.jsonl"
        if ledger.exists():
            from optimal_c.baselines.openrouter import usage_summary

            # Only complete lines are counted for monitoring. Journal verification
            # and recovery belong to the exclusive writer.
            data = retry_io(ledger.read_bytes)
            rows = [json.loads(line) for line in data.split(b"\n")[:-1]]
            self.state["usage"] = usage_summary(rows)
        probe = self.folder / "systems" / "comparator" / "probe" / "probe.json"
        if probe.exists():
            self.state["probe_usage"] = read_json(probe)
        for scope, folder in (("generation", ledger.parent), ("probe", ledger.parent / "probe")):
            if (folder / "inflight.json").exists():
                intent = read_json(folder / "inflight.json")
                saved = self.state.get("usage" if scope == "generation" else "probe_usage", {}).get(
                    "saved", 0
                )
                if intent["state"] == "sent" and intent["tag"]["index"] >= saved:
                    self.state[f"{scope}_possibly_billed"] = {
                        **intent["tag"],
                        "retry_id": intent["retry_id"],
                    }
                else:
                    self.state.pop(f"{scope}_possibly_billed", None)
        save(self.folder / "status.json", self.state)

    def launch(self, stage, system=None, command=None):
        cmd = command or [
            sys.executable,
            "-u",
            "-m",
            "optimal_c.baselines.runtime",
            stage,
            "--root",
            str(self.root),
            "--run-id",
            self.args.run_id,
            "--batch-size",
            str(self.args.batch_size),
            "--workers",
            str(self.args.workers),
        ]
        if system:
            cmd.extend(["--system", system])
        env = dict(os.environ, PYTHONUNBUFFERED="1", M4_FULL="1", HF_HUB_DISABLE_TELEMETRY="1")
        if stage == "install" and (self.folder / "experiment.json").exists():
            versions = read_json(self.folder / "experiment.json")["environment"]["packages"]
            pins = [
                f"{name}=={version}"
                for name, version in versions.items()
                if name
                in {
                    "transformers",
                    "peft",
                    "bitsandbytes",
                    "accelerate",
                    "huggingface-hub",
                    "tokenizers",
                }
                and version
                and re.fullmatch(r"[0-9a-zA-Z.+_-]+", version)
            ]
            env["M4_PINS"] = " ".join(pins)
        if stage == "probe" or (stage == "generate" and system == "comparator"):
            env["OPENROUTER_API_KEY"] = self.key
        for attempt in range(3):
            prefix = f"{stage}-{system or 'shared'}"
            filename = f"{prefix}-{uuid.uuid4().hex}.log"
            item = {
                "stage": stage,
                "system": system,
                "log": filename,
                "started": time.time(),
                "attempt": attempt + 1,
                "exit_code": None,
            }
            self.state["stages"].append(item)
            self.persist()
            print(f"\n=== {prefix} attempt {attempt + 1} ===", flush=True)
            code = stream(cmd, env, self.logs / filename, self.key)
            item.update(exit_code=code, seconds=time.time() - item["started"])
            save(self.logs / (filename + ".json"), item)
            self.persist()
            if code == 0:
                return True
            if code in (75, 76) and attempt < 2:
                time.sleep(3 * (attempt + 1))
                continue
            if code in (70, 75) or (not system and stage != "probe"):
                raise SharedFailure(f"Shared stage failed: {prefix}, exit {code}. See {filename}")
            print(f"{prefix} failed with exit {code}. See {filename}", flush=True)
            return False

    def completed(self, name):
        folder = self.folder / "systems" / name
        path = folder / "complete.json"
        if not path.exists():
            return False
        files = read_json(path)
        if (
            not {
                "manifest.json",
                "scoring.json",
                "data_succeed.jsonl",
                "data_failed.jsonl",
                "scored.jsonl",
                f"generated_{name}.jsonl",
                f"generated_{name}.sha256",
            }
            <= files.keys()
        ):
            raise SharedFailure(f"Incomplete seal: {path}")
        for filename, expected in files.items():
            if digest(folder / filename) != expected:
                raise SharedFailure(f"Completed {name} changed: {filename}")
        return True

    def execute(self):
        self.launch("install", command=["bash", "env/colab_setup.sh"])
        self.launch("regression", command=[sys.executable, "-m", "pytest", "-q", "--tb=short"])
        self.launch("configure")
        self.launch("preflight")
        statuses = self.state["systems"]
        if (self.folder / "unavailable.json").exists():
            for name in read_json(self.folder / "unavailable.json"):
                statuses[name] = "failed"
        for name in SYSTEMS:
            if statuses[name] == "failed":
                continue
            if self.completed(name):
                statuses[name] = "completed"
                print(f"Verified completed {name}", flush=True)
        for name in LOCAL:
            if statuses[name] != "incomplete":
                continue
            path = self.folder / "validation" / name / "passed.json"
            if path.exists() and read_json(path)["experiment"] == digest(
                self.folder / "experiment.json"
            ):
                continue
            if not self.launch("benchmark", name):
                statuses[name] = "failed"
                self.persist()
        if statuses["comparator"] != "completed" and not self.launch("probe"):
            statuses["comparator"] = "failed"
            self.persist()
        for name in SYSTEMS:
            if statuses[name] != "incomplete":
                continue
            if (
                self.launch("generate", name)
                and self.launch("score", name)
                and self.completed(name)
            ):
                statuses[name] = "completed"
            else:
                statuses[name] = "failed"
            self.persist()
        if all(status == "completed" for status in statuses.values()):
            self.launch("report")
            self.state["status"] = "complete"
        else:
            print("PARTIAL. No official report. Resume failed systems with Run all.", flush=True)

    def run(self):
        self.logs.mkdir(parents=True, exist_ok=True)
        with writer(self.folder, "supervisor"):
            # Preserve interrupted attempts, including stages without an exit code.
            if (self.folder / "status.json").exists():
                previous = read_json(self.folder / "status.json")
                save(self.logs / f"session-{uuid.uuid4().hex}.json", previous)
            try:
                self.execute()
            except BaseException as exc:
                self.state["error"] = str(exc)
                traceback.print_exc()
                raise
            finally:
                self.persist()
                print(json.dumps(self.state, indent=2), flush=True)
                print(f"Persistent status and logs: {self.folder}", flush=True)
        return 0 if self.state["status"] == "complete" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--key-stdin", action="store_true")
    parser.add_argument("--run-id", default="m04_validated_v1")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if (
        not re.fullmatch(r"m04_validated_[\w.-]+", args.run_id)
        or min(args.workers, args.batch_size) < 1
    ):
        parser.error("Use a fresh m04_validated_* run ID and positive worker/batch counts")
    session = Session(args)
    for attempt in range(3):
        try:
            return session.run()
        except OSError as exc:
            if not transient(exc) or attempt == 2:
                raise
            time.sleep(2**attempt)


if __name__ == "__main__":
    sys.exit(main())
