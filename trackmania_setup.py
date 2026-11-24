"""Local TrackMania 2020 SAC launcher using the upstream TMRL pipeline.

Run with the separate .venv-trackmania interpreter; see TRACKMANIA.md.
This is a TMRL integration, not a port of the project's DQN/NEAT agents.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
DATA = Path.home() / "TmrlData"
CONFIG = DATA / "config" / "config.json"
REWARD = DATA / "reward" / "reward.pkl"
RECEIPT = DATA / "reward" / "project_recording.json"


def stamp():
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def read_config():
    if not CONFIG.is_file():
        raise RuntimeError("TMRL data is missing. Run setup_trackmania.ps1 first.")
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def require_tmrl():
    if importlib.util.find_spec("tmrl") is None:
        raise RuntimeError("TMRL is not installed in this Python. Run setup_trackmania.ps1, "
                           "then use .venv-trackmania\\Scripts\\python.exe.")


def gpu_info():
    import torch
    available = torch.cuda.is_available()
    return available, torch.cuda.get_device_name(0) if available else "CPU", torch.__version__


def doctor():
    print(f"Python: {sys.executable}")
    ready = True
    for package in ["tmrl", "torch", "neat-python", "vgamepad", "pywin32"]:
        try:
            print(f"[OK] {package}: {importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            print(f"[MISSING] {package}")
            ready = False
    try:
        cuda, name, version = gpu_info()
        print(f"[{'OK' if cuda else 'INFO'}] Device: {name}; PyTorch {version}")
    except ImportError:
        pass
    for path in [CONFIG,
                 Path.home() / "OpenplanetNext" / "Plugins" / "TMRL_GrabData.op",
                 Path.home() / "OpenplanetNext" / "Plugins" / "TMRL_SaveGhost.op"]:
        present = path.is_file()
        print(f"[{'OK' if present else 'MISSING'}] {path}")
        ready &= present
    if os.name == "nt":
        processes = subprocess.run(["tasklist", "/FI", "IMAGENAME eq Trackmania.exe"],
                                   capture_output=True, text=True, check=False).stdout
        running = "trackmania.exe" in processes.lower()
        print(f"[{'OK' if running else 'MISSING'}] Trackmania.exe running")
        ready &= running
    else:
        print("[MISSING] This project launcher is configured for Windows.")
        ready = False
    print("A passing file check does not verify the gamepad driver or live telemetry. "
          "Use check after loading a track. See TRACKMANIA.md.")
    return 0 if ready else 1


def build_config(original, run_name, observations, profile, cuda, save_replays=False):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_name):
        raise ValueError("Run name must contain only letters, digits, underscores or hyphens")
    cfg = json.loads(json.dumps(original))
    cfg.update(RUN_NAME=run_name, RESET_TRAINING=False, CUDA_TRAINING=cuda,
               CUDA_INFERENCE=False, LOCALHOST_WORKER=True, LOCALHOST_TRAINER=True,
               VIRTUAL_GAMEPAD=True, NB_WORKERS=1, PASSWORD=secrets.token_urlsafe(32))
    cfg["ALG"]["ALGORITHM"] = "SAC"
    cfg["ENV"]["RTGYM_INTERFACE"] = "TM20LIDAR" if observations == "lidar" else "TM20IMAGES"
    cfg["ENV"].update(WINDOW_WIDTH=958 if observations == "lidar" else 256,
                      WINDOW_HEIGHT=488 if observations == "lidar" else 128,
                      IMG_WIDTH=64, IMG_HEIGHT=64, IMG_GRAYSCALE=True, IMG_HIST_LEN=4,
                      SLEEP_TIME_AT_RESET=1.5)
    cfg["ENV"]["RTGYM_CONFIG"].update(benchmark=False, wait_on_done=True,
                                      time_step_duration=0.05, start_obs_capture=0.04,
                                      act_buf_len=2, ep_max_length=1000)
    cfg["ENV"]["RTGYM_CONFIG"].setdefault("interface_kwargs", {})["save_replays"] = save_replays
    # Keep the upstream reward and SAC hyperparameters; bound this laptop/desktop run.
    cfg.update(BATCH_SIZE=64, MEMORY_SIZE=50_000, MAX_EPOCHS=200,
               ROUNDS_PER_EPOCH=10, TRAINING_STEPS_PER_ROUND=100,
               ENVIRONMENT_STEPS_BEFORE_TRAINING=1000, UPDATE_MODEL_INTERVAL=100,
               UPDATE_BUFFER_INTERVAL=100, MAX_TRAINING_STEPS_PER_ENVIRONMENT_STEP=1.0)
    if profile == "smoke":
        cfg.update(MAX_EPOCHS=1, ROUNDS_PER_EPOCH=2, TRAINING_STEPS_PER_ROUND=20,
                   ENVIRONMENT_STEPS_BEFORE_TRAINING=128, BATCH_SIZE=32,
                   MEMORY_SIZE=2000, UPDATE_MODEL_INTERVAL=10, UPDATE_BUFFER_INTERVAL=10)
    return cfg


def configure(args):
    require_tmrl()
    original = read_config()
    for folder, suffix in [("checkpoints", "_t.tcpt"), ("weights", ".tmod"), ("weights", "_t.tmod")]:
        if (DATA / folder / (args.run_name + suffix)).exists():
            raise RuntimeError("This run already has saved state. Choose a new run name, "
                               "or use train without reconfiguring to resume it.")
    cuda, device, _ = gpu_info()
    cfg = build_config(original, args.run_name, args.observations, args.profile, cuda,
                       args.save_replays)
    backup = CONFIG.with_name(f"config.backup-{stamp()}.json")
    shutil.copy2(CONFIG, backup)
    CONFIG.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Configured {args.run_name}: SAC, {args.observations}, {args.profile}, "
          f"trainer={device}, save_replays={args.save_replays}")
    print(f"Previous configuration: {backup}")
    print("Load the intended track, record its reward path, then run check and train.")


def tmrl_command(flag):
    return [sys.executable, "-u", "-m", "tmrl", flag]


def countdown(seconds):
    print(f"Focus the TrackMania game window now; starting in {seconds} seconds.", flush=True)
    time.sleep(seconds)


def reward_digest():
    return hashlib.sha256(REWARD.read_bytes()).hexdigest()


def check_recording(track):
    if not REWARD.is_file() or not RECEIPT.is_file():
        raise RuntimeError("Record a reward path first: trackmania.py record --track YOUR_TRACK")
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    if receipt["track"] != track or receipt["sha256"] != reward_digest():
        raise RuntimeError("The reward recording does not match this track label or was replaced. "
                           "Record it again for the track you loaded.")


def record(args):
    require_tmrl()
    read_config()
    if REWARD.exists():
        # Move aside so a failed recording cannot masquerade as a successful one.
        backup = REWARD.with_name(f"reward.backup-{stamp()}.pkl")
        REWARD.rename(backup)
        print(f"Previous reward path preserved at {backup}")
    countdown(args.delay)
    subprocess.run(tmrl_command("--record-reward"), check=True)
    if not REWARD.is_file():
        raise RuntimeError("No reward path was saved. Finish the track while recording, then retry.")
    RECEIPT.write_text(json.dumps({"track": args.track, "sha256": reward_digest(),
                                   "recorded_at": stamp()}, indent=2), encoding="utf-8")
    print(f"Recorded reward path for {args.track}. Now run check.")


def stop_children(children):
    for _, process in reversed(children):
        if process.poll() is None:
            try:
                process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
            except (OSError, ValueError):
                pass
    for _, process in reversed(children):
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def trainer_log_complete(path, max_epochs):
    """TMRL's networking threads may keep its process alive after training returns."""
    try:
        output = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    final_epoch = f"=== epoch {max_epochs - 1}/{max_epochs}"
    marker = output.rfind(final_epoch)
    return marker >= 0 and "saved checkpoint" in output[marker:]


def train(args):
    require_tmrl()
    cfg = read_config()
    check_recording(args.track)
    cuda, device, _ = gpu_info()
    if cfg["CUDA_TRAINING"] != cuda:
        # Auto-select at launch, including when moving between CPU and GPU machines.
        shutil.copy2(CONFIG, CONFIG.with_name(f"config.backup-{stamp()}.json"))
        cfg["CUDA_TRAINING"] = cuda
        CONFIG.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if not cfg["LOCALHOST_TRAINER"] or not cfg["LOCALHOST_WORKER"]:
        raise RuntimeError("Run configure to select the local training setup first.")
    logs = ROOT / "runs" / "trackmania" / cfg["RUN_NAME"] / stamp()
    logs.mkdir(parents=True)
    # Avoid copying passwords/credentials into the project logs.
    summary = {k: cfg[k] for k in ["RUN_NAME", "CUDA_TRAINING", "MAX_EPOCHS", "BATCH_SIZE", "MEMORY_SIZE"]}
    summary.update(track=args.track, observations=cfg["ENV"]["RTGYM_INTERFACE"], device=device)
    (logs / "launch.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"SAC trainer: {device}. Live gameplay runs in TrackMania. Logs: {logs}", flush=True)
    print("Ctrl+C stops this launch's server, trainer and worker. "
          "TMRL saves training checkpoints at epoch boundaries.", flush=True)
    countdown(args.delay)
    children, writers, readers = [], [], []
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    try:
        for role in ["server", "trainer", "worker"]:
            path = logs / f"{role}.log"
            writer = path.open("w", encoding="utf-8")
            writers.append(writer)
            process = subprocess.Popen(tmrl_command(f"--{role}"), stdout=writer,
                                       stderr=subprocess.STDOUT, creationflags=flags)
            children.append((role, process))
            readers.append((role, path.open(encoding="utf-8", errors="replace")))
            if role == "server":
                time.sleep(2)
        while True:
            for role, reader in readers:
                chunk = reader.read()
                if chunk:
                    print(f"[{role}] {chunk}", end="", flush=True)
            for role, process in children:
                code = process.poll()
                if code is not None:
                    if role == "trainer" and code == 0:
                        print("Trainer completed the configured epoch budget.")
                        return
                    raise RuntimeError(f"{role} exited with code {code}; inspect {logs / (role + '.log')}")
            if trainer_log_complete(logs / "trainer.log", int(cfg["MAX_EPOCHS"])):
                print("Trainer saved the final epoch checkpoint. Stopping server and worker.")
                return
            time.sleep(1)
    finally:
        stop_children(children)
        for _, reader in readers:
            reader.close()
        for writer in writers:
            writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="read-only prerequisite check; does not import TMRL")
    config = sub.add_parser("configure", help="back up and update TMRL's shared config")
    config.add_argument("--run-name", required=True)
    config.add_argument("--observations", choices=["lidar", "images"], default="lidar")
    config.add_argument("--profile", choices=["smoke", "train"], default="smoke")
    config.add_argument("--save-replays", action="store_true",
                        help="save a Trackmania .Replay.Gbx file after every episode")
    for command in ["record", "check", "train", "test"]:
        p = sub.add_parser(command)
        p.add_argument("--track", required=True, help="label for the manually loaded track")
        p.add_argument("--delay", type=int, default=8, help="seconds to focus the game")
    args = parser.parse_args()
    if getattr(args, "delay", 0) < 0:
        parser.error("delay must be nonnegative")
    try:
        if args.command == "doctor":
            return doctor()
        if args.command == "configure":
            configure(args)
        elif args.command == "record":
            record(args)
        elif args.command == "train":
            train(args)
        else:
            require_tmrl()
            cfg = read_config()
            check_recording(args.track)
            if args.command == "test" and not (DATA / "weights" / (cfg["RUN_NAME"] + ".tmod")).is_file():
                raise RuntimeError("No worker policy is saved for this run yet. Train first.")
            countdown(args.delay)
            subprocess.run(tmrl_command("--check-environment" if args.command == "check" else "--test"), check=True)
        return 0
    except KeyboardInterrupt:
        print("\nStopped. Completed TMRL epoch checkpoints remain in ~/TmrlData/checkpoints.")
        return 130
    except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
