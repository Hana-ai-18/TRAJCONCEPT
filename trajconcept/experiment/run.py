import logging
import os
import sys
import time
import traceback

from ..config import config_hash, load_selection, stage_config, stage_dir
from .pipeline import run_config
from .prepare import build_dataset, config_for, load_prereg, prepare

log = logging.getLogger("trajconcept")


def setup_logging(path=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    handlers = [logging.StreamHandler(sys.stdout)]
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        handlers.append(logging.FileHandler(path, encoding="utf-8"))
    for h in handlers:
        h.setFormatter(fmt)
        root.addHandler(h)
    for noisy in ("matplotlib", "numba", "shap", "traj_xai", "pactus", "yupi", "pytorch_lightning", "lightning"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def set_threads(n):
    import torch
    torch.set_num_threads(n)
    try:
        import numba
        numba.set_num_threads(min(n, numba.config.NUMBA_NUM_THREADS))
    except Exception:
        pass


def config(preset, stage):
    selection = None
    if stage == "final":
        selection = load_selection(preset)
        if selection is None:
            raise SystemExit("final stage needs the development selection: run the dev stage and 'select' first")
    return stage_config(preset, stage, selection)


def run_prepare(preset, stage):
    out_dir = stage_dir(preset, stage)
    setup_logging(os.path.join(out_dir, "logs", "prepare.log"))
    prereg = prepare(config(preset, stage), out_dir)
    print(len(prereg["tasks"]))


def count(preset, stage):
    return len(load_prereg(stage_dir(preset, stage))["tasks"])


def run_task(preset, stage, k, threads=1):
    out_dir = stage_dir(preset, stage)
    cfg = config(preset, stage)
    prereg = load_prereg(out_dir)
    if prereg["config_hash"] != config_hash(cfg):
        raise SystemExit("configuration changed after 'prepare' in %s" % out_dir)
    name, bb, seed = prereg["tasks"][k]
    run_dir = os.path.join(out_dir, "runs", name, bb, "seed%d" % seed)
    if os.path.exists(os.path.join(run_dir, "result.json")):
        return 0
    os.makedirs(run_dir, exist_ok=True)
    setup_logging(os.path.join(run_dir, "run.log"))
    set_threads(threads)
    t0 = time.time()
    log.info("task %d: %s %s seed %d", k, name, bb, seed)
    error_file = os.path.join(run_dir, "error.txt")
    try:
        data = build_dataset(name, cfg, prereg, os.path.join(out_dir, "cache"))
        r = run_config(data, bb, seed, config_for(data, cfg), run_dir)
    except Exception:
        with open(error_file, "w", encoding="utf-8") as fh:
            fh.write(traceback.format_exc())
        log.error("task %d failed:\n%s", k, traceback.format_exc())
        return 1
    if os.path.exists(error_file):
        os.remove(error_file)
    det = r["detection"]
    log.info("acc_f=%.3f acc_gB=%.3f dB=%.3f m=%d L1=%s (%.0fs)", r["acc_f"], det["acc_gB"], det["deltaB"], det["m"],
             det["L1"], time.time() - t0)
    return 0


def status(preset, stage):
    out_dir = stage_dir(preset, stage)
    if not os.path.exists(os.path.join(out_dir, "prereg.json")):
        return {"prepared": False, "tasks": 0, "done": 0, "errors": 0}
    tasks = load_prereg(out_dir)["tasks"]
    done = 0
    errors = 0
    for name, bb, seed in tasks:
        run_dir = os.path.join(out_dir, "runs", name, bb, "seed%d" % seed)
        if os.path.exists(os.path.join(run_dir, "result.json")):
            done += 1
        elif os.path.exists(os.path.join(run_dir, "error.txt")):
            errors += 1
    return {"prepared": True, "tasks": len(tasks), "done": done, "errors": errors}
