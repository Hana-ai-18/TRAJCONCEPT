import argparse
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m trajconcept")
    ap.add_argument("command", choices=["download", "prepare", "count", "task", "select", "report", "status"])
    ap.add_argument("--preset", default=os.environ.get("TRAJ_PRESET", "full"), choices=["full", "smoke"])
    ap.add_argument("--stage", choices=["dev", "final"])
    ap.add_argument("--index", type=int)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args(argv)
    if args.command == "download":
        from .config import base_config
        from .data.loaders import download, load_dataset
        cfg = base_config(args.preset)
        names = list(dict.fromkeys(cfg["real_candidates"] + [cfg["synthetic_base"], cfg["semi_base"]]))
        for name in names:
            download(name)
            load_dataset(name, cfg)
            print("ready:", name)
        return 0
    if args.command == "select":
        from .experiment.select import select
        select(args.preset)
        return 0
    if args.command == "report":
        from .report.figures import make_figures
        from .report.tables import make_tables
        make_tables(args.preset)
        make_figures(args.preset)
        return 0
    if args.stage is None:
        ap.error("--stage is required for " + args.command)
    from .experiment import run
    if args.command == "prepare":
        run.run_prepare(args.preset, args.stage)
        return 0
    if args.command == "count":
        print(run.count(args.preset, args.stage))
        return 0
    if args.command == "status":
        st = run.status(args.preset, args.stage)
        missing = st["tasks"] - st["done"] - st["errors"]
        print("%s: %d/%d done, %d failed, %d not run" % (args.stage, st["done"], st["tasks"], st["errors"], missing))
        if not st["prepared"] or missing > 0:
            return 2
        return 0
    if args.index is None:
        ap.error("--index is required for task")
    return run.run_task(args.preset, args.stage, args.index, args.threads)


if __name__ == "__main__":
    sys.exit(main())
