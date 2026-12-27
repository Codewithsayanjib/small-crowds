"""Reproduce every result table from the released data in one command.

Usage: python -m src.analysis.run_all [--only NAME ...] [--build]"""
import argparse
import subprocess
import sys
import time

STEPS = """error_correlation voting bidding mechanisms committee_model
         member_accuracy_model committee_model_checks escalation bid_shares committee_design
         casa self_consistency debate paired_tests openbookqa
         verification_asymmetry correlation_aware_voting advising_energy dgpa selective_advising
         router router_warmstart offline_advising_check offline_corrvote_check""".split()
ARGS = {"casa": ["--test"]}


def run(mod, *args):
    t = time.time()
    print(f"\n=== {mod} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, "-m", f"src.analysis.{mod}", *args], check=True)
    print(f"=== {mod} done in {time.time() - t:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=STEPS, help="run only these steps")
    ap.add_argument("--build", action="store_true", help="first rebuild log.parquet from your own full collection run")
    a = ap.parse_args()
    if a.build:
        run("build_log")
    for s in a.only or STEPS:
        run(s, *ARGS.get(s, []))


if __name__ == "__main__":
    main()
