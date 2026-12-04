# Runs the the specified test on the specified problems, defaults to naive and problems 2000 to 2199.
# Prints one line per problem and saves the same info to out or defaults to results/kernel_datetime.csv
# Run: cd vortex/tests/robotics && python3 run_all.py

import csv
import os
import re
import subprocess
import argparse
from datetime import datetime

KERNELS = ["naive", "predict", "csp", "csp_predict", "rt_unmod"]

ap = argparse.ArgumentParser()

# Same call as prior will work, but need to specify a listed kernel or it'll reject
ap.add_argument("kernel", nargs="?", default="naive", choices=KERNELS + ["all"])    # Presumably we'll use the same name as its folder under tests/robotics, paths are constructed as such.
ap.add_argument("--first", type=int, default=2000)
ap.add_argument("--last", type=int, default=2199)
ap.add_argument("--out", default=None)  # CSV path, no default value set for now but something like result/kernel_date.csv could work, maybe something else.

args = ap.parse_args()

def parse_line(prefix, out):
    line = re.search(rf"^{prefix}:(.*)$", out, re.M)
    
    if not line:
        return {}
    
    return dict(re.findall(r"(\w+)=([-\d.]+)", line.group(1)))

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "..", "..", "build")
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)

if args.out:
    csv_path = args.out
else:
    csv_path = os.path.join(HERE, "results", f"{args.kernel}_{datetime.today().strftime('%Y-%m-%d_%H%M%S')}.csv")

FIELDS = ["problem", "kernel", "status", "cycles", "instrs", "motions", "poses",
            "obstacles", "cdq", "box_tests", "misses", "extras", "cores", "warps",
            "threads"]

def run_kernel(kernel, csv_path):
    make_dir = os.path.join("tests", "robotics", kernel)

    with open(csv_path, "w", newline="") as f:
        # switching to a dictwriter to handle all the fields without per field regexes, it'll ignore unspecified fields or just give ? for missing fields.
        w = csv.DictWriter(f, fieldnames=FIELDS, restval="?", extrasaction="ignore")
        w.writeheader()

        for pid in range(args.first, args.last + 1):
            data = os.path.join(HERE, "test_data", f"data_{pid}.bin")
            if not os.path.exists(data):
                continue
            
            subproc = subprocess.run(
                ["make", "-C", make_dir, "run-simx", f"OPTS=-f {data}"],
                cwd=BUILD, capture_output=True, text=True)
            out = subproc.stdout
            
            status = "PASSED" if subproc.returncode == 0 and "PASSED!" in out else "FAILED"
            
            result = parse_line("RESULT", out)
            perf   = parse_line("PERF", out)
            
            row = {"problem": pid, "kernel": kernel, "status": status, **result, "cycles": perf.get("cycles", "?"), "instrs": perf.get("instrs", "?")}
            w.writerow(row)
            f.flush()
            
            print(f"{pid}: {status} cycles={row['cycles']} cdq={result.get('cdq', '?')} misses={result.get('misses', '?')} extras={result.get('extras', '?')}", flush=True)
            
            # Printing out the last couple of lines if the status is failed, should help identify why a given run failed (especially if it's a compiler error).
            if status == "FAILED":
                print("\n".join((subproc.stdout + subproc.stderr).splitlines()[-5:]))

        print(f"saved {csv_path}")

def default_path(kernel):
    return os.path.join(HERE, "results", f"{kernel}_{datetime.today().strftime('%Y-%m-%d_%H%M%S')}.csv")

if args.kernel == "all":
    if args.out:
        ap.error("Can't use an output path for multiple kernels, each needs their own path.")
    for k in KERNELS:
        run_kernel(k, default_path(k))
else:
    if args.out:
        run_kernel(args.kernel, args.out)
    else:
        run_kernel(args.kernel, default_path(args.kernel))