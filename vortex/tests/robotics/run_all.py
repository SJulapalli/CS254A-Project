# Runs the the specified test on the specified problems, defaults to naive and problems 2000 to 2199.
# Prints one line per problem and saves the same info to out or defaults to results/kernel_datetime.csv
# Run: cd vortex/tests/robotics && python3 run_all.py

import csv
import os
import re
import subprocess
import argparse
from datetime import datetime

KERNELS = ["naive", "predict", "csp", "csp_predict", "rt_unmod", "rt_mod", "split", "split_csp", "csp_predict_fast", "rt_mod_csp_split"]

ap = argparse.ArgumentParser()

# Same call as prior will work, but need to specify a listed kernel or it'll reject
ap.add_argument("kernel", nargs="?", default="naive", choices=KERNELS + ["all"])    # Presumably we'll use the same name as its folder under tests/robotics, paths are constructed as such.
ap.add_argument("--first", type=int, default=2000)
ap.add_argument("--last", type=int, default=2199)
ap.add_argument("--out", default=None)  # CSV path, no default value set for now but something like result/kernel_date.csv could work, maybe something else.
ap.add_argument("--data", default="test_data")

args = ap.parse_args()

def parse_line(prefix, out):
    line = re.search(rf"^{prefix}:(.*)$", out, re.M)
    
    if not line:
        return {}
    
    return dict(re.findall(r"(\w+)=([-\d.]+)", line.group(1)))

def parse_stats(err):
    lines = re.findall(r"^\[rtu-stats\](.*)$", err, re.M)
    return {f"rtu_{k}": v for k, v in re.findall(r"(\w+)=(\d+)", " ".join(lines))}

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "..", "..", "build")
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)

FIELDS = ["problem", "kernel", "status", "cycles", "instrs", "motions", "poses",
            "obstacles", "cdq", "box_tests", "misses", "extras", "cores", "warps",
            "threads", "rtu_rays_issued", "rtu_mem_reads", "rtu_bvh_nodes",
            "rtu_bvh_leaves", "rtu_box_tests", "rtu_sat_tests", "rtu_sat_edge",
            "rtu_busy_ticks", "rtu_front_end_ticks", "rtu_cb_is", "data"]

def run_kernel(kernel, csv_path):
    make_dir = os.path.join("tests", "robotics", kernel)

    with open(csv_path, "w", newline="") as f:
        # switching to a dictwriter to handle all the fields without per field regexes, it'll ignore unspecified fields or just give ? for missing fields.
        w = csv.DictWriter(f, fieldnames=FIELDS, restval="?", extrasaction="ignore")
        w.writeheader()
        env = dict(os.environ, VX_RTU_STATS="1")

        for pid in range(args.first, args.last + 1):
            data = os.path.join(HERE, args.data, f"data_{pid}.bin")
            if not os.path.exists(data):
                continue
            
            subproc = subprocess.run(
                ["make", "-C", make_dir, "run-simx", f"OPTS=-f {data}"],
                cwd=BUILD, capture_output=True, text=True, env=env)
            out = subproc.stdout
            
            status = "PASSED" if subproc.returncode == 0 and "PASSED!" in out else "FAILED"
            
            result = parse_line("RESULT", out)
            perf   = parse_line("PERF", out)
            stats = parse_stats(subproc.stderr)
            
            row = {"problem": pid, "kernel": kernel, "status": status, **result, **stats, "cycles": perf.get("cycles", "?"), "instrs": perf.get("instrs", "?"), "data": args.data}
            w.writerow(row)
            f.flush()
            
            print(f"{pid}: {status} cycles={row['cycles']} cdq={result.get('cdq', '?')} misses={result.get('misses', '?')} extras={result.get('extras', '?')}", flush=True)
            
            # Printing out the last couple of lines if the status is failed, should help identify why a given run failed (especially if it's a compiler error).
            if status == "FAILED":
                print("\n".join((subproc.stdout + subproc.stderr).splitlines()[-5:]))

        print(f"saved {csv_path}")

def default_path(kernel):
    return os.path.join(HERE, "results", f"{kernel}_{args.data}_{datetime.today().strftime('%Y-%m-%d_%H%M%S')}.csv")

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