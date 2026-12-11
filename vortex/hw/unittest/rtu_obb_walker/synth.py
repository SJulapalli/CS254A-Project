#!/usr/bin/env python3
"""Cell-area estimate of the OBB walker (or one of its blocks) on Nangate45.

sv2v converts the SystemVerilog to Verilog, then Yosys maps it to
NangateOpenCellLibrary_typical (the FreePDK45 library RoboGPU's area numbers
use). Hierarchy is kept at the FP-unit and block level, so the report lists
each block once with its total area.

    python synth.py [top] [--out DIR] [--sv2v PATH] [--yosys PATH]

  top       module to synthesize (default VX_rtu_obb_walker). The blocks
            VX_rtu_obb_box, VX_rtu_obb_setup, VX_rtu_obb_sat_pe,
            VX_rtu_obb_fadd and VX_rtu_obb_fmul also work on their own.
  --out     output directory (default ./synth_<top>)
  --sv2v    sv2v binary (default: $SV2V, else sv2v on PATH)
  --yosys   yosys binary (default: $YOSYS, else yosys or yowasp-yosys on
            PATH, else the yowasp_yosys Python package)

Runs on Linux, WSL, macOS and native Windows. It needs Python 3 only; the
config headers (VX_config.vh, VX_types.vh) are generated from the repo's
.toml files with ci/gen_config.py, so no Vortex build is required.

The full report is <out>/reports/stat.txt; "Chip area for top module" is the
total, in um^2.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
VORTEX_HOME = Path(os.environ.get("VORTEX_HOME", SCRIPT_DIR.parents[2])).resolve()
RTL = VORTEX_HOME / "hw" / "rtl"
LIB = VORTEX_HOME / "hw" / "syn" / "libs" / "NangateOpenCellLibrary_typical.lib"

KEEP_HIERARCHY = ["VX_rtu_obb_fadd", "VX_rtu_obb_fmul", "VX_rtu_obb_setup",
                  "VX_rtu_obb_box", "VX_rtu_obb_sat_pe"]

# Inline ABC script ("+", commas for spaces); a script file path would be split at
# spaces. No delay target: &nf/upsize/dnsize run with ABC's defaults, the same
# mapping the walker and RTU area numbers in the README were measured with.
ABC_SCRIPT = "+strash;&get,-n;&nf;&put;buffer;upsize;dnsize;stime,-p"


def find_sv2v(arg):
    tool = arg or os.environ.get("SV2V") or shutil.which("sv2v")
    if not tool:
        sys.exit("sv2v not found: put it on PATH, set SV2V, or pass --sv2v")
    return [tool]


def find_yosys(arg):
    tool = arg or os.environ.get("YOSYS") or shutil.which("yosys") or shutil.which("yowasp-yosys")
    if tool:
        return [tool]
    # pip's Scripts directory is often not on PATH on Windows; run the package directly.
    try:
        import yowasp_yosys  # noqa: F401
    except ImportError:
        sys.exit("yosys not found: pip install yowasp-yosys, set YOSYS, or pass --yosys")
    return [sys.executable, "-c",
            "import sys, yowasp_yosys; sys.exit(yowasp_yosys.run_yosys(sys.argv[1:]))"]


def gen_headers(out_dir):
    """Generate VX_config.vh and VX_types.vh the way ./configure does (XLEN=32)."""
    env = dict(os.environ, XLEN="32")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, extra in (("VX_config", []), ("VX_types", ["--resolved"])):
        subprocess.run([sys.executable, str(VORTEX_HOME / "ci" / "gen_config.py"),
                        "--config", str(VORTEX_HOME / f"{name}.toml"),
                        "--output", str(out_dir / f"{name}.vh"),
                        "--format", "verilog", *extra],
                       check=True, env=env)


def ys_path(path, cwd):
    """Quoted path for the Yosys script, relative to the directory Yosys runs in.

    yowasp-yosys mounts its own scratch directory over /tmp, so absolute paths
    under /tmp miss the real files; relative paths (".", "..") always map to the
    real file system. Forward slashes, as Yosys and yowasp's WASI layer expect.
    """
    try:
        rel = os.path.relpath(path, cwd)
    except ValueError:  # Windows: different drive, no relative path
        rel = Path(path).resolve()
    return '"' + Path(rel).as_posix() + '"'


def block_areas(stat_text, top):
    """Return (own area, [(count, child, child total)]) for top from a stat report."""
    own = {}
    children = {}
    module = None
    for line in stat_text.splitlines():
        m = re.match(r"^=== (.+) ===$", line)
        if m:
            module = m.group(1)
            children[module] = []
            continue
        m = re.match(r"^\s+(\d+)\s+-\s+(\S+)$", line)
        if m and module:
            children[module].append((int(m.group(1)), m.group(2)))
            continue
        m = re.match(r"^\s+Chip area for module '\\?(.+)': ([0-9.]+)$", line)
        if m and module:
            own[module] = float(m.group(2))

    # "N - name" also matches summary lines like "21343 - wires"; keep real submodules.
    def subs(name):
        return [(n, c) for n, c in children.get(name, []) if c in own]

    def total(name):
        return own[name] + sum(n * total(c) for n, c in subs(name))

    return own.get(top, 0.0), [(n, c, total(c)) for n, c in subs(top)]


def short_name(name):
    m = re.search(r"(VX_\w+?)(\\|$)", name)
    return m.group(1) if m else name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("top", nargs="?", default="VX_rtu_obb_walker")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--sv2v")
    ap.add_argument("--yosys")
    args = ap.parse_args()

    top = args.top
    out = (args.out or Path.cwd() / f"synth_{top}").resolve()
    sv2v = find_sv2v(args.sv2v)
    yosys = find_yosys(args.yosys)
    (out / "reports").mkdir(parents=True, exist_ok=True)

    print(f"[1/3] generating config headers in {out / 'config'}", flush=True)
    gen_headers(out / "config")

    files = [RTL / "VX_gpu_pkg.sv", RTL / "fpu" / "VX_fpu_pkg.sv", RTL / "rtu" / "VX_rtu_pkg.sv"]
    files += sorted((RTL / "rtu").glob("VX_rtu_obb_*.sv"))
    files += [RTL / "fpu" / "VX_fma_unit.sv", RTL / "fpu" / "VX_fma_unit_rtl.sv",
              RTL / "fpu" / "VX_fp_classifier.sv"]
    files += sorted((RTL / "libs").glob("*.sv"))
    incs = [out / "config", RTL, RTL / "libs", RTL / "fpu", RTL / "rtu", RTL / "interfaces"]

    print(f"[2/3] sv2v -> {out / 'design.v'}", flush=True)
    subprocess.run(sv2v + ["-DSYNTHESIS", "-DASIC", "-DYOSYS", "-DVX_CFG_XLEN=32", "-DVX_CFG_XLEN_32",
                           "-DVX_CFG_EXT_RTU_ENABLE"]
                   + [f"-I{d}" for d in incs]
                   + [f"--top={top}"] + [str(f) for f in files]
                   + ["-w", str(out / "design.v")],
                   check=True)

    design = (out / "design.v").read_text(encoding="utf-8", errors="replace")
    lib = ys_path(LIB, out)
    keep = " ".join(f"*{m}*" for m in KEEP_HIERARCHY if m in design)
    (out / "synth.ys").write_text(
        f"read_liberty -lib {lib}\n"
        f"read_verilog design.v\n"
        f"hierarchy -check -top {top}\n"
        f"proc\n"
        + (f"setattr -mod -set keep_hierarchy 1 {keep}\n" if keep else "")
        + f"flatten\n"
        f"synth -top {top} -booth\n"
        f"dfflibmap -liberty {lib}\n"
        f"abc -liberty {lib} -script {ABC_SCRIPT}\n"
        f"opt_clean -purge\n"
        f"tee -o reports/stat.txt stat -liberty {lib} -top {top}\n",
        encoding="utf-8")

    print(f"[3/3] yosys (log: {out / 'reports' / 'yosys.log'}); the full walker takes about 15-30 min", flush=True)
    start = time.time()
    # Run in the output directory so every Yosys path can be relative (see ys_path).
    subprocess.run(yosys + ["-q", "-l", "reports/yosys.log", "-s", "synth.ys"],
                   cwd=out, check=True, stdout=subprocess.DEVNULL)
    minutes = (time.time() - start) / 60

    stat = (out / "reports" / "stat.txt").read_text(encoding="utf-8", errors="replace")
    m = re.findall(rf"Chip area for (?:top )?module '\\?{re.escape(top)}': ([0-9.]+)", stat)
    if not m:
        sys.exit(f"no area for {top} in {out / 'reports' / 'stat.txt'}")
    own, kids = block_areas(stat, top)

    print(f"\n{top}: {float(m[-1]):,.0f} um^2 ({float(m[-1]) / 1e6:.3f} mm^2), yosys {minutes:.1f} min")
    # Merge parameterizations of one block (e.g. the FADD and FSUB VX_rtu_obb_fadd).
    rows = {}
    for n, child, area in kids:
        count, total = rows.get(short_name(child), (0, 0.0))
        rows[short_name(child)] = (count + n, total + n * area)
    if rows:
        print(f"  {'own logic':<28}{own:>12,.0f}")
        for name, (count, total) in rows.items():
            print(f"  {f'{count} x {name}':<28}{total:>12,.0f}")
    print(f"report: {out / 'reports' / 'stat.txt'}")


if __name__ == "__main__":
    main()
