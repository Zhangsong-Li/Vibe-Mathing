"""Run local checks for the research note, with fail-fast exit status."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
CERTIFICATES = (
    "check_coefficients", "verify_quartic", "verify_gaussian", "verify_three",
    "verify_signal", "verify_curvature", "verify_counts", "verify_features",
    "verify_negative", "verify_trees", "verify_extension", "verify_three_positive",
    "verify_three_coloring", "verify_plurality", "verify_three_negative",
    "verify_augmented", "verify_symmetric", "verify_poisson", "verify_fisher", "verify_hybrid", "verify_tilted", "verify_cascade",
    "verify_four_positive", "verify_boundary",
)


def run(*args):
    start = time.monotonic()
    print("\nRunning", shlex.join(args), flush=True)
    subprocess.run(args, check=True, cwd=HERE)
    print("Passed in %.1f seconds" % (time.monotonic()-start), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build", action="store_true",
                     help="compile the C++ verifiers using $CXX or c++")
    cli.add_argument("--full", action="store_true",
                     help="also check all the inequalities and Appendix G examples")
    cli.add_argument("--examples", action="store_true",
                     help="also run the two illustrative SBM simulations")
    args = cli.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        sys.exit("Use ordinary Python with assertions enabled, and unset PYTHONOPTIMIZE.")
    if args.build:
        run(*shlex.split(os.environ.get("CXX", "c++")), "-O3", "-std=c++17",
            "-Wall", "-Wextra", "tree_core.cpp", "-o", "tree_core")
        run(*shlex.split(os.environ.get("CXX", "c++")), "-O3", "-std=c++17",
            "-Wall", "-Wextra", "three_field.cpp", "-o", "three_field")
        for name in ("grid", "profile", "matrices"):
            run(*shlex.split(os.environ.get("CXX", "c++")), "-O3", "-std=c++17",
                "-Wall", "-Wextra", f"coloring/{name}.cpp", "-o", f"coloring/{name}")
        for name in ("makegrid","faces","normals","compare"):
            run(*shlex.split(os.environ.get("CXX", "c++")), "-O3", "-std=c++17",
                "-Wall", "-Wextra", "-ffp-contract=fast",
                f"disassortative/{name}.cpp", "-o", f"disassortative/{name}")
        run(*shlex.split(os.environ.get("CXX", "c++")), "-O3", "-std=c++17",
            "-Wall", "-Wextra", "-ffp-contract=off", "frames/cells.cpp", "-o", "frames/cells")
        for name in ("augmented/cells", "poisson/reference", "poisson/mass", "hybrid/check", "hybrid/mesh", "tilted/bound", "tilted/mesh",
                     "cascade/recur", "cascade/powers", "cascade/field", "cascade/major",
                     "cascade/radial", "cascade/transfer"):
            run(*shlex.split(os.environ.get("CXX", "c++")), "-O3", "-std=c++17",
                "-Wall", "-Wextra", "-ffp-contract=off", name+".cpp", "-o", name)
        run(*shlex.split(os.environ.get("CXX", "c++")), "-O3", "-std=c++17",
            "-Wall", "-Wextra", "-fno-fast-math", "-ffp-contract=off", "-fPIC", "-shared",
            "tetrad/scanner.cpp", "-o", "tetrad/determinants.so")
        run(*shlex.split(os.environ.get("CXX", "c++")), "-O3", "-std=c++17",
            "-Wall", "-Wextra", "-fno-fast-math", "-ffp-contract=off",
            "boundary/grid.cpp", "-o", "boundary/grid")
    if not (HERE/"boundary/grid").is_file():
        sys.exit("Compile boundary/grid.cpp first or rerun with --build.")
    if not (HERE/"tetrad/determinants.so").is_file():
        sys.exit("Compile tetrad/scanner.cpp first or rerun with --build.")
    if not (HERE/"poisson/reference").is_file():
        sys.exit("Compile poisson/reference.cpp first or rerun with --build.")
    if not (HERE/"disassortative/makegrid").is_file():
        sys.exit("Compile disassortative/makegrid.cpp first or rerun with --build.")
    if not (HERE/"coloring/grid").is_file():
        sys.exit("Compile coloring/grid.cpp first or rerun with --build.")
    if args.full and not (HERE/"three_field").is_file():
        sys.exit("Compile three_field.cpp first or rerun with --build.")
    if not (HERE/"tree_core").is_file():
        sys.exit("Compile tree_core.cpp first or rerun with --build.")
    run(sys.executable, "-m", "unittest", "-v", "test_robust_potts",
        "test_graph_only", "test_tree_bounds", "test_extension", "test_three_positive",
        "test_coloring", "test_disassortative", "test_frames", "test_symmetric", "test_hybrid", "test_tilted", "test_cascade", "test_tetrad", "test_boundary")
    run(sys.executable, "check_outliers.py")
    if args.full:
        for script in CERTIFICATES:
            run(sys.executable, script+".py")
        run(str(HERE/"frames/cells"))
        run(str(HERE/"augmented/cells"))
    if args.examples:
        run(sys.executable, "example_sbm.py")
        run(sys.executable, "example_graph_only.py")
    print("\nAll requested checks passed.", flush=True)


if __name__ == "__main__":
    main()
