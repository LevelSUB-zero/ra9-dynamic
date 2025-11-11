import argparse
import sys
import subprocess


def main():
    parser = argparse.ArgumentParser(description="Run RA9 tests by part marker")
    parser.add_argument("part", choices=["a", "b", "c", "d", "all"], help="Which part to run")
    args, extra = parser.parse_known_args()

    if args.part == "all":
        cmd = [sys.executable, "-m", "pytest"] + extra
    else:
        marker = {
            "a": "part_a",
            "b": "part_b",
            "c": "part_c",
            "d": "part_d",
        }[args.part]
        cmd = [sys.executable, "-m", "pytest", "-m", marker] + extra

    print("Running:", " ".join(cmd))
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()


