def main() -> None:
    import runpy, sys, pathlib
    root = pathlib.Path(__file__).resolve().parents[2]
    runpy.run_path(str(root / "scripts" / "run_experiments.py"), run_name="__main__")
