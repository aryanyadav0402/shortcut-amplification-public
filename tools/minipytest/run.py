import importlib.util, inspect, pathlib, sys, tempfile, traceback


def main():
    here = pathlib.Path(__file__).resolve().parent
    repo = pathlib.Path(sys.argv[1]).resolve()
    sys.path[:0] = [str(here), str(repo / "src"), str(repo)]
    failed = passed = 0
    for f in sys.argv[2:]:
        spec = importlib.util.spec_from_file_location(pathlib.Path(f).stem, repo / f)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception:
            failed += 1; print(f"IMPORT FAIL {f}"); traceback.print_exc(limit=3); continue
        for name, fn in vars(mod).items():
            if not name.startswith("test_") or not callable(fn):
                continue
            kwargs = {}
            if "tmp_path" in inspect.signature(fn).parameters:
                kwargs["tmp_path"] = pathlib.Path(tempfile.mkdtemp())
            try:
                fn(**kwargs); passed += 1
            except (Exception, SystemExit):      # argparse exits on a bad command line; report it as a failure
                failed += 1; print(f"FAIL {f}::{name}"); traceback.print_exc(limit=4)
    print(f"{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":      # spawned worker processes (multiprocessing) import this file again
    main()
