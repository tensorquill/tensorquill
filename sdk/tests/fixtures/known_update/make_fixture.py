"""Write one case of the known-update fixture: each rank's sessions in processes of their own, the second session of
every rank after the first session of every rank has ended.

Arguments: CASE OUT_FOLDER [LOOP]. The records go to OUT_FOLDER/records and what each session planted to
OUT_FOLDER/planted.rank<R>.session<N>.json. LOOP is `plain` (known_update_fixture.py, the default) or `lightning`
(known_update_lightning.py, the same loop trained by Lightning). The package the sessions import is the one on
PYTHONPATH."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    case, out = sys.argv[1], Path(sys.argv[2]).resolve()
    loop = "known_update_lightning.py" if sys.argv[3:] == ["lightning"] else "known_update_fixture.py"
    records = out / "records"
    records.mkdir(parents=True, exist_ok=True)
    ranks = (0,) if case == "no_rank1" else (0, 1)
    env = {key: value for key, value in os.environ.items() if not key.startswith("TENSORQUILL") or key == "TENSORQUILL_ENDPOINT"}
    for session in (1, 2):
        started = []
        for rank in ranks:
            started.append(subprocess.Popen(
                [sys.executable, "-B", str(HERE / loop), case, str(session),
                 str(out / f"planted.rank{rank}.session{session}.json")],
                env={**env, "RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": "2",
                     "TENSORQUILL_DIR": str(records), "PYTHONDONTWRITEBYTECODE": "1"},
                cwd=out, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
        for process in started:
            _, err = process.communicate(timeout=300)
            if process.returncode != 0:
                raise SystemExit(f"{case}: a session {session} process failed ({process.returncode}):\n"
                                 f"{err.decode(errors='replace')[-3000:]}")
    if case == "order":
        served(records, out / "served", ranks)


def served(records: Path, out: Path, ranks) -> None:
    """The case's records as a server takes them in two passes of its folder reader over one store, the second
    session's rows first: pass 1 holds each rank's second session, pass 2 its first, each under the rank file's own
    name (`<run_id>.rank<N>.jsonl`, with its end marker) beside the run manifest."""
    for number, (source, end) in enumerate(((lambda r: f"again-{r}.jsonl", lambda r: f"again-{r}.end.json"),
                                            (lambda r: f"known-update.rank{r}.jsonl",
                                             lambda r: f"known-update.rank{r}.end.json")), start=1):
        folder = out / f"pass{number}"
        folder.mkdir(parents=True)
        shutil.copyfile(records / "known-update.run.json", folder / "known-update.run.json")
        for rank in ranks:
            shutil.copyfile(records / source(rank), folder / f"known-update.rank{rank}.jsonl")
            shutil.copyfile(records / end(rank), folder / f"known-update.rank{rank}.end.json")


if __name__ == "__main__":
    main()
