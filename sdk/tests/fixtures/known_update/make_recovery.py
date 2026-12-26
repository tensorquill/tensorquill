"""Write one case of recovery_fixture.py: each rank's two sessions (three for `again`) in processes of their own,
every rank's next session after every rank's last one has ended, as make_fixture.py does for the known-update cases.

Arguments: CASE OUT_FOLDER [ENDPOINT [SESSION]]. The records go to OUT_FOLDER/records and what each session planted
to OUT_FOLDER/planted.rank<R>.session<N>.json; with ENDPOINT (not empty), each session also sends its rows there by
DoPut with the SDK's own sender (TENSORQUILL_ENDPOINT); with SESSION, that session alone runs. The package the
sessions import is the one on PYTHONPATH."""

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    case, out = sys.argv[1], Path(sys.argv[2]).resolve()
    records = out / "records"
    records.mkdir(parents=True, exist_ok=True)
    env = {key: value for key, value in os.environ.items() if not key.startswith("TENSORQUILL")}
    if len(sys.argv) > 3 and sys.argv[3]:
        env["TENSORQUILL_ENDPOINT"] = sys.argv[3]
    for session in (int(sys.argv[4]),) if len(sys.argv) > 4 else (1, 2, 3) if case == "again" else (1, 2):
        started = []
        for rank in (0, 1):
            started.append(subprocess.Popen(
                [sys.executable, "-B", str(HERE / "recovery_fixture.py"), case, str(session),
                 str(out / f"planted.rank{rank}.session{session}.json")],
                env={**env, "RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": "2",
                     "TENSORQUILL_DIR": str(records), "PYTHONDONTWRITEBYTECODE": "1"},
                cwd=out, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
        for process in started:
            _, err = process.communicate(timeout=600)
            if process.returncode != 0:
                raise SystemExit(f"{case}: a session {session} process failed ({process.returncode}):\n"
                                 f"{err.decode(errors='replace')[-3000:]}")


if __name__ == "__main__":
    main()
