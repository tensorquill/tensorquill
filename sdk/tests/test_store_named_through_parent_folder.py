"""`--store` given as a path with `..` in it is the folder it names, as any other path: its parts lie in the folder that holds the
store's lock. Until Dec 22, 2026 the server made the folder and the lock, then stopped with "Path contained illegal path segment"."""
import pytest

from _held_stream import Server, needs_server, put, until

pytestmark = needs_server


@pytest.mark.parametrize("store, folder", [("../beside", "beside"), ("sub/../within", "work/within"), ("./here", "work/here")])
def test_a_store_named_through_its_parent_folder_is_taken(tmp_path, store, folder):
    work = tmp_path / "work"
    (work / "sub").mkdir(parents=True)
    with Server(tmp_path, "--catalog", "off", "--flush-seconds", 0.2, store=store, cwd=work) as server:
        assert server.endpoint and server.process.poll() is None, f"--store {store} from {work.name}/: {server.said().strip()[:300]}"
        assert isinstance(put(server.endpoint, "r", 0, [1, 2]), list)
        assert until(lambda: list((tmp_path / folder / "runs/r/rank=0/attempt=1").glob("part-*.parquet")))
        assert (tmp_path / folder / "ingest.lock").exists() and (tmp_path / folder / "store.json").exists()


def test_a_store_whose_parent_folder_is_reached_through_a_link_is_refused(tmp_path):
    """`link/../store` is one folder by its text, where the lock is, and another to a program that follows the link first, as the
    judge and the command line do."""
    (tmp_path / "work").mkdir()
    (tmp_path / "far/away").mkdir(parents=True)
    (tmp_path / "work/link").symlink_to(tmp_path / "far/away")
    with Server(tmp_path, "--catalog", "off", store="link/../store", cwd=tmp_path / "work") as server:
        assert server.process.wait(20) != 0
        assert "link/../store" in server.said() and "a link" in server.said(), server.said()
