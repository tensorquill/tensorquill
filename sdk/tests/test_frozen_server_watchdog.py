"""What the status of a run says once a server that was frozen (SIGSTOP here, as a paused container or virtual machine is) goes
on, with the real server and a sender that stepped all the time."""
import signal
import threading
import time

from _row_stream import Sender, Server, needs_server, until

pytestmark = needs_server


def test_a_server_that_was_frozen_does_not_call_its_senders_stalled(tmp_path):
    """Frozen for longer than `--critical-seconds`: no status written after it may say what the frozen time would say. Until
    Dec 22, 2026 the first one read stalled, for 10 to 50 ms at this pace and for up to a whole `--watchdog-seconds`."""
    options = ("--flush-steps", 1, "--watchdog-seconds", 0.5, "--silent-seconds", 4, "--critical-seconds", 6, "--silent-factor", 0,
               "--keepalive-seconds", 0)
    with Server(tmp_path, *options) as server:
        sender, stop = Sender(server, "r"), threading.Event()

        def steps():
            step = 0
            while not stop.is_set():
                sender.send(step)
                step += 1
                time.sleep(0.2)

        thread = threading.Thread(target=steps, daemon=True)
        thread.start()
        try:
            assert until(lambda: (server.status("r") or {}).get("summary") == "active"), server.said()
            time.sleep(1.5)
            server.process.send_signal(signal.SIGSTOP)
            time.sleep(8)
            before = server.status("r")["written_at_ms"]
            server.process.send_signal(signal.SIGCONT)
            said, end = [], time.monotonic() + 3
            while time.monotonic() < end:
                status = server.status("r")
                if status and status["written_at_ms"] != before:
                    now = (status["summary"], [(i["kind"], i["severity"]) for i in status["incidents"]])
                    if not said or said[-1] != now:
                        said.append(now)
                time.sleep(0.002)
        finally:
            stop.set()
            thread.join(20)
        sender.close()
    assert said == [("active", [])], f"written after the thaw: {said}"
