"""The read API speaks HTTP/1.1 and nothing else, on the real server: its timeouts and its places are kept by watching an HTTP/1.1
connection, so a client that starts HTTP/2 without TLS (`curl --http2-prior-knowledge`, an h2c proxy) is closed before it is served.
Until Dec 22, 2026 it was answered, and 128 such clients that closed while an answer waited for their window kept every place of the
read API until the server ended."""
import contextlib
import select
import socket
import struct

import pytest

from _store_server import Server, get, needs_server, until

pytestmark = needs_server

PREFACE = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n"


def http1(address):
    return f"GET /v1/status HTTP/1.1\r\nHost: {address}\r\n\r\n".encode()


def frame(kind, flags, stream, body=b""):
    return struct.pack(">I", len(body))[1:] + bytes([kind, flags]) + struct.pack(">I", stream) + body


def http2(address):
    """The preface, a first window of 0 bytes, and one GET (RFC 9113; HPACK literals with no index)."""
    path, host = b"/v1/status", address.encode()
    head = b"\x82\x86\x04" + bytes([len(path)]) + path + b"\x01" + bytes([len(host)]) + host
    return PREFACE + frame(4, 0, 0, struct.pack(">HI", 4, 0)) + frame(4, 1, 0) + frame(1, 5, 1, head)


def connect(server):
    host, port = server.http.rsplit(":", 1)
    return socket.create_connection((host, int(port)), 20)


def read_until_quiet(clients):
    """Takes what the server sends each client, until nothing has come for 1.5 s or every one is closed."""
    open_yet = list(clients)
    while ready := select.select(open_yet, [], [], 1.5)[0]:
        for client in ready:
            try:
                came = client.recv(65536)
            except ConnectionError:
                came = b""
            if not came:
                open_yet.remove(client)
        if not open_yet:
            break


def first_answer(client):
    """The first bytes the server sends, none when it closes without any (a reset is a close too)."""
    try:
        return client.recv(65536)
    except ConnectionError:
        return b""


@pytest.mark.parametrize("asked", [http1, http2])
def test_clients_that_are_gone_free_their_places(tmp_path, asked):
    with Server(tmp_path / "store", tmp_path / "state") as server:
        clients = [connect(server) for _ in range(128)]
        for client in clients:
            client.sendall(asked(server.http))
        read_until_quiet(clients)  # so that each close is an orderly end (FIN) and not a reset, which freed the places
        for client in clients:
            client.close()
        until(lambda: get(server, "/v1/runs")[0] == 200, 35)
        status, body = get(server, "/v1/runs")
    assert status == 200, f"35 s after its 128 clients closed the read API answers {status}: {body}"


@pytest.mark.parametrize("cut", [len(PREFACE), 5])
def test_http2_without_tls_is_closed_without_an_answer(tmp_path, cut):
    """Sent whole, or cut inside its preface as a slow network may; what HTTP/1.1 clients get beside it is unchanged."""
    with Server(tmp_path / "store", tmp_path / "state") as server, connect(server) as client:
        client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sent = http2(server.http)
        client.sendall(sent[:cut])
        with connect(server) as other:
            other.sendall(http1(server.http))
            assert other.recv(65536).startswith(b"HTTP/1.1 200 OK")
        with contextlib.suppress(ConnectionError):
            client.sendall(sent[cut:])
        said = first_answer(client)
    assert said == b"", f"an HTTP/2 client was answered with {said[:40]!r}"
