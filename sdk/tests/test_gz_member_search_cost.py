"""What `sink.read_members` reads of a gzip records file to find the whole member after one that is not complete: in
proportion to the file, also when the file is made of member headers that each declare the rest of it as their own. Counted
in bytes read from the file, not in time. The server's reader is held to the same in `lane_gz_members_test.rs`."""
import io
import struct

import pytest

from tensorquill import sink

UNIT, HOP = 25, 40


def headers_in_a_chain(count: int, after: int) -> bytes:
    """`count` member headers of the sink's, each declaring every byte to the end of the file (`after` more follow them),
    whose deflate data is a chain of stored blocks that runs over all the later headers."""
    length = HOP * UNIT - 5
    block = b"\0" + struct.pack("<HH", length, length ^ 0xFFFF)
    return b"".join(sink.gzip_member(b"")[:16] + struct.pack("<I", (count - i) * UNIT + after) + block for i in range(count))


class CountedFile(io.BytesIO):
    taken = 0

    def read(self, *args):
        data = super().read(*args)
        self.taken += len(data)
        return data


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("good", [b"", sink.gzip_member(b'{"step":1}\n')], ids=["nothing_whole", "a_whole_member_last"])
def test_the_search_for_the_next_whole_member_reads_in_proportion_to_the_file(good, final):
    chain = headers_in_a_chain(8000, len(good))
    data = chain + good
    file = CountedFile(data)
    got = sink.read_members(file, 0, len(data), final=final)
    if good:
        assert got == sink.MembersRead(sink.CUT_LINE + b'{"step":1}\n', len(data), 1, 1, False)
    elif final:
        assert got == sink.MembersRead(sink.CUT_LINE, len(data), 1, 0, False)
    else:
        assert got == sink.MembersRead(b"", 0, 0, 0, True)
    assert file.taken <= 8 * len(data), f"{file.taken} bytes read of a file of {len(data)}: {file.taken / len(data):.0f} times"
