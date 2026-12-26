"""CI-only pytest plugin of the three-seeds job: with --file-order-seed=N the test files run in an order drawn from N
(their paths sorted, then shuffled by random.Random(N)), and the tests of each file keep their order. Without the
option it changes nothing."""
import random

import pytest


def pytest_addoption(parser):
    parser.addoption("--file-order-seed", type=int, default=None, help="run the test files in an order drawn from this seed")


def pytest_report_header(config):
    seed = config.getoption("file_order_seed")
    return None if seed is None else f"test files in the order drawn from seed {seed}"


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(session, config, items):
    seed = config.getoption("file_order_seed")
    if seed is None:
        return
    by_file = {}
    for item in items:
        by_file.setdefault(item.nodeid.split("::", 1)[0], []).append(item)
    files = sorted(by_file)
    random.Random(seed).shuffle(files)
    items[:] = [item for name in files for item in by_file[name]]
