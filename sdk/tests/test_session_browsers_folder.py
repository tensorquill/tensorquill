"""The test session gives every test a cache folder of its own (`conftest._state_home_of_the_session`). On Linux
Playwright looks for its browsers under the cache folder, so the session names the folder they were in before: the
page's browser tests could not find the installed browser in CI's server job without that (Dec 25, 2026)."""
import os
from pathlib import Path
import sys

from conftest import BROWSERS_ENV, CACHE_HOME_ENV, browsers_folder_before


def test_on_linux_the_browsers_folder_is_the_one_under_the_cache_folder_the_user_had():
    assert browsers_folder_before({}, "linux", "/home/u") == "/home/u/.cache/ms-playwright"
    assert browsers_folder_before({CACHE_HOME_ENV: ""}, "linux", "/home/u") == "/home/u/.cache/ms-playwright"
    assert browsers_folder_before({CACHE_HOME_ENV: "/c"}, "linux", "/home/u") == "/c/ms-playwright"


def test_a_folder_already_named_and_a_platform_that_does_not_look_under_the_cache_folder_are_left_alone():
    assert browsers_folder_before({BROWSERS_ENV: "/b", CACHE_HOME_ENV: "/c"}, "linux", "/home/u") is None
    for platform in ("darwin", "win32"):
        assert browsers_folder_before({CACHE_HOME_ENV: "/c"}, platform, "/home/u") is None


def test_the_session_never_sends_playwright_to_its_own_empty_cache_folder():
    named = os.environ.get(BROWSERS_ENV)
    own = str(Path(os.environ[CACHE_HOME_ENV]) / "ms-playwright")
    assert named != own
    if sys.platform.startswith("linux"):
        assert named, "on Linux the session must name the folder the browsers were in before it moved the cache"
