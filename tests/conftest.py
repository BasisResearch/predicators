"""Shared configurations for pytest.

See https://docs.pytest.org/en/6.2.x/fixture.html.
"""

from typing import Iterator

import pytest

from predicators import utils
from predicators.envs import _MOST_RECENT_ENV_INSTANCE


def pytest_addoption(parser):
    """Enable a command line flag for running tests decorated with @longrun."""
    parser.addoption('--longrun',
                     action='store_true',
                     dest="longrun",
                     default=False,
                     help="enable tests decorated with @longrun")


@pytest.fixture(autouse=True, scope="module")
def _default_config() -> None:
    """Give CFG its default settings before each module's first test.

    The settings defined in predicators/args.py exist only after a
    reset_config() call, so a test that reads one without calling
    reset_config() itself (State.pretty_str() reads
    excluded_objects_in_state_str) passed or failed depending on whether
    an earlier test in the same process had called it. Once per module,
    and not once per session, so that the settings one module chooses
    (skill_library="general", for example) do not reach the next one.
    """
    utils.reset_config()


def _restore_env_cache() -> Iterator[None]:
    """Yield, then put the env cache back as it was before.

    get_or_create_env() returns the cached env of a name, and
    get_gt_options() builds its skills from that env's types, so an env
    one test caches would otherwise reach every later test, even one
    built under another config (a partially observable Bridge env has a
    different block type) or one the test has since disconnected.
    """
    saved = dict(_MOST_RECENT_ENV_INSTANCE)
    yield
    _MOST_RECENT_ENV_INSTANCE.clear()
    _MOST_RECENT_ENV_INSTANCE.update(saved)


@pytest.fixture(autouse=True)
def _env_cache_per_test() -> Iterator[None]:
    """Undo a test's changes to the env cache when the test ends."""
    yield from _restore_env_cache()


@pytest.fixture(autouse=True, scope="module")
def _env_cache_per_module() -> Iterator[None]:
    """Undo a module's changes to the env cache when the module ends.

    pytest sets up module-scoped fixtures before function-scoped ones,
    so the snapshot of _env_cache_per_test already holds an env that a
    module-scoped fixture caches. Only this fixture drops that env.
    """
    yield from _restore_env_cache()
