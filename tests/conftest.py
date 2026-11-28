"""
Fixtures shared by the tests.
"""
import pytest

import g2ltk


@pytest.fixture(autouse=True)
def isolated_settings():
    """The settings that a test assigns (g2ltk.settings.root_path = ...) are forgotten after it."""
    yield
    g2ltk.settings.reset()
