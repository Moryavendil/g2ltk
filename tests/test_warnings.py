"""
Tests for the warnings of g2ltk (G2LWarning, issued with throw_warning): they point to the code calling g2ltk.

throw_warning uses the skip_file_prefixes of warnings.warn since Python 3.12, and finds the same frame itself before:
each test runs both ways (the first one only from Python 3.12).
"""
import linecache
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

import g2ltk
from g2ltk import arrtools


@pytest.fixture(params=[pytest.param(True, id='skip_file_prefixes',
                                     marks=pytest.mark.skipif(sys.version_info < (3, 12),
                                                              reason='skip_file_prefixes: Python 3.12 and later')),
                        pytest.param(False, id='frames found by throw_warning')])
def warning_attribution(request, monkeypatch):
    monkeypatch.setattr(g2ltk, '_HAS_SKIP_FILE_PREFIXES', request.param)


def test_warnings_point_to_the_code_calling_g2ltk(warning_attribution):
    # issued two calls deep in g2ltk (span calls step, which warns): attributed to the line of this test
    with pytest.warns(g2ltk.G2LWarning, match='not regularly spaced') as record:
        arrtools.span(np.array([0., 1., 3.]))
    assert record[0].filename == __file__
    assert 'arrtools.span(' in linecache.getline(record[0].filename, record[0].lineno)


def test_a_warning_is_shown_once_for_each_line_of_the_calling_code(warning_attribution):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('default', g2ltk.G2LWarning)  # the default action of Python
        for _ in range(3):
            arrtools.step(np.array([0., 1., 3.]))
        arrtools.step(np.array([0., 1., 3.]))  # another line
    assert len(record) == 2
    assert record[0].lineno != record[1].lineno


def test_warnings_can_be_turned_into_errors(warning_attribution):
    with warnings.catch_warnings():
        warnings.simplefilter('error', g2ltk.G2LWarning)
        with pytest.raises(g2ltk.G2LWarning, match='not regularly spaced'):
            arrtools.step(np.array([0., 1., 3.]))


def test_warning_text_is_the_one_given(warning_attribution):
    with pytest.warns(g2ltk.G2LWarning) as record:
        g2ltk.throw_warning('the text')
    assert str(record[0].message) == 'the text'  # without prefix
    assert record[0].filename == __file__


def test_warning_issued_when_g2ltk_is_imported_points_to_the_import():
    # an invalid environment variable, warned about while g2ltk is imported (through the frames of importlib)
    code = 'import warnings\nwarnings.simplefilter("always")\nimport g2ltk\n'
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True,
                            env={**os.environ, 'G2LTK_SCREEN_DPI': 'ninety'})
    assert '<string>:3: G2LWarning: The environment variable G2LTK_SCREEN_DPI is ignored' in result.stderr
