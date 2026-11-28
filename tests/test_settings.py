"""
Tests for the settings of g2ltk (g2ltk.settings, g2ltk.using) and for its constants.
"""
import asyncio
import inspect
import json
import os
import subprocess
import sys
import threading

import pytest

import g2ltk
from g2ltk import settings, using

PATH_SETTINGS = ['root_path', 'cache_directory', 'figures_directory']


### DEFAULTS, ASSIGNMENT AND CHECKS

def test_defaults_are_in_the_current_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert settings.root_path == str(tmp_path)
    assert settings.cache_directory == str(tmp_path / '.datacache')
    assert settings.figures_directory == str(tmp_path / 'figures')
    assert settings.screen_dpi is None
    # the default folders follow the current folder
    (tmp_path / 'elsewhere').mkdir()
    monkeypatch.chdir(tmp_path / 'elsewhere')
    assert settings.root_path == str(tmp_path / 'elsewhere')
    assert settings.cache_directory == str(tmp_path / 'elsewhere' / '.datacache')


@pytest.mark.parametrize('name', PATH_SETTINGS)
def test_paths_are_made_absolute_when_set(name, tmp_path, monkeypatch):
    (tmp_path / 'folder').mkdir()
    monkeypatch.chdir(tmp_path)
    setattr(settings, name, 'folder')
    assert getattr(settings, name) == str(tmp_path / 'folder')
    monkeypatch.chdir(tmp_path / 'folder')  # changing the current folder afterwards does not change it
    assert getattr(settings, name) == str(tmp_path / 'folder')
    setattr(settings, name, tmp_path / 'folder')  # path-like
    assert getattr(settings, name) == str(tmp_path / 'folder')


@pytest.mark.parametrize('name', PATH_SETTINGS)
def test_home_is_expanded(name, tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('USERPROFILE', str(tmp_path))  # Windows
    setattr(settings, name, os.path.join('~', ''))
    assert getattr(settings, name) == str(tmp_path)


def test_none_goes_back_to_the_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings.cache_directory = '/somewhere/cache'
    settings.screen_dpi = 92.6
    settings.cache_directory = None
    settings.screen_dpi = None
    assert settings.cache_directory == str(tmp_path / '.datacache')
    assert settings.screen_dpi is None


def test_root_path_must_be_a_folder(tmp_path):
    with pytest.raises(NotADirectoryError, match='root_path'):
        settings.root_path = tmp_path / 'missing'
    (tmp_path / 'file').write_text('')
    with pytest.raises(NotADirectoryError):
        settings.root_path = tmp_path / 'file'
    assert settings.root_path == os.getcwd()  # unchanged


def test_other_folders_are_created_when_needed(tmp_path):
    settings.cache_directory = tmp_path / 'not' / 'yet'  # does not need to exist
    settings.figures_directory = tmp_path / 'not' / 'yet' / 'either'
    assert not os.path.exists(tmp_path / 'not')


@pytest.mark.parametrize('name, value, error', [
    ('root_path', 3, TypeError), ('cache_directory', b'bytes', TypeError), ('figures_directory', '', ValueError),
    ('screen_dpi', 0, ValueError), ('screen_dpi', -92.6, ValueError), ('screen_dpi', float('nan'), ValueError),
    ('screen_dpi', float('inf'), ValueError), ('screen_dpi', 'ninety', ValueError), ('screen_dpi', True, TypeError),
    ('screen_dpi', [92.6], TypeError),
])
def test_invalid_values_raise(name, value, error):
    with pytest.raises(error, match=name):
        setattr(settings, name, value)
    with pytest.raises(error, match=name):
        with using(**{name: value}):
            pass


def test_screen_dpi_is_a_float():
    settings.screen_dpi = 92
    assert settings.screen_dpi == 92. and isinstance(settings.screen_dpi, float)
    settings.screen_dpi = '96.5'  # as from an environment variable
    assert settings.screen_dpi == 96.5


def test_unknown_setting_raises():
    with pytest.raises(AttributeError):
        settings.root_paht = '.'
    with pytest.raises(TypeError, match='root_paht'):
        with using(root_paht='.'):
            pass


def test_reset_and_repr(tmp_path):
    settings.cache_directory = tmp_path
    settings.screen_dpi = 92.6
    assert repr(settings) == (f'Settings(root_path={os.getcwd()!r}, cache_directory={str(tmp_path)!r}, '
                              f'figures_directory={os.path.join(os.getcwd(), "figures")!r}, screen_dpi=92.6)')
    settings.reset()
    assert settings.cache_directory == os.path.join(os.getcwd(), '.datacache')
    assert settings.screen_dpi is None


def test_settings_is_an_instance_of_settings():
    assert isinstance(g2ltk.settings, g2ltk.Settings)


### USING

def test_using_sets_for_the_block_and_restores(tmp_path):
    settings.screen_dpi = 100
    with using(screen_dpi=92.6, cache_directory=tmp_path) as current:
        assert current is settings
        assert settings.screen_dpi == 92.6
        assert settings.cache_directory == str(tmp_path)
        with using(screen_dpi=120):  # nested
            assert settings.screen_dpi == 120
            assert settings.cache_directory == str(tmp_path)
        assert settings.screen_dpi == 92.6
    assert settings.screen_dpi == 100
    assert settings.cache_directory == os.path.join(os.getcwd(), '.datacache')


def test_using_restores_after_an_error():
    with pytest.raises(RuntimeError):
        with using(screen_dpi=92.6):
            raise RuntimeError
    assert settings.screen_dpi is None


def test_using_none_gives_the_default_in_the_block():
    settings.screen_dpi = 92.6
    with using(screen_dpi=None):
        assert settings.screen_dpi is None
    assert settings.screen_dpi == 92.6


def test_assigning_in_a_block_of_using():
    with using(screen_dpi=92.6):
        settings.screen_dpi = 120  # for the session, but the block keeps its own value
        assert settings.screen_dpi == 92.6
    assert settings.screen_dpi == 120


def test_using_as_decorator():
    @using(screen_dpi=92.6)
    def dpi():
        return settings.screen_dpi

    assert dpi() == 92.6
    assert settings.screen_dpi is None


def test_using_applies_only_to_its_thread():
    # Two threads in using blocks at the same time each see their own value; the others see the session's
    settings.screen_dpi = 100.
    barrier = threading.Barrier(3, timeout=10)
    seen = {}

    def work(name, dpi):
        with using(screen_dpi=dpi):
            barrier.wait()  # both blocks are open
            seen[name] = settings.screen_dpi
            barrier.wait()

    threads = [threading.Thread(target=work, args=(name, dpi)) for name, dpi in [('a', 92.6), ('b', 120.)]]
    for thread in threads:
        thread.start()
    barrier.wait()
    seen['main'] = settings.screen_dpi
    barrier.wait()
    for thread in threads:
        thread.join()
    assert seen == {'a': 92.6, 'b': 120., 'main': 100.}


def test_assignment_applies_to_every_thread():
    settings.screen_dpi = 92.6
    seen = []
    thread = threading.Thread(target=lambda: seen.append(settings.screen_dpi))
    thread.start()
    thread.join()
    assert seen == [92.6]


def test_using_applies_only_to_its_asyncio_task():
    async def work(dpi):
        with using(screen_dpi=dpi):
            await asyncio.sleep(0.01)  # the other task runs meanwhile, in its own block
            return settings.screen_dpi

    async def main():
        return await asyncio.gather(work(92.6), work(120.))

    assert asyncio.run(main()) == [92.6, 120.]
    assert settings.screen_dpi is None


### ENVIRONMENT VARIABLES

def run_with_environment(code, environment, cwd):
    """Runs code in a new Python with these environment variables, and returns what it prints (JSON) and its warnings"""
    env = {name: value for name, value in os.environ.items() if not name.startswith('G2LTK_')}
    env.update(environment)
    result = subprocess.run([sys.executable, '-W', 'always', '-c', code], env=env, cwd=cwd, capture_output=True,
                            text=True, check=True)
    return json.loads(result.stdout), result.stderr


SHOW_SETTINGS = ('import json, g2ltk; s = g2ltk.settings; print(json.dumps([s.root_path, s.cache_directory, '
                 's.figures_directory, s.screen_dpi]))')


def test_environment_variables(tmp_path):
    (tmp_path / 'data').mkdir()
    values, warnings = run_with_environment(SHOW_SETTINGS, {
        'G2LTK_ROOT_PATH': str(tmp_path / 'data'), 'G2LTK_CACHE_DIR': 'cache', 'G2LTK_FIGURES_DIR': '~/figs',
        'G2LTK_SCREEN_DPI': '92.6', 'HOME': str(tmp_path), 'USERPROFILE': str(tmp_path)}, cwd=tmp_path)
    assert values == [str(tmp_path / 'data'), str(tmp_path / 'cache'), str(tmp_path / 'figs'), 92.6]
    assert 'G2LWarning' not in warnings


def test_invalid_environment_variables_are_warned_about_and_ignored(tmp_path):
    values, warnings = run_with_environment(SHOW_SETTINGS, {
        'G2LTK_ROOT_PATH': str(tmp_path / 'missing'), 'G2LTK_SCREEN_DPI': 'ninety'}, cwd=tmp_path)
    assert values[0] == str(tmp_path) and values[3] is None
    assert 'G2LWarning' in warnings and 'G2LTK_ROOT_PATH' in warnings and 'G2LTK_SCREEN_DPI' in warnings


def test_priority_of_using_assignment_environment(tmp_path):
    code = '''
import json, g2ltk
s = g2ltk.settings
seen = [s.screen_dpi]               # environment
s.screen_dpi = 100                  # assigned
seen.append(s.screen_dpi)
with g2ltk.using(screen_dpi=120):   # using
    seen.append(s.screen_dpi)
with g2ltk.using(screen_dpi=None):  # using None: the environment variable
    seen.append(s.screen_dpi)
s.reset()
seen.append(s.screen_dpi)
print(json.dumps(seen))
'''
    values, _ = run_with_environment(code, {'G2LTK_SCREEN_DPI': '92.6'}, cwd=tmp_path)
    assert values == [92.6, 100, 120, 92.6, 92.6]


### CONSTANTS

def test_force_print_pads_to_the_display_width(capsys):
    assert g2ltk.DISPLAY_WIDTH == 80
    g2ltk.force_print('text')
    assert capsys.readouterr().out == '\rtext' + ' ' * (g2ltk.DISPLAY_WIDTH - 4) + '\n'


def test_fourier_defaults_are_constants():
    from g2ltk import fourier
    assert fourier.DEFAULT_WINDOW == 'boxcar'
    for function in [fourier.ft1d, fourier.rpsd1d, fourier.psd2d, fourier.rft2d, fourier.welch1d]:
        assert inspect.signature(function).parameters['window'].default == fourier.DEFAULT_WINDOW
    for function in [fourier.peak_contour2d, fourier.peak_vicinity2d, fourier.power_near_peak2d]:
        parameters = inspect.signature(function).parameters
        assert parameters['peak_max_area'].default == fourier.DEFAULT_PEAK_MAX_AREA == 100
        assert parameters['peak_min_circularity'].default == fourier.DEFAULT_PEAK_MIN_CIRCULARITY == .3


def test_set_verbose_default_is_a_constant():
    from g2ltk import customlog
    assert inspect.signature(customlog.set_verbose).parameters['verbose'].default == customlog.DEFAULT_VERBOSITY


def test_no_module_level_settings_left():
    # the settings are in g2ltk.settings, not in variables of the modules
    from g2ltk import datasaving
    assert not hasattr(datasaving, 'save_directory') and not hasattr(datasaving, 'index_path')
    vr = pytest.importorskip('g2ltk.videoreading')
    assert not hasattr(vr, '__ROOT_PATH__')
    plotting = pytest.importorskip('g2ltk.plotting')
    assert not hasattr(plotting, 'set_screen_dpi') and not hasattr(plotting.styling, '_screen_dpi')
