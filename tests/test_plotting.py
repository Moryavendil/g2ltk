"""
Tests for g2ltk.plotting: styles, figure sizes and layout (without rendering with LaTeX).
"""
import pytest

import g2ltk

plotting = pytest.importorskip('g2ltk.plotting')
from g2ltk.plotting import styling


@pytest.fixture(autouse=True)
def restore_styles():
    """The styles, figure widths and screen resolution of the tests are not kept"""
    styledicts = dict(styling.styledicts)
    figw = dict(styling.figw)
    yield
    styling.styledicts.clear()
    styling.styledicts.update(styledicts)
    styling.set_figw(figw)


def test_styles_have_a_preamble():
    assert r'\usepackage{newtxtext}' in styling.latex_preamble('jfm')
    assert r'\parindent' in styling.latex_preamble()
    assert 'THÈSE' not in styling.latex_preamble('presentation')


def test_unknown_style_raises():
    with pytest.raises(ValueError, match='thesis'):
        styling.fetch_styledict('thesis')


def test_register_style():
    preamble = r'\newcommand{\Rey}{\textit{Re}}'
    plotting.register_style('mine', {'fontsize': 7, 'latex_preamble': preamble, 'figw': {'simple': 2.}})
    assert styling.styled('fontsize', 'mine') == 7
    assert styling.styled('textfontsize', 'mine') == styling.styled('textfontsize')  # from the default style
    assert preamble in styling.latex_preamble('mine')
    plotting.configure_mpl(style='mine')
    assert plotting.figsize('simple') == pytest.approx((2., 2. / 1.618))


def test_register_style_with_unknown_setting():
    with pytest.raises(ValueError, match='fontsise'):
        plotting.register_style('mine', {'fontsise': 7})


def test_screen_dpi():
    import matplotlib
    import matplotlib.pyplot as plt
    assert g2ltk.settings.screen_dpi is None
    assert styling.get_screen_dpi() == plt.rcParamsDefault['figure.dpi']
    with matplotlib.rc_context(), g2ltk.using(screen_dpi=92.6):
        assert styling.get_screen_dpi() == pytest.approx(92.6)
        plotting.configure_mpl()
        assert plt.rcParams['figure.dpi'] == pytest.approx(92.6)
    assert styling.get_screen_dpi() == plt.rcParamsDefault['figure.dpi']


def test_figsize():
    assert plotting.figsize(254, 127) == pytest.approx((10., 5.))
    assert plotting.figsize(4, 2, unit='in') == pytest.approx((4., 2.))
    assert plotting.figsize(100, ratio=2) == pytest.approx((100 / 25.4, 50 / 25.4))


@pytest.mark.parametrize('kwargs', [{'w': 'enormous'}, {'w': 100, 'unit': 'km'}, {'w': 100, 'h': 'enormous'}])
def test_figsize_invalid(kwargs):
    with pytest.raises(ValueError):
        plotting.figsize(**kwargs)


def test_subplots_adjust_unknown_unit():
    import matplotlib.pyplot as plt
    fig = plt.figure()
    try:
        with pytest.raises(ValueError, match='km'):
            plotting.subplots_adjust(fig, left=10, unit='km')
    finally:
        plt.close(fig)


def test_cmap_from_white():
    cmap = plotting.cmap_from_white('#ff0000')
    assert cmap(0.) == pytest.approx((1., 1., 1., 1.))
    assert cmap(1.) == pytest.approx((1., 0., 0., 1.))


@pytest.fixture
def figure():
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(1, 1))
    plt.plot([0, 1], [0, 1])
    plt.axis('off')  # no text: saved without LaTeX, even when text.usetex is set
    yield fig
    plt.close(fig)


def test_save_figure_in_a_directory(figure, tmp_path):
    directory = tmp_path / 'paper' / 'figures'  # created, with its parents
    plotting.save_figure('line', directory=directory, dpi=50)
    assert sorted(path.name for path in directory.iterdir()) == ['line.pdf', 'line.png', 'line.svg']
    plotting.save_figure('line_image', imageonly=True, directory=str(directory))
    assert (directory / 'line_image.jpg').is_file()


def test_save_figure_in_figures_by_default(figure, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plotting.save_figure('line', imageonly=True)
    assert (tmp_path / 'figures' / 'line.jpg').is_file()


def test_save_figure_in_the_figures_directory_setting(figure, tmp_path):
    import matplotlib
    with matplotlib.rc_context({'text.usetex': False}), g2ltk.using(figures_directory=tmp_path / 'from_settings'):
        plotting.save_figure('line', imageonly=True)
        plotting.saveif('not_saved', imageonly=True)  # LaTeX is not active
    assert sorted(path.name for path in (tmp_path / 'from_settings').iterdir()) == ['line.jpg']


def test_saveif_in_a_directory(figure, tmp_path):
    import matplotlib
    with matplotlib.rc_context({'text.usetex': False}):
        plotting.saveif('line', imageonly=True, directory=tmp_path)  # LaTeX not active: not saved
        assert list(tmp_path.iterdir()) == []
    with matplotlib.rc_context({'text.usetex': True}):
        plotting.saveif('line', imageonly=True, directory=tmp_path)
    assert (tmp_path / 'line.jpg').is_file()


def test_ipython_is_imported_only_by_the_voila_helpers():
    import os
    import subprocess
    import sys
    code = ("import sys, g2ltk.plotting as plotting; assert 'IPython' not in sys.modules; "
            "plotting.end_slide(); assert 'IPython' not in sys.modules; "  # outside Voilà: does nothing
            "plotting.apply_css(); assert 'IPython' in sys.modules")
    subprocess.run([sys.executable, '-c', code], check=True, env={**os.environ, 'MPLBACKEND': 'Agg'})


def test_voila_helpers_display_html(monkeypatch, capsys):
    import matplotlib
    monkeypatch.setenv('SERVER_SOFTWARE', 'voila/0.5.8')
    assert plotting.is_voila_active()
    with matplotlib.rc_context():
        plotting.apply_css()
    plotting.end_slide('Next')
    assert capsys.readouterr().out.count('<IPython.core.display.HTML object>') == 2  # displayed outside a notebook


def test_voila_helpers_without_ipython(monkeypatch):
    import matplotlib
    from g2ltk import _optional
    real_find_spec = _optional.find_spec
    monkeypatch.setattr(_optional, 'find_spec', lambda name: None if name == 'IPython' else real_find_spec(name))
    with matplotlib.rc_context(), pytest.raises(ModuleNotFoundError, match=r'ipython.*g2ltk\[plot\]'):
        plotting.apply_css()


def test_plotting_does_not_import_fourier():
    # g2ltk.fourier (and scipy.signal) took 0.2 s to import, for attenuate_power only (now attenuate_amplitude, in
    # g2ltk.arrtools)
    import subprocess
    import sys
    code = "import sys, g2ltk.plotting; assert 'g2ltk.fourier' not in sys.modules, 'g2ltk.fourier is imported'"
    subprocess.run([sys.executable, '-c', code], check=True)
