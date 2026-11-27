"""
Tests for g2ltk.plotting: styles, figure sizes and layout (without rendering with LaTeX).
"""
import pytest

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
    styling.set_screen_DPI(None)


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
    import matplotlib.pyplot as plt
    assert styling.get_screen_DPI() == plt.rcParamsDefault['figure.dpi']
    plotting.set_screen_DPI(92.6)
    plotting.configure_mpl()
    assert plt.rcParams['figure.dpi'] == pytest.approx(92.6)
    with pytest.raises(ValueError):
        plotting.set_screen_DPI(0)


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
