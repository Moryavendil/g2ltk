"""
Tests that the API reference of the documentation (docs/source/api/*.rst) lists every public function and class of
g2ltk, and nothing that does not exist.

The API pages list the functions one by one (``.. autofunction:: get_frames``), because Sphinx's automodule only
shows the functions defined in a package itself, not the ones it imports from its modules: a new function must be
added to its page, which these tests remind. The pages and the modules are read as text, so these tests run without
Sphinx and without the optional dependencies.
"""
import ast
import re
from pathlib import Path

import pytest

from test_reexports import REEXPORTS, declared_all, module_path, module_tree

API_DIR = Path(__file__).resolve().parent.parent / 'docs' / 'source' / 'api'

# The modules documented in the API reference, under the name users import them by. The functions that g2ltk gets from
# g2ltk.customlog are documented in g2ltk.customlog (on the logging page), not a second time in g2ltk.
API_MODULES = ['g2ltk', 'g2ltk.customlog', 'g2ltk.arrtools', 'g2ltk.fourier', 'g2ltk.plotting',
               'g2ltk.plotting.styling', 'g2ltk.videoreading', 'g2ltk.datasaving']
DOCUMENTED_ELSEWHERE = {'g2ltk': ['g2ltk.customlog']}

DIRECTIVE = re.compile(r'^\.\. (currentmodule|module|automodule|autofunction|autoclass|autoexception)::\s*(\S+)')


def functions_and_classes(tree: ast.Module) -> set:
    return {node.name for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.name.startswith('_')}


def expected_names(module: str) -> set:
    """The public functions and classes of a module, including the ones it re-exports from its modules"""
    tree = module_tree(module)
    exported = declared_all(tree)
    names = {name for name in functions_and_classes(tree) if exported is None or name in exported}
    for imported in REEXPORTS.get(module, []):
        if imported not in DOCUMENTED_ELSEWHERE.get(module, []):
            imported_tree = module_tree(imported)
            names |= set(declared_all(imported_tree)) & functions_and_classes(imported_tree)
    return {f'{module}.{name}' for name in names}


def bound_names(module: str) -> set:
    """Every name bound at the top level of a module: what can be documented as module.<name>"""
    names = set()
    for statement in ast.parse(module_path(module).read_text(encoding='utf-8')).body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(statement.name)
        elif isinstance(statement, (ast.Import, ast.ImportFrom)):
            names.update((alias.asname or alias.name).split('.')[0] for alias in statement.names)
        elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            names.update(node.id for target in targets for node in ast.walk(target) if isinstance(node, ast.Name))
    return names


def documented_names() -> dict:
    """{documented name: 'page:line'} for the autofunction and autoclass directives of the API pages"""
    documented = {}
    for page in sorted(API_DIR.glob('*.rst')):
        current_module = None
        for number, line in enumerate(page.read_text(encoding='utf-8').splitlines(), start=1):
            match = DIRECTIVE.match(line)
            if not match:
                continue
            directive, target = match.groups()
            if directive in ('currentmodule', 'module', 'automodule'):
                current_module = target
                continue
            name = target if target.startswith('g2ltk.') or current_module is None else f'{current_module}.{target}'
            location = f'{page.name}:{number}'
            assert name not in documented, f'{name} is documented twice: {documented[name]} and {location}'
            documented[name] = location
    return documented


DOCUMENTED = documented_names()


def test_api_pages_are_found():
    # guards against the search silently finding nothing
    assert 'g2ltk.videoreading.get_frames' in DOCUMENTED
    assert 'g2ltk.fourier.rft2d' in expected_names('g2ltk.fourier')


@pytest.mark.parametrize('module', API_MODULES)
def test_every_function_is_documented(module):
    missing = sorted(expected_names(module) - set(DOCUMENTED))
    assert not missing, (f'These functions of {module} are not in the API reference: {missing}. Add them to its page '
                         f'in docs/source/api/ (.. autofunction:: name, after .. currentmodule:: {module})')


def test_documented_functions_exist():
    unknown = {name: location for name, location in DOCUMENTED.items()
               if name.rpartition('.')[0] not in API_MODULES
               or name.rpartition('.')[2] not in bound_names(name.rpartition('.')[0])}
    assert not unknown, (f'The API reference documents names that g2ltk does not have (any more): {unknown}. '
                         f'Remove them, or add their module to API_MODULES in {Path(__file__).name}')
