"""
Tests for the names that the packages of g2ltk import from their modules (re-exports).

A package gets the public functions of its modules by importing them by name, e.g. in g2ltk.videoreading
``from .reading_gcv import (find_available_gcv, is_this_a_gcv, ...)``. There is no ``import *`` in g2ltk: it copies
names without saying which, so neither the reader nor the tools (linters, IDEs) can tell where a name comes from.

Every re-exported module lists its public names in its ``__all__``, and the package imports exactly these names: a new
function cannot be forgotten in the package, and the imports of the module (numpy, typing, ...) do not leak into it.

The modules are read, not imported, so these tests also run without the optional dependencies.
"""
import ast
import importlib.util
from pathlib import Path

import pytest

PACKAGE_DIR = Path(importlib.util.find_spec('g2ltk').origin).parent

# The modules that import all the public names of other modules: {importing module: [imported modules]}.
# Add a module here when a package re-exports it.
REEXPORTS = {
    'g2ltk': ['g2ltk.customlog', 'g2ltk._settings'],
    'g2ltk.fourier': ['g2ltk.fourier.FFT1D', 'g2ltk.fourier.FFT2D'],
    'g2ltk.plotting': ['g2ltk.plotting.colorscheme', 'g2ltk.plotting.figlayout', 'g2ltk.plotting.axessetup',
                       'g2ltk.plotting.voila'],
    'g2ltk.plotting.styling': ['g2ltk.plotting.styling.latexstyles'],
    'g2ltk.videoreading': ['g2ltk._acquisition_paths', 'g2ltk.videoreading.reading_gcv',
                           'g2ltk.videoreading.reading_tiffs', 'g2ltk.videoreading.reading_videotags',
                           'g2ltk.videoreading.reading_mkv', 'g2ltk.videoreading.reading_mp4',
                           'g2ltk.videoreading.reading_mov', 'g2ltk.videoreading.reading_avi',
                           'g2ltk.videoreading.saving_videos'],
}
REEXPORTED_MODULES = sorted({imported for modules in REEXPORTS.values() for imported in modules})
REEXPORT_PAIRS = [(importer, imported) for importer, modules in REEXPORTS.items() for imported in modules]

# Public names deliberately left out of the __all__ of their module
NOT_EXPORTED = {
    # usable as g2ltk.customlog.<name>, but kept out of the top-level g2ltk namespace
    'g2ltk.customlog': {'G2LFormatter', 'DEFAULT_VERBOSITY'},
}


def module_name(path: Path) -> str:
    parts = path.relative_to(PACKAGE_DIR.parent).with_suffix('').parts
    return '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)


def module_path(name: str) -> Path:
    path = PACKAGE_DIR.parent.joinpath(*name.split('.'))
    return path / '__init__.py' if path.is_dir() else path.with_suffix('.py')


def module_tree(name: str) -> ast.Module:
    return ast.parse(module_path(name).read_text(encoding='utf-8'))


def imported_module(importer: str, is_package: bool, node: ast.ImportFrom) -> str:
    """The absolute name of the module that a `from ... import ...` statement of the module importer imports from"""
    if not node.level:
        return node.module
    package = importer if is_package else importer.rpartition('.')[0]
    base = package.split('.')[:len(package.split('.')) - node.level + 1]
    return '.'.join(base + ([node.module] if node.module else []))


def names_imported_from(importer: str, imported: str) -> set:
    """The names that the module importer imports from the module imported, at its top level"""
    path = module_path(importer)
    names = set()
    for statement in ast.parse(path.read_text(encoding='utf-8')).body:
        if (isinstance(statement, ast.ImportFrom)
                and imported_module(importer, path.name == '__init__.py', statement) == imported):
            names.update(alias.name for alias in statement.names)
    return names


def declared_all(tree: ast.Module):
    """The value of the __all__ of a module, or None if it has none."""
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and any(isinstance(target, ast.Name) and target.id == '__all__'
                                                     for target in statement.targets):
            return ast.literal_eval(statement.value)
    return None


def defined_names(tree: ast.Module) -> set:
    """The names a module binds at its top level, other than by importing them."""
    names = set()

    def collect(statements):
        for statement in statements:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(statement.name)
            elif isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.For)):
                targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
                for target in targets:
                    names.update(node.id for node in ast.walk(target)
                                 if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
            if isinstance(statement, (ast.If, ast.For, ast.While, ast.With, ast.Try)):
                for field in ('body', 'orelse', 'finalbody'):
                    collect(getattr(statement, field, []))
                for handler in getattr(statement, 'handlers', []):
                    collect(handler.body)

    collect(tree.body)
    return names


def test_no_star_import():
    star_imports = []
    for path in sorted(PACKAGE_DIR.rglob('*.py')):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.ImportFrom) and any(alias.name == '*' for alias in node.names):
                star_imports.append(f'{path.relative_to(PACKAGE_DIR.parent)}:{node.lineno}')
    assert not star_imports, (f'import * in g2ltk: {star_imports}. Import the names explicitly, and if a package '
                              f're-exports a module, add it to REEXPORTS in {Path(__file__).name}')


def test_reexports_are_found():
    # guards against the import search silently finding nothing
    assert 'is_this_a_gcv' in names_imported_from('g2ltk.videoreading', 'g2ltk.videoreading.reading_gcv')
    assert 'log_info' in names_imported_from('g2ltk', 'g2ltk.customlog')
    assert 'step' in names_imported_from('g2ltk.fourier', 'g2ltk.arrtools')


@pytest.mark.parametrize('importer, imported', REEXPORT_PAIRS, ids=[f'{a}<-{b}' for a, b in REEXPORT_PAIRS])
def test_package_imports_the_all_of_module(importer, imported):
    exported = declared_all(module_tree(imported))
    if exported is None:
        pytest.skip(f'{imported} has no __all__')
    imported_names = names_imported_from(importer, imported)
    missing = sorted(set(exported) - imported_names)
    assert not missing, f'{importer} does not import these names of {imported}.__all__: {missing}. Import them too'
    not_exported = sorted(imported_names - set(exported))
    assert not not_exported, (f'{importer} imports names that are not in {imported}.__all__: {not_exported}. '
                              f'Add them to __all__ if they are public')


@pytest.mark.parametrize('module', REEXPORTED_MODULES)
def test_reexported_module_has_all(module):
    exported = declared_all(module_tree(module))
    importers = [importer for importer, imported in REEXPORT_PAIRS if imported == module]
    assert exported is not None, f'{module} is re-exported by {importers} but has no __all__ listing its public names'
    duplicates = sorted({name for name in exported if exported.count(name) > 1})
    assert not duplicates, f'{module}.__all__ lists some names twice: {duplicates}'


@pytest.mark.parametrize('module', REEXPORTED_MODULES)
def test_all_lists_only_names_defined_in_module(module):
    tree = module_tree(module)
    exported = declared_all(tree)
    if exported is None:
        pytest.skip(f'{module} has no __all__')
    not_defined = sorted(set(exported) - defined_names(tree))
    assert not not_defined, (f'{module}.__all__ lists names that {module} does not define: {not_defined}. '
                             f'If they are imported, import them explicitly where they are needed instead')


@pytest.mark.parametrize('module', REEXPORTED_MODULES)
def test_all_lists_every_public_name_of_module(module):
    tree = module_tree(module)
    exported = declared_all(tree)
    if exported is None:
        pytest.skip(f'{module} has no __all__')
    public = {name for name in defined_names(tree) if not name.startswith('_')}
    missing = sorted(public - set(exported) - NOT_EXPORTED.get(module, set()))
    assert not missing, (f'{module} defines public names that are not in its __all__, so the packages that '
                         f're-export it do not get them: {missing}. Add them to __all__ (and to the import of the '
                         f'package), or start their name with _ if they are private')


### THE __all__ OF THE PACKAGES
# The packages users import list their public names in their __all__: what they define, what they re-export from their
# modules (REEXPORTS), and a few names of other modules that are also available in them (set_verbose...). The modules
# they import for their own use (numpy, os, typing, customlog, settings...) are not in it.

PACKAGES = ['g2ltk', 'g2ltk.fourier', 'g2ltk.plotting', 'g2ltk.plotting.styling', 'g2ltk.videoreading',
            'g2ltk.datasaving']


def imported_names(module: str) -> dict:
    """{name: absolute name of the module it is imported from} for the imports at the top level of a module"""
    path = module_path(module)
    names = {}
    for statement in ast.parse(path.read_text(encoding='utf-8')).body:
        if isinstance(statement, ast.ImportFrom):
            source = imported_module(module, path.name == '__init__.py', statement)
            names.update({alias.asname or alias.name: source for alias in statement.names})
        elif isinstance(statement, ast.Import):
            names.update({(alias.asname or alias.name).split('.')[0]: alias.name for alias in statement.names})
    return names


def is_a_module(name: str) -> bool:
    path = PACKAGE_DIR.parent.joinpath(*name.split('.'))
    return path.is_dir() or path.with_suffix('.py').is_file()


@pytest.mark.parametrize('package', PACKAGES)
def test_package_has_all(package):
    exported = declared_all(module_tree(package))
    assert exported is not None, f'{package} has no __all__ listing its public names'
    duplicates = sorted({name for name in exported if exported.count(name) > 1})
    assert not duplicates, f'{package}.__all__ lists some names twice: {duplicates}'


@pytest.mark.parametrize('package', PACKAGES)
def test_package_all_lists_names_it_has(package):
    tree = module_tree(package)
    unknown = sorted(set(declared_all(tree)) - defined_names(tree) - set(imported_names(package)))
    assert not unknown, f'{package}.__all__ lists names that {package} neither defines nor imports: {unknown}'


@pytest.mark.parametrize('package', PACKAGES)
def test_package_all_lists_its_functions(package):
    tree = module_tree(package)
    public = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
              and not node.name.startswith('_')}
    missing = sorted(public - set(declared_all(tree)))
    assert not missing, (f'{package} defines public functions that are not in its __all__: {missing}. Add them to '
                         f'__all__ (and to the API reference), or start their name with _ if they are private')


@pytest.mark.parametrize('package', PACKAGES)
def test_package_all_lists_what_it_reexports(package):
    exported = set(declared_all(module_tree(package)))
    for imported in REEXPORTS.get(package, []):
        missing = sorted(set(declared_all(module_tree(imported))) - exported)
        assert not missing, f'{package}.__all__ does not list these names it re-exports from {imported}: {missing}'


@pytest.mark.parametrize('package', PACKAGES)
def test_package_all_lists_no_module_nor_outside_name(package):
    imported = imported_names(package)
    outside = sorted(name for name in declared_all(module_tree(package))
                     if name in imported and (not imported[name].startswith('g2ltk')
                                              or is_a_module(f'{imported[name]}.{name}')))
    assert not outside, (f'{package}.__all__ lists modules, or names imported from outside g2ltk: {outside}. They '
                         f'are imported for the use of {package}, not part of its API')
