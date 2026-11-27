# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import g2ltk

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'g2ltk'
copyright = '2023-2026, G2L'
author = 'G2L'
release = g2ltk.__version__

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.napoleon',  # docstrings in the NumPy style
    'sphinx.ext.autodoc',
    'sphinx_rtd_theme',
]

napoleon_google_docstring = False

# The types of the parameters go in the parameter lists: with them, the signatures are too long to be read
autodoc_typehints = 'description'
autodoc_typehints_description_target = 'documented_params'

templates_path = []
exclude_patterns = []

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'sphinx_rtd_theme'
# No html_static_path: git does not keep an empty _static folder, and Sphinx then warns that it does not exist
