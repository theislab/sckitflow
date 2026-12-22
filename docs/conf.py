# Configuration file for the Sphinx documentation builder.
# `scverse_doc` sets the theme and shared defaults, see https://scverse-doc.readthedocs.io
# For the full list of options, see https://www.sphinx-doc.org/page/usage/configuration.html

import inspect
import os
from datetime import datetime
from importlib.metadata import metadata

from scverse_doc.config import DEFAULTS
from scverse_doc.registry import intersphinx

# NOTE: If you installed your project in editable mode, this might be stale.
#       If this is the case, reinstall it to refresh the metadata
info = metadata("sckitflow")
project = info["Name"]
author = info["Author"]
copyright = f"{datetime.now():%Y}, {author}."
version = release = info["Version"]
urls = dict(pu.split(", ") for pu in info.get_all("Project-URL"))
source_repository = urls["Source"]
# scverse-doc links PR previews to `main`; link the built commit until scverse-doc does it itself.
if os.environ.get("READTHEDOCS_VERSION_TYPE") == "external":
    source_branch = os.environ["READTHEDOCS_GIT_COMMIT_HASH"]

extensions = [
    "scverse_doc",
    "sphinx.ext.linkcode",  # `[source]` links, resolved by scverse_doc from `source_repository`
    "scverse_misc.sphinx_ext",
    "sphinx_codeautolink",  # links names in code examples to the API pages
    "sphinxcontrib.bibtex",
    "sphinx_autodoc_typehints",
    "IPython.sphinxext.ipython_console_highlighting",
]

myst_enable_extensions = [*DEFAULTS.myst_enable_extensions, "substitution"]
myst_substitutions = {
    "requires_python": info["Requires-Python"],
}

bibtex_bibfiles = ["references.bib"]
typehints_defaults = "braces"
always_use_bars_union = True  # use `|` instead of `Union` in types even when building with Python ≤3.14

html_static_path = ["_static"]
html_css_files = ["css/custom.css"]

xref_overrides = {
    # If building the documentation fails because a type annotation links to a private path
    # (e.g. `igraph._igraph.GraphBase`), map it to the documented name here.
    # For a missing link that can’t be fixed this way, add it to `nitpick_ignore` instead.
    #     "igraph._igraph.GraphBase": "igraph.GraphBase",
}

# -- sckitflow additions ------------------------------------------------------

templates_path = ["_templates"]  # class pages without inherited torch members
autodoc_inherit_docstrings = False  # torch and lightning docstrings do not resolve here

intersphinx_mapping = intersphinx() | {
    "sklearn": ("https://scikit-learn.org/stable/", None),
    "torch": ("https://docs.pytorch.org/docs/stable/", None),
    "lightning": ("https://lightning.ai/docs/pytorch/stable/", None),
}

nitpick_ignore_regex = [
    (r"py:.*", r"(.*\.)?_[^.]*(\..*)?"),  # private names
    (r"py:.*", r"(boundannbatch|modelbinder|omegaconf|pydantic|torchdiffeq|torchsde)\..*"),  # no inventory
]


def _skip_member(app, what, name, obj, skip, options):
    # pydantic's per-class ``model_config``, and builtins bound on a class (e.g. ``staticmethod(torch.mean)``)
    # that carry the library's own docstring.
    return True if name == "model_config" or inspect.isbuiltin(obj) else None


def setup(app):  # noqa: D103
    app.connect("autodoc-skip-member", _skip_member)
