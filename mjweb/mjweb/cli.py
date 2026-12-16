"""The ``mjweb`` command."""

import tyro

from mjweb.html import Html


def main() -> None:
    """Write bundles as web pages: ``mjweb BUNDLE... [--out pages] [--open] ...``."""
    tyro.cli(Html, prog="mjweb").run()
