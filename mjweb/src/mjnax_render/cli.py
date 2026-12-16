"""The ``mjweb`` command."""

import tyro

from mjnax_render.html import Html


def main() -> None:
    """Run a subcommand of ``mjweb``: ``html``."""
    command = tyro.extras.subcommand_cli_from_dict(
        {"html": Html}, prog="mjweb", description="Render clip bundles of MuJoCo scenes and motion."
    )
    command.run()
