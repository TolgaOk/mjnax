"""The ``mjnax-render`` command."""

import tyro

from mjnax_render.html import Html


def main() -> None:
    """Run a subcommand of ``mjnax-render``."""
    command = tyro.extras.subcommand_cli_from_dict(
        {"html": Html}, description="Render clip bundles of MuJoCo scenes and motion."
    )
    command.run()
