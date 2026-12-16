"""The ``mjweb`` command."""

from typing import Annotated

import tyro

from mjnax_render.encode import Gif, Mp4
from mjnax_render.html import Html
from mjnax_render.video import Video

type Command = (
    Annotated[Html, tyro.conf.subcommand("html")]
    | Annotated[Video, tyro.conf.subcommand("gif", default=Video(bundles=(), encoder=Gif()))]
    | Annotated[
        Video,
        tyro.conf.subcommand(
            "mp4", default=Video(bundles=(), encoder=Mp4(), width=640, height=640, fps=60.0)
        ),
    ]
)


def main() -> None:
    """Run a subcommand of ``mjweb``: ``html``, ``gif`` or ``mp4``."""
    command = tyro.cli(
        Command, prog="mjweb", description="Render clip bundles of MuJoCo scenes and motion."
    )
    command.run()
