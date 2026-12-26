__all__ = ["cli", "nro45m", "stats"]
__version__ = "0.10.0"

# standard library
from logging import basicConfig

# dependencies
from cyclopts import App, Parameter

# submodules
from . import nro45m, stats


def cli() -> None:
    """Run the command line interface."""
    basicConfig(
        datefmt="%Y-%m-%d %H:%M:%S",
        format="[%(asctime)s %(name)s %(funcName)s %(levelname)s] %(message)s",
    )
    app = App(
        name="demist",
        default_parameter=Parameter(consume_multiple=True),
        version=__version__,
    )
    app_nro45m = App(
        name="nro45m",
        help="Analysis for Nobeyama 45m Telescope",
    )
    app_qlook = App(
        name="qlook",
        help="Analysis for a quick-look purpose",
    )
    app_qlook.command(nro45m.qlook.otf)
    app_qlook.command(nro45m.qlook.psw)
    app_nro45m.command(app_qlook)
    app.command(app_nro45m)
    app()
