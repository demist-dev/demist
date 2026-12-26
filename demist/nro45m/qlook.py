__all__ = ["otf", "psw"]

# standard library
from collections.abc import Iterator
from contextlib import contextmanager
from json import dumps
from logging import DEBUG, getLogger
from os import PathLike
from pathlib import Path
from textwrap import wrap
from typing import get_args
from warnings import catch_warnings, simplefilter

# dependencies
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from mpl_toolkits.axes_grid1 import make_axes_locatable
from ndtools import Any as NDAny
from ndtools import Range as NDRange
from tqdm import tqdm

# submodules
from .. import __version__ as demist_version
from .io import Array, read
from .models import (
    fit_background,
    fit_integration,
    fit_lowrank,
    fit_polynomial,
    fit_sparse,
)

# type hints
Range = tuple[float | None, float | None]

# constants
COLOR_DEMIST = "#4d5aaf"  # https://www.colordic.org/colorsample/2061
COLOR_MARKER = "#4f455c"  # https://www.colordic.org/colorsample/2295
COLOR_POLYFIT = "#c53d43"  # https://www.colordic.org/colorsample/2440
LOGGER = getLogger(__name__)


@contextmanager
def set_logger(debug: bool, /) -> Iterator[None]:
    """Temporarily set the level of the module logger."""
    level = LOGGER.level

    if debug:
        LOGGER.setLevel(DEBUG)

    try:
        yield
    finally:
        LOGGER.setLevel(level)


def otf(
    *logs: PathLike[str] | str,
    arrays: dict[str, tuple[Array, ...]],
    # options for reading SAM45 logs
    analysis_ranges: tuple[Range, ...] = ((None, None),),
    chan_binning: int = 8,
    time_binning: int = 5,
    wind_direction_ranges: tuple[Range, ...] = ((None, None),),
    wind_speed_ranges: tuple[Range, ...] = ((None, None),),
    # options for the PolyFit analysis
    polyfit_degree: int = 1,
    polyfit_ranges: tuple[Range, ...] = ((None, None),),
    # options for the DE:MIST analysis
    demist_iterations: int = 100,
    demist_threshold: float = 1e-4,
    lowrank_components: int = 5,
    lowrank_off_only: bool = False,
    lowrank_per_array: bool = True,
    lowrank_per_observation: bool = True,
    lowrank_per_scans: int | None = None,
    sparse_per_array: bool = False,
    sparse_per_observation: bool = False,
    sparse_per_scans: int | None = None,
    sparse_prefilter: int = 3,
    sparse_threshold: float = 3.0,
    # options for saving the quick-look results
    detailed: bool = False,
    figsize: Range = (10, 5),
    label: str | None = None,
    overwrite: bool = False,
    xlim: Range = (None, None),
    ylim: Range = (None, None),
    # options for displaying the quick-look results
    debug: bool = False,
    progress: bool = True,
) -> str:
    """Quick-look at a DE:MIST on-the-fly (OTF) mapping observation.

    Args:
        *logs: Path(s) to SAM45 log(s).
        arrays: Array names to read (A1-A32) for each log.
            Use 0-based log indices for specific logs (e.g., --arrays.0 A1 A2)
            and "*" for all remaining logs (e.g., --arrays.'*' A1 A2 A3 A4).
            If "*" is omitted, unspecified logs default to all arrays (A1-A32).
        analysis_ranges: Frequency ranges in GHz to use for the whole analysis.
        chan_binning: Number of channels to bin together.
        time_binning: Number of time samples to bin together.
        wind_direction_ranges: Wind direction ranges in deg to use for the whole analysis.
        wind_speed_ranges: Wind speed ranges in m/s to use for the whole analysis.
        polyfit_degree: Degree of polynomial for the PolyFit analysis.
        polyfit_ranges: Frequency ranges in GHz to use for the PolyFit analysis.
        demist_iterations: Maximum number of iterations for the DE:MIST analysis.
        demist_threshold: Convergence threshold for the DE:MIST analysis.
        lowrank_components: Number of components for low-rank model fitting.
        lowrank_off_only: Whether to use only OFF samples for low-rank model fitting.
        lowrank_per_array: Whether to fit low-rank model per array.
        lowrank_per_observation: Whether to fit low-rank model per observation.
        lowrank_per_scans: Number of consecutive scans to fit low-rank model independently.
        sparse_per_array: Whether to fit sparse model per array.
        sparse_per_observation: Whether to fit sparse model per observation.
        sparse_per_scans: Number of consecutive scans to fit sparse model independently.
        sparse_prefilter: Size of median filter for sparse model fitting.
        sparse_threshold: Absolute S/N threshold for sparse model fitting.
        detailed: Whether to save detailed information.
        figsize: Size of the saved quick-look results.
        label: Additional label for the file name of the saved quick-look results.
        overwrite: Whether to overwrite existing quick-look results.
        xlim: X-axis limits for the saved quick-look results.
        ylim: Y-axis limits for the saved quick-look results.
        debug: Whether to display debug information.
        progress: Whether to display a progress bar.

    Returns:
        JSON string containing the absolute paths to the saved quick-look results.
        If multiple logs are given, the first log name will be used for saving.

    """
    with set_logger(debug):
        for key, val in (params := locals().copy()).items():
            LOGGER.debug(f"{key}: {val!r}")

    raise NotImplementedError("This command is not yet implemented.")


def psw(
    *logs: PathLike[str] | str,
    arrays: dict[str, tuple[Array, ...]],
    # options for reading SAM45 logs
    analysis_ranges: tuple[Range, ...] = ((None, None),),
    chan_binning: int = 8,
    time_binning: int = 5,
    wind_direction_ranges: tuple[Range, ...] = ((None, None),),
    wind_speed_ranges: tuple[Range, ...] = ((None, None),),
    # options for the PolyFit analysis
    polyfit_degree: int = 1,
    polyfit_ranges: tuple[Range, ...] = ((None, None),),
    # options for the DE:MIST analysis
    demist_iterations: int = 100,
    demist_threshold: float = 1e-4,
    lowrank_components: int = 5,
    lowrank_off_only: bool = False,
    lowrank_per_array: bool = True,
    lowrank_per_observation: bool = True,
    lowrank_per_scans: int | None = None,
    sparse_per_array: bool = False,
    sparse_per_observation: bool = False,
    sparse_per_scans: int | None = None,
    sparse_prefilter: int = 3,
    sparse_threshold: float = 3.0,
    # options for saving the quick-look results
    detailed: bool = False,
    figsize: Range = (10, 5),
    label: str | None = None,
    overwrite: bool = False,
    xlim: Range = (None, None),
    ylim: Range = (None, None),
    # options for displaying the quick-look results
    debug: bool = False,
    progress: bool = True,
) -> str:
    """Quick-look at a DE:MIST position-switching (PSW) observation.

    Args:
        *logs: Path(s) to SAM45 log(s).
        arrays: Array names to read (A1-A32) for each log.
            Use 0-based log indices for specific logs (e.g., --arrays.0 A1 A2)
            and "*" for all remaining logs (e.g., --arrays.'*' A1 A2 A3 A4).
            If "*" is omitted, unspecified logs default to all arrays (A1-A32).
        analysis_ranges: Frequency ranges in GHz to use for the whole analysis.
        chan_binning: Number of channels to bin together.
        time_binning: Number of time samples to bin together.
        wind_direction_ranges: Wind direction ranges in deg to use for the whole analysis.
        wind_speed_ranges: Wind speed ranges in m/s to use for the whole analysis.
        polyfit_degree: Degree of polynomial for the PolyFit analysis.
        polyfit_ranges: Frequency ranges in GHz to use for the PolyFit analysis.
        demist_iterations: Maximum number of iterations for the DE:MIST analysis.
        demist_threshold: Convergence threshold for the DE:MIST analysis.
        lowrank_components: Number of components for low-rank model fitting.
        lowrank_off_only: Whether to use only OFF samples for low-rank model fitting.
        lowrank_per_array: Whether to fit low-rank model per array.
        lowrank_per_observation: Whether to fit low-rank model per observation.
        lowrank_per_scans: Number of consecutive scans to fit low-rank model independently.
        sparse_per_array: Whether to fit sparse model per array.
        sparse_per_observation: Whether to fit sparse model per observation.
        sparse_per_scans: Number of consecutive scans to fit sparse model independently.
        sparse_prefilter: Size of median filter for sparse model fitting.
        sparse_threshold: Absolute S/N threshold for sparse model fitting.
        detailed: Whether to save detailed information.
        figsize: Size of the saved quick-look results.
        label: Additional label for the file name of the saved quick-look results.
        overwrite: Whether to overwrite existing quick-look results.
        xlim: X-axis limits for the saved quick-look results.
        ylim: Y-axis limits for the saved quick-look results.
        debug: Whether to display debug information.
        progress: Whether to display a progress bar.

    Returns:
        JSON string containing the absolute paths to the saved quick-look results.
        If multiple logs are given, the first log name will be used for saving.

    """
    with set_logger(debug):
        for key, val in (params := locals().copy()).items():
            LOGGER.debug(f"{key}: {val!r}")

    if len(logs) == 0:
        raise ValueError("At least one SAM45 log must be given.")
    if len(logs) == 1:
        name = f"{Path(logs[0]).name}.qlook.psw"
    else:
        name = f"{Path(logs[0]).name}+.qlook.psw"

    if label is not None:
        name = f"{name}.{label}"

    if (results_csv := Path(f"{name}.csv")).exists() and not overwrite:
        raise FileExistsError(f"{results_csv} already exists.")

    if (results_pdf := Path(f"{name}.pdf")).exists() and not overwrite:
        raise FileExistsError(f"{results_pdf} already exists.")

    log_array_units = list(to_log_array_units(logs, arrays))

    # Read SAM45 logs and arrays
    with tqdm(
        desc="Reading SAM45 logs/arrays",
        disable=not progress,
        total=len(log_array_units),
    ) as bar:
        Ps: list[xr.DataArray] = []

        for log, array in log_array_units:
            P = read(
                log,
                array,
                time_binning=time_binning,
                chan_binning=chan_binning,
            )

            # swap ON/OFF for non-central beams
            is_on = (P.state == "ON") & (P.beam != 1)
            is_off = (P.state == "OFF") & (P.beam != 1)
            P.state[is_on] = "OFF"
            P.state[is_off] = "ON"

            # filter scans by wind speed and direction
            is_valid_wind = (
                (
                    (P.wind_direction == to_ndranges(wind_direction_ranges))
                    & (P.wind_speed == to_ndranges(wind_speed_ranges))
                )
                .groupby("scan")
                .map(lambda da: xr.full_like(da, da.all()))
            )
            P = P.sel(time=(P.state == "R") | is_valid_wind)

            Ps.append(P)
            bar.update(1)

        P = xr.concat(Ps, dim="time").sortby("time")
        P = P.sel(chan=P.frequency == to_ndranges(analysis_ranges))

    # Run PolyFit (conventional) analysis
    with tqdm(
        desc="Running PolyFit analysis",
        disable=not progress,
        total=1,
    ) as bar:
        P_cal = fit_background(P, "R").sel(time=P.state.isin(["ON", "OFF"]))
        P_sky = fit_background(P, "OFF").sel(time=P.state.isin(["ON", "OFF"]))
        P = P.sel(time=P.state.isin(["ON", "OFF"]))

        T: xr.DataArray = P.temperature * (P - P_sky) / (P_cal - P_sky)
        T_poly = fit_polynomial(
            T,
            fit_degree=polyfit_degree,
            fit_ranges=to_ndranges(polyfit_ranges),
        )
        bar.update(1)

    # Run DE:MIST (proposed) analysis
    with tqdm(
        desc="Running DE:MIST analysis",
        disable=not progress,
        total=demist_iterations,
    ) as bar:
        X: xr.DataArray = np.log(-(P - P_cal) / P.temperature)
        X_lowrank = X
        X_sparse = xr.zeros_like(X)

        for n in range(demist_iterations):
            X_lowrank = fit_lowrank(
                X - X_sparse,
                fit_components=lowrank_components,
                fit_off_only=lowrank_off_only,
                fit_per_array=lowrank_per_array,
                fit_per_observation=lowrank_per_observation,
                fit_per_scans=lowrank_per_scans,
            )

            X_sparse_ = X_sparse
            X_sparse = fit_sparse(
                X - X_lowrank,
                fit_per_array=sparse_per_array,
                fit_per_observation=sparse_per_observation,
                fit_prefilter=sparse_prefilter,
                fit_threshold=sparse_threshold,
                fit_per_scans=sparse_per_scans,
            )

            with catch_warnings():
                simplefilter("ignore", category=RuntimeWarning)
                eps = float(((X_sparse - X_sparse_) / X_sparse_).mean())

            if abs(eps) < demist_threshold:
                bar.update(demist_iterations - n)
                break
            else:
                bar.update(1)

    # Calculate final spectra
    with tqdm(
        desc="Calculating final spectra",
        disable=not progress,
        total=1,
    ) as bar:
        T_polyfit: xr.DataArray = T - T_poly
        T_polyfit = T_polyfit.assign_attrs(long_name=r"$T_{\mathrm{A}}^{\ast}$")
        T_demist: xr.DataArray = P.temperature * (1 - np.exp(X - X_lowrank))
        T_demist = T_demist.assign_attrs(long_name=r"$T_{\mathrm{A}}^{\ast}$")

        T_sys: xr.DataArray = P.temperature / (P_cal / P_sky - 1)
        T_sys = T_sys.assign_attrs(long_name=r"$T_{\mathrm{sys}}$")
        T_sigma: xr.DataArray = T_sys * (T.exposure * T.width * 1e9) ** -0.5
        T_sigma = T_sigma.assign_attrs(long_name="Expected noise level")

        S_polyfit = fit_integration(
            T_polyfit.sel(time=T_polyfit.state == "ON"),
            T_sigma.sel(time=T_sigma.state == "ON") * np.sqrt(2),
        )
        S_demist = fit_integration(
            T_demist.sel(time=T_demist.state == "ON"),
            T_sigma.sel(time=T_sigma.state == "ON"),
        )
        bar.update(1)

    # Plot and save results
    with (
        tqdm(
            desc="Plotting/saving results",
            disable=not progress,
            total=3 if detailed else 2,
        ) as bar,
        PdfPages(results_pdf) as pdf,
    ):
        tabulate_integrated_info(
            S_demist=S_demist,
            S_polyfit=S_polyfit,
        ).to_csv(results_csv)
        bar.update(1)

        keywords = [
            f"{key}={value}".replace(" ", "")
            for key, value in {
                "demist_version": demist_version,
                "demist_function": "demist.nro45m.qlook.psw",
                **params,
            }.items()
        ]

        pdfinfo = pdf.infodict()
        pdfinfo["Title"] = "DE:MIST Quick-Look Results (NRO 45m PSW)"
        pdfinfo["Keywords"] = ", ".join(keywords)

        fig = plot_integrated_info(
            figsize=figsize,
            horizontal=True,
            S_demist=S_demist,
            S_polyfit=S_polyfit,
            xlim=xlim,
            ylim=ylim,
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig = plot_integrated_info(
            figsize=figsize,
            horizontal=False,
            S_demist=S_demist,
            S_polyfit=S_polyfit,
            xlim=xlim,
            ylim=ylim,
        )
        pdf.savefig(fig)
        plt.close(fig)
        bar.update(1)

        fig = plot_cumulative_info(
            S_demist=S_demist,
            S_polyfit=S_polyfit,
            figsize=figsize,
        )
        pdf.savefig(fig)
        plt.close(fig)

        if not detailed:
            return dumps(
                {
                    "CSV": str(results_csv.resolve()),
                    "PDF": str(results_pdf.resolve()),
                }
            )

        for fig in plot_chanwise_info(
            figsize=figsize,
            T_demist=T_demist,
            T_polyfit=T_polyfit,
        ):
            pdf.savefig(fig)
            plt.close(fig)

        for fig in plot_timewise_info(
            figsize=figsize,
            T_demist=T_demist,
            T_polyfit=T_polyfit,
            T_sys=T_sys,
        ):
            pdf.savefig(fig)
            plt.close(fig)

        bar.update(1)
        return dumps(
            {
                "CSV": str(results_csv.resolve()),
                "PDF": str(results_pdf.resolve()),
            }
        )


def cov(da: xr.DataArray, /) -> xr.DataArray:
    """Calculate the normalized covariance matrix."""
    da = da.swap_dims(chan="frequency")
    cov = np.cov(((da - da.mean("time")) / da.std("time")).T)
    cov[np.diag_indices_from(cov)] = np.nan

    return xr.DataArray(
        cov,
        dims=("frequency_0", "frequency_1"),
        coords={
            "frequency_0": da.frequency.rename(frequency="frequency_0"),
            "frequency_1": da.frequency.rename(frequency="frequency_1"),
        },
        attrs={
            "long_name": "Normalized covariance",
        },
    )


def edgena(da: xr.DataArray, /) -> xr.DataArray:
    """Set the edge and gap-adjacent time samples to N/A (for plotting)."""
    da = da.copy()
    is_edge = np.zeros(da.sizes["time"], dtype=bool)
    is_edge[[0, -1]] = True
    is_edge[:-1] |= da.scan.diff("time") > 1
    is_edge[1:] |= da.scan.diff("time") > 1

    index = {"time": is_edge}
    da.loc[index] = np.nan
    da.pressure.loc[index] = np.nan
    da.temperature.loc[index] = np.nan
    da.vapor_pressure.loc[index] = np.nan
    da.wind_speed.loc[index] = np.nan
    da.wind_direction.loc[index] = np.nan
    return da


def plot_chanwise_info(
    *,
    T_demist: xr.DataArray,
    T_polyfit: xr.DataArray,
    figsize: Range,
) -> list[Figure]:
    """Plot channel-wise information (covariance matrices)."""
    figs: list[Figure] = []

    for group_polyfit, group_demist in zip(
        T_polyfit.groupby("array"),
        T_demist.groupby("array"),
    ):
        array_polyfit, T_polyfit_ = group_polyfit
        array_demist, T_demist_ = group_demist
        assert array_polyfit == array_demist

        fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)

        ax = axes[0]
        cov_polyfit = cov(T_polyfit_)
        divider = make_axes_locatable(ax)
        cbar_ax = divider.append_axes("bottom", size="2.5%", pad=0.6)
        cov_polyfit.plot.pcolormesh(
            ax=ax,
            cbar_ax=cbar_ax,
            cbar_kwargs={"orientation": "horizontal"},
            cmap="coolwarm",
            rasterized=True,
            vmin=-3.0 * (sigma := float(cov_polyfit.std())),
            vmax=+3.0 * sigma,
        )
        ax.set_title(f"Normalized covariance (PolyFit, {array_polyfit})")

        ax = axes[1]
        divider = make_axes_locatable(ax)
        cbar_ax = divider.append_axes("bottom", size="2.5%", pad=0.6)
        cov_demist = cov(T_demist_)
        cov_demist.plot.pcolormesh(
            ax=ax,
            cbar_ax=cbar_ax,
            cbar_kwargs={"orientation": "horizontal"},
            cmap="coolwarm",
            rasterized=True,
            vmin=-3.0 * sigma,
            vmax=+3.0 * sigma,
        )
        ax.set_title(f"Normalized covariance (DE:MIST, {array_demist})")
        figs.append(fig)

    for fig in figs:
        fig.subplots_adjust(0.10, 0.11, 0.97, 0.93, 0.25, 0.25)

    return figs


def plot_cumulative_info(
    *,
    S_demist: xr.DataArray,
    S_polyfit: xr.DataArray,
    figsize: Range,
) -> Figure:
    """Plot cumulative information (noise level and maximum S/N)."""
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    fit_ranges = S_polyfit.fit_ranges

    ax = axes[0]
    ax.plot(
        S_polyfit.sel(chan=fit_ranges).exposure.mean("chan"),
        S_polyfit.sel(chan=fit_ranges).std("chan"),
        label="PolyFit (achieved)",
        color=COLOR_POLYFIT,
    )
    ax.plot(
        S_polyfit.sel(chan=fit_ranges).exposure.mean("chan"),
        S_polyfit.sel(chan=fit_ranges).noise.mean("chan"),
        label="PolyFit (expected)",
        alpha=0.5,
        color=COLOR_POLYFIT,
        linestyle="dotted",
    )
    ax.plot(
        S_demist.sel(chan=fit_ranges).exposure.mean("chan"),
        S_demist.sel(chan=fit_ranges).std("chan"),
        label="DE:MIST (achieved)",
        color=COLOR_DEMIST,
    )
    ax.plot(
        S_demist.sel(chan=fit_ranges).exposure.mean("chan"),
        S_demist.sel(chan=fit_ranges).noise.mean("chan"),
        label="DE:MIST (expected)",
        alpha=0.5,
        color=COLOR_DEMIST,
        linestyle="dotted",
    )
    ax.set_title("Noise level (averaged over PolyFit ranges)")
    ax.set_xlabel(f"{S_demist.exposure.long_name} [{S_demist.exposure.units}]")
    ax.set_ylabel(f"Standard deviation [{S_demist.units}]")
    ax.legend(loc="upper right")

    ax = axes[1]
    ax.plot(
        S_polyfit.sel(chan=fit_ranges).exposure.mean("chan"),
        S_polyfit.max("chan") / S_polyfit.sel(chan=fit_ranges).std("chan"),
        label="PolyFit",
        color=COLOR_POLYFIT,
    )
    ax.plot(
        S_demist.sel(chan=fit_ranges).exposure.mean("chan"),
        S_demist.max("chan") / S_demist.sel(chan=fit_ranges).std("chan"),
        label="DE:MIST",
        color=COLOR_DEMIST,
    )
    ax.set_title("Maximum S/N (among analysis ranges)")
    ax.set_xlabel(f"{S_demist.exposure.long_name} [{S_demist.exposure.units}]")
    ax.set_ylabel(f"Maximum signal-to-noise ratio [1]")
    ax.set_ylim(1.0, None)
    ax.legend(loc="upper left")

    for ax in axes:
        ax.grid(True)
        ax.margins(x=0.0)
        ax.set_xscale("log")
        ax.set_yscale("log")

    fig.subplots_adjust(0.10, 0.11, 0.97, 0.93, 0.25, 0.25)
    return fig


def plot_integrated_info(
    *,
    figsize: Range,
    horizontal: bool = True,
    S_demist: xr.DataArray,
    S_polyfit: xr.DataArray,
    xlim: Range = (None, None),
    ylim: Range = (None, None),
) -> Figure:
    """Plot integrated information (spectra with noise levels)."""
    if horizontal:
        fig, axes = plt.subplots(1, 2, figsize=figsize, sharex=True, sharey=True)
        ncol = 1
    else:
        fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True, sharey=True)
        ncol = 3

    alpha_polyfit = (
        # fmt: off
        S_polyfit.isel(time=-1).sel(chan=S_polyfit.fit_ranges).std()
        / S_demist.noise.isel(time=-1)
        # fmt: on
    )
    alpha_demist = (
        # fmt: off
        S_demist.isel(time=-1).sel(chan=S_polyfit.fit_ranges).std()
        / S_demist.noise.isel(time=-1)
        # fmt: on
    )
    spec_polyfit = S_polyfit.isel(time=-1).swap_dims(chan="frequency")
    spec_demist = S_demist.isel(time=-1).swap_dims(chan="frequency")

    ax = axes[0]
    ax.fill_between(
        spec_polyfit.frequency,
        spec_polyfit,
        color=COLOR_POLYFIT,
        ec="none",
        label=(
            # fmt: off
            "Achieved "
            rf"($\alpha$ = {alpha_polyfit.mean():.2f} $\pm$ {alpha_polyfit.std():.2f})"
            # fmt: on
        ),
        step="mid",
    )
    ax.fill_between(
        spec_polyfit.frequency,
        -spec_polyfit.noise,
        +spec_polyfit.noise,
        color=COLOR_POLYFIT,
        alpha=0.25,
        ec="none",
        label=r"Expected noise level ($\alpha = \sqrt{2}$)",
    )
    ax.fill_between(
        spec_polyfit.frequency,
        0.0,
        0.025,
        color="lightgray",
        ec="none",
        label="Polynomial fit ranges",
        transform=ax.get_xaxis_transform(),
        where=spec_polyfit.fit_ranges,
    )
    ax.set_title("Integrated spectrum (PolyFit)")
    ax.set_xlabel(None)
    ax.set_ylabel(f"{spec_polyfit.long_name} [{spec_polyfit.units}]")

    ax = axes[1]
    ax.fill_between(
        spec_demist.frequency,
        spec_demist,
        color=COLOR_DEMIST,
        ec="none",
        label=(
            # fmt: off
            "Achieved "
            rf"($\alpha$ = {alpha_demist.mean():.2f} $\pm$ {alpha_demist.std():.2f})"
            # fmt: on
        ),
        step="mid",
    )
    ax.fill_between(
        spec_demist.frequency,
        -spec_demist.noise,
        +spec_demist.noise,
        color=COLOR_DEMIST,
        alpha=0.25,
        ec="none",
        label=r"Expected noise level ($\alpha = 1$)",
    )
    ax.fill_between(
        spec_demist.frequency,
        0.0,
        0.025,
        color="lightgray",
        ec="none",
        label="Estimated signal ranges",
        transform=ax.get_xaxis_transform(),
        where=spec_demist.signal_ranges,
    )
    ax.set_title("Integrated spectrum (DE:MIST)")
    ax.set_xlabel(f"{spec_demist.frequency.long_name} [{spec_demist.frequency.units}]")
    ax.set_ylabel(f"{spec_demist.long_name} [{spec_demist.units}]")

    for ax in axes:
        ax.grid(True)
        ax.legend(loc="upper left", ncol=ncol)
        ax.margins(x=0.0)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)

    fig.subplots_adjust(0.10, 0.11, 0.97, 0.93, 0.25, 0.25)
    return fig


def plot_timewise_info(
    *,
    figsize: Range,
    T_demist: xr.DataArray,
    T_polyfit: xr.DataArray,
    T_sys: xr.DataArray,
) -> list[Figure]:
    """Plot time-wise information (time-frequency plots)."""
    T_polyfit = T_polyfit.groupby(["array", "observation"]).map(edgena)
    T_demist = T_demist.groupby(["array", "observation"]).map(edgena)
    T_sys = T_sys.groupby(["array", "observation"]).map(edgena)
    figs: list[Figure] = []

    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)

    ax = axes[0]
    T_demist.temperature.plot(ax=ax, color=COLOR_MARKER, ls="none", ms=1, marker=".")
    ax.set_title("Ambient information (1)")
    ax.set_xlabel(None)

    ax = axes[1]
    T_demist.pressure.plot(ax=ax, color=COLOR_MARKER, ls="none", ms=1, marker=".")
    ax.set_xlabel(None)

    ax = axes[2]
    T_demist.vapor_pressure.plot(ax=ax, color=COLOR_MARKER, ls="none", ms=1, marker=".")

    for ax in axes:
        ax.grid(True)
        ax.margins(x=0.0)
        ax.set_ylabel("\n".join(wrap(ax.get_ylabel(), 15)))

    figs.append(fig)

    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)

    ax = axes[0]
    T_demist.wind_direction.plot(ax=ax, color=COLOR_MARKER, ls="none", ms=1, marker=".")
    ax.set_title("Ambient information (2)")
    ax.set_ylim(0.0, 360.0)
    ax.set_xlabel(None)

    ax = axes[1]
    T_demist.wind_speed.plot(ax=ax, color=COLOR_MARKER, ls="none", ms=1, marker=".")
    ax.set_ylim(0.0, None)

    for ax in axes:
        ax.grid(True)
        ax.margins(x=0.0)

    figs.append(fig)

    for group_T_sys, group_T_polyfit, group_T_demist in zip(
        T_sys.groupby("array"),
        T_polyfit.groupby("array"),
        T_demist.groupby("array"),
    ):
        array_T_sys, T_sys_ = group_T_sys
        array_T_polyfit, T_polyfit_ = group_T_polyfit
        array_T_demist, T_demist_ = group_T_demist
        assert array_T_sys == array_T_polyfit == array_T_demist

        fig, ax = plt.subplots(figsize=figsize)
        divider = make_axes_locatable(ax)
        cbar_ax = divider.append_axes("bottom", size="2.5%", pad=0.6)
        T_sys_.swap_dims(chan="frequency").T.plot.pcolormesh(
            ax=ax,
            cbar_ax=cbar_ax,
            cbar_kwargs={"orientation": "horizontal"},
            cmap="inferno",
            rasterized=True,
            vmin=float(T_sys.min()),
            vmax=float(T_sys.max()),
        )
        ax.set_title(r"$T_{\mathrm{sys}}$ " f"({array_T_sys})")
        figs.append(fig)

        fig, ax = plt.subplots(figsize=figsize)
        divider = make_axes_locatable(ax)
        cbar_ax = divider.append_axes("bottom", size="2.5%", pad=0.6)
        T_polyfit_.swap_dims(chan="frequency").T.plot.pcolormesh(
            ax=ax,
            cbar_ax=cbar_ax,
            cbar_kwargs={"orientation": "horizontal"},
            cmap="coolwarm",
            rasterized=True,
            vmin=-5.0 * (sigma := float(T_polyfit.std())),
            vmax=+5.0 * sigma,
        )
        ax.set_title(r"$T_{\mathrm{A}}^{\ast}$ " f"(PolyFit, {array_T_polyfit})")
        figs.append(fig)

        fig, ax = plt.subplots(figsize=figsize)
        divider = make_axes_locatable(ax)
        cbar_ax = divider.append_axes("bottom", size="2.5%", pad=0.6)
        T_demist_.swap_dims(chan="frequency").T.plot.pcolormesh(
            ax=ax,
            cbar_ax=cbar_ax,
            cbar_kwargs={"orientation": "horizontal"},
            cmap="coolwarm",
            rasterized=True,
            vmin=-5.0 * sigma,
            vmax=+5.0 * sigma,
        )
        ax.set_title(r"$T_{\mathrm{A}}^{\ast}$ " f"(DE:MIST, {array_T_demist})")
        figs.append(fig)

    for fig in figs:
        fig.subplots_adjust(0.10, 0.11, 0.97, 0.93, 0.25, 0.25)

    return figs


def tabulate_integrated_info(
    *,
    S_demist: xr.DataArray,
    S_polyfit: xr.DataArray,
) -> pd.DataFrame:
    """Tabulate integrated information (spectra with noise levels)."""
    spec_polyfit = S_polyfit.isel(time=-1).swap_dims(chan="frequency")
    spec_demist = S_demist.isel(time=-1).swap_dims(chan="frequency")

    return pd.DataFrame(
        index=pd.Index(spec_polyfit.frequency.values, name="Rest frequency [GHz]"),
        data={
            "Integrated spectrum (PolyFit) [K]": spec_polyfit.values,
            "Integrated spectrum (DE:MIST) [K]": spec_demist.values,
            "Expected noise level (PolyFit) [K]": spec_polyfit.noise.values,
            "Expected noise level (DE:MIST) [K]": spec_demist.noise.values,
            "Fit ranges (PolyFit)": spec_polyfit.fit_ranges.values,
            "Signal ranges (DE:MIST)": spec_demist.signal_ranges.values,
        },
    )


def to_log_array_units(
    logs: tuple[PathLike[str] | str, ...],
    arrays: dict[str, tuple[Array, ...]],
    /,
) -> Iterator[tuple[Path, Array]]:
    """Convert the given logs and arrays into log-array units."""
    defaults = arrays.get("*", get_args(Array))

    for index, log in enumerate(logs):
        for array in arrays.get(str(index), defaults):
            yield Path(log), array


def to_ndranges(ranges: tuple[Range, ...], /) -> NDAny:
    """Convert the given ranges into those compatible with arrays."""
    return NDAny(NDRange(*args) for args in ranges)
