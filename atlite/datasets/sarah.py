# SPDX-FileCopyrightText: Contributors to atlite <https://github.com/pypsa/atlite>
#
# SPDX-License-Identifier: MIT
"""Module for creating cutouts from the SARAH2 dataset."""

from __future__ import annotations

import logging
import shutil
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import eumdac
import numpy as np
import pandas as pd
import xarray as xr
from eumdac.cli_helpers import load_credentials
from rasterio.warp import Resampling

from atlite.gis import regrid
from atlite.pv.solar_position import SolarPosition

if TYPE_CHECKING:
    from atlite._types import PathLike

logger = logging.getLogger(__name__)


# Model, CRS and Resolution Settings
crs = 4326
dx = 0.05
dy = 0.05
dt = "30min"
features = {
    "influx": [
        "influx_direct",
        "influx_diffuse",
        "solar_altitude",
        "solar_azimuth",
    ],
}
static_features: dict[str, list[str]] = {}

collection_id = "EO:EUM:DAT:0863"
max_parallel_downloads = 10


def _download_product(product: Any, target: Path) -> None:
    """Download a SARAH product archive and extract its NetCDF file to ``target``."""
    archive = target.with_suffix(".zip")
    partial_target = target.with_suffix(".part")
    with product.open() as src, archive.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    with zipfile.ZipFile(archive) as zf:
        (member,) = [n for n in zf.namelist() if n.endswith(".nc")]
        with zf.open(member) as src, partial_target.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    partial_target.replace(target)
    archive.unlink()


def retrieve_data(sarah_dir: str | PathLike, coords: dict[str, Any]) -> None:
    """
    Download missing SARAH files for the cutout period from the EUMETSAT Data Store.

    Files already in ``sarah_dir`` are not downloaded again. Credentials are
    read from the file written by ``eumdac set-credentials``.

    Parameters
    ----------
    sarah_dir : str or PathLike
        Directory to store the SARAH NetCDF files in.
    coords : dict
        Coordinate mapping with a ``"time"`` key whose index defines the
        requested temporal range.
    """
    sarah_dir = Path(sarah_dir)
    sarah_dir.mkdir(parents=True, exist_ok=True)
    existing = {f.stem for f in sarah_dir.rglob("*.nc")}

    time = coords["time"].to_index()
    # daily products span midnight to midnight; searching noon to noon avoids neighbours
    start = time[0].strftime("%Y-%m-%dT12:00:00Z")
    end = time[-1].strftime("%Y-%m-%dT12:00:00Z")

    token = eumdac.AccessToken(load_credentials())
    collection = eumdac.DataStore(token).get_collection(collection_id)
    products = [
        product
        for name in ["SISin*", "SIDin*"]
        for product in collection.search(dtstart=start, dtend=end, title=name)
        if str(product) not in existing
    ]

    logger.info(
        "SARAH: Downloading %d files (%.1f GiB) from the EUMETSAT Data Store to %s",
        len(products),
        sum(product.size for product in products) / 1024**2,
        sarah_dir,
    )
    with ThreadPoolExecutor(max_parallel_downloads) as executor:
        targets = [sarah_dir / f"{product}.nc" for product in products]
        list(executor.map(_download_product, products, targets))


def get_filenames(sarah_dir: str | PathLike, coords: dict[str, Any]) -> pd.DataFrame:
    """
    Build a DataFrame of SIS and SID file paths for the requested time range.

    Parameters
    ----------
    sarah_dir : str or PathLike
        Root directory containing SARAH NetCDF files.
    coords : dict
        Coordinate mapping with a ``"time"`` key whose index defines the
        requested temporal range.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``"sis"`` and ``"sid"`` indexed by date.
    """

    def _filenames_starting_with(name: str) -> pd.Series[str]:
        pattern = str(Path(sarah_dir) / "**" / f"{name}*.nc")
        files = pd.Series([str(f) for f in Path(sarah_dir).rglob(f"{name}*.nc")])
        assert not files.empty, (
            f"No files found at {pattern}. Make sure "
            f"sarah_dir points to the correct directory!"
        )

        files.index = pd.to_datetime(files.str.extract(r"SI.in(\d{8})", expand=False))
        return files.sort_index()

    files = pd.concat(
        {
            "sis": _filenames_starting_with("SIS"),
            "sid": _filenames_starting_with("SID"),
        },
        join="inner",
        axis=1,
    )

    start = coords["time"].to_index()[0].floor("D")
    end = coords["time"].to_index()[-1].floor("D")

    if (start < files.index[0]) or (end > files.index[-1]):
        logger.error(
            "Files in %s do not cover the whole time span:\t%s until %s",
            sarah_dir,
            start,
            end,
        )

    return files.loc[(files.index >= start) & (files.index <= end)].sort_index()


def interpolate(
    ds: xr.Dataset | xr.DataArray, dim: str = "time"
) -> xr.Dataset | xr.DataArray:
    """
    Linearly interpolate NaN values along a dimension.

    Parameters
    ----------
    ds : xr.Dataset or xr.DataArray
        Input data with potential NaN gaps.
    dim : str, default "time"
        Dimension along which to interpolate.

    Returns
    -------
    xr.Dataset or xr.DataArray
        Data with NaN values filled by linear interpolation.
    """

    def _interpolate1d(
        y: np.ndarray[Any, np.dtype[np.floating[Any]]],
    ) -> np.ndarray[Any, np.dtype[np.floating[Any]]]:
        nan = np.isnan(y)
        if nan.all() or not nan.any():
            return y

        def x(z: np.ndarray[Any, np.dtype[Any]]) -> np.ndarray[Any, np.dtype[np.intp]]:
            return z.nonzero()[0]

        y = np.array(y)
        y[nan] = np.interp(x(nan), x(~nan), y[~nan])
        return y

    def _interpolate(a: Any) -> Any:
        return a.map_blocks(
            partial(np.apply_along_axis, _interpolate1d, -1), dtype=a.dtype
        )

    data_vars = ds.data_vars.values() if isinstance(ds, xr.Dataset) else (ds,)
    dtypes = {da.dtype for da in data_vars}
    assert len(dtypes) == 1, "interpolate only supports datasets with homogeneous dtype"

    result: xr.Dataset | xr.DataArray = xr.apply_ufunc(
        _interpolate,
        ds,
        input_core_dims=[[dim]],
        output_core_dims=[[dim]],
        output_dtypes=[dtypes.pop()],
        output_sizes={dim: len(ds.indexes[dim])},
        dask="allowed",
        keep_attrs=True,
    )
    return result


def as_slice(bounds: slice | tuple[float, float], pad: bool = True) -> slice:
    """
    Convert coordinate bounds to a slice, optionally with small padding.

    Parameters
    ----------
    bounds : slice or tuple of float
        Existing slice or ``(start, stop)`` tuple.
    pad : bool, default True
        If *bounds* is a tuple, add ±0.01 padding.

    Returns
    -------
    slice
        Slice suitable for ``.sel()`` indexing.
    """
    if not isinstance(bounds, slice):
        bounds = bounds + (-0.01, 0.01)  # type: ignore[assignment]
        bounds = slice(*bounds)
    return bounds


def hourly_mean(ds: xr.Dataset) -> xr.Dataset:
    """
    Compute hourly means from 30-minute data by averaging consecutive pairs.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset with 30-minute temporal resolution.

    Returns
    -------
    xr.Dataset
        Dataset resampled to hourly resolution.
    """
    ds1 = ds.isel(time=slice(None, None, 2))
    ds2 = ds.isel(time=slice(1, None, 2))
    ds2 = ds2.assign_coords(time=ds2.indexes["time"] - pd.Timedelta(30, "m"))
    ds = (ds1 + ds2) / 2
    ds.attrs = ds1.attrs
    for v in ds.variables:
        ds[v].attrs = ds1[v].attrs
    return ds


def get_data(
    cutout: Any,
    feature: str,
    tmpdir: PathLike,
    lock: Any = None,
    monthly_requests: bool = False,
    **creation_parameters: Any,
) -> xr.Dataset:
    """
    Retrieve and process SARAH solar irradiance data for a cutout.

    Parameters
    ----------
    cutout : Cutout
        Target cutout defining the spatial and temporal extent.
    feature : str
        Feature name (e.g. ``"influx"``).
    tmpdir : PathLike
        Temporary directory for intermediate files.
    lock : lock-like, optional
        Lock for thread-safe file access.
    monthly_requests : bool, default False
        Whether to split requests by month.
    **creation_parameters
        Must include ``sarah_dir`` unless ``sarah_from_api`` is True.
        Optional keys: ``parallel`` (bool), ``sarah_interpolate`` (bool),
        ``sarah_from_api`` (bool).

    Returns
    -------
    xr.Dataset
        Dataset with ``influx_direct``, ``influx_diffuse``,
        ``solar_altitude``, and ``solar_azimuth`` variables.
    """
    assert cutout.dt in ("30min", "30T", "h", "1h")

    coords = cutout.coords
    chunks = cutout.chunks

    if creation_parameters.get("sarah_from_api"):
        sarah_dir = creation_parameters.get("sarah_dir", tmpdir)
        retrieve_data(sarah_dir, coords)
    else:
        sarah_dir = creation_parameters["sarah_dir"]
    creation_parameters.setdefault("parallel", False)
    creation_parameters.setdefault("sarah_interpolate", True)

    files = get_filenames(sarah_dir, coords)
    open_kwargs = {"chunks": chunks, "parallel": creation_parameters["parallel"]}
    ds_sis = xr.open_mfdataset(files.sis, combine="by_coords", **open_kwargs)[["SIS"]]
    ds_sid = xr.open_mfdataset(files.sid, combine="by_coords", **open_kwargs)[["SID"]]
    ds = xr.merge([ds_sis, ds_sid])
    ds = ds.sel(lon=as_slice(cutout.extent[:2]), lat=as_slice(cutout.extent[2:]))
    ds = ds.assign_coords(
        lon=ds.lon.astype(float).round(4), lat=ds.lat.astype(float).round(4)
    )

    ds = cast(
        "xr.Dataset",
        interpolate(ds) if creation_parameters["sarah_interpolate"] else ds.fillna(0),
    )

    if cutout.dt not in ["30min", "30T"]:
        ds = hourly_mean(ds)

    if (cutout.dx != dx) or (cutout.dy != dy):
        ds = cast(
            "xr.Dataset",
            regrid(ds, coords["lon"], coords["lat"], resampling=Resampling.average),
        )

    dif_attrs = {"long_name": "Surface Diffuse Shortwave Flux", "units": "W m-2"}
    ds["influx_diffuse"] = (ds["SIS"] - ds["SID"]).assign_attrs(**dif_attrs)
    ds = ds.rename({"SID": "influx_direct"}).drop_vars("SIS")
    ds = ds.assign_coords(x=ds.coords["lon"], y=ds.coords["lat"])

    ds = ds.swap_dims({"lon": "x", "lat": "y"})

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        sp = SolarPosition(ds, time_shift="0H")
    sp = sp.rename({v: f"solar_{v}" for v in sp.data_vars})

    return xr.merge([ds, sp])
