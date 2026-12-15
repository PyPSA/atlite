# SPDX-FileCopyrightText: Contributors to atlite <https://github.com/pypsa/atlite>
#
# SPDX-License-Identifier: MIT
"""Base class for atlite."""

# There is a binary incompatibility between the pip wheels of netCDF4 and
# rasterio, which leads to the first one to work correctly while the second
# loaded one fails by loading netCDF4 first, we ensure that most of atlite's
# functionality works fine, even when the pip wheels have been used, only for
# resampling the sarah dataset it is important to use conda.
# Refer to
# https://github.com/pydata/xarray/issues/2535,
# https://github.com/rasterio/rasterio-wheels/issues/12

from __future__ import annotations

import logging
from pathlib import Path
from tempfile import mktemp
from typing import TYPE_CHECKING, Any, cast
from warnings import warn

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio as rio
import xarray as xr
from numpy import append, atleast_1d
from pyproj import CRS
from shapely.geometry import box

if TYPE_CHECKING:
    from collections.abc import Sequence

    import scipy.sparse as sp
    from shapely.geometry.base import BaseGeometry

    from atlite._types import (
        CrsLike,
        NDArray,
        PathLike,
    )

from atlite.convert import (
    coefficient_of_performance,
    convert_and_aggregate,
    cooling_demand,
    csp,
    dewpoint_temperature,
    heat_demand,
    hydro,
    irradiation,
    line_rating,
    pv,
    runoff,
    soil_temperature,
    solar_thermal,
    temperature,
    wind,
)
from atlite.data import available_features, cutout_prepare
from atlite.datasets import modules as datamodules
from atlite.gis import (
    compute_availabilitymatrix,
    compute_indicatormatrix,
    compute_intersectionmatrix,
    get_coords,
)
from atlite.schema import (
    CUTOUT_SCHEMA_VERSION,
    SCHEMA_VERSION_ATTR,
    check_schema_version,
    require_supported_schema_version,
    schema_version_from_attrs,
)
from atlite.utils import CachedAttribute

logger = logging.getLogger(__name__)


def _uniform_spacing(coord: xr.DataArray, dim: str) -> float:
    """
    Return the uniform positive step size of a 1D spatial coordinate.

    Returns
    -------
    float
        Uniform positive grid step.

    Raises
    ------
    ValueError
        If ``coord`` is not 1D with >=2 finite, strictly increasing, uniform values.
    """
    raw = np.asarray(coord.values)
    if raw.ndim != 1 or raw.size < 2:
        raise ValueError(
            f"Cutout '{dim}' must be 1D with at least 2 points (got shape {raw.shape})."
        )
    values = raw.astype(np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Cutout '{dim}' coordinate contains non-finite values.")
    diffs = np.diff(values)
    if not np.all(np.isfinite(diffs)):
        raise ValueError(f"Cutout '{dim}' step size overflows finite precision.")
    if np.any(diffs <= 0):
        raise ValueError(
            f"Cutout '{dim}' must be strictly increasing (min step: {float(np.min(diffs)):g})."
        )
    n_steps = values.size - 1
    step = float(values[-1] / n_steps - values[0] / n_steps)
    max_abs = float(np.max(np.abs(values)))
    is_f32_like = np.issubdtype(raw.dtype, np.floating) and (
        raw.dtype.itemsize < 8
        or (
            max_abs <= float(np.finfo(np.float32).max)
            and np.array_equal(values, values.astype(np.float32).astype(np.float64))
        )
    )
    if is_f32_like:
        f_type = raw.dtype.type if raw.dtype.itemsize < 8 else np.float32
        ulp = float(np.spacing(f_type(max_abs)))
        diff_tol = min(max(1e-6 * step, 1.5 * ulp), 5e-3 * step)
        pos_tol = min(max(1e-5 * step, 2.5 * ulp), 1e-2 * step)
    else:
        ulp64 = float(np.spacing(np.float64(max_abs)))
        diff_tol = max(1e-6 * step, 16.0 * ulp64)
        pos_tol = max(1e-5 * step, 16.0 * ulp64)

    cum_err = np.cumsum(diffs - step)
    if not (
        np.all(np.abs(diffs - step) <= diff_tol) and np.all(np.abs(cum_err) <= pos_tol)
    ):
        raise ValueError(
            f"Cutout '{dim}' coordinate is not uniformly spaced "
            f"(step range: {float(np.min(diffs)):g} to {float(np.max(diffs)):g})."
        )
    rounded = float(round(step, 8))
    return rounded if rounded > 0 and abs(rounded - step) <= 1e-5 * step else step


class Cutout:
    """
    Cutout base class.

    This class builds the starting point for most atlite
    functionalities.
    """

    def __init__(self, path: PathLike, **cutoutparams: Any) -> None:
        """
        Provide an atlite cutout object.

        Create a cutout object to use atlite operations on it. Based on the
        provided parameters, atlite first checks whether this cutout already
        exists on disk and if yes, loads this cutout.

        If the cutout does not yet exist on disk, then atlite creates an
        "unprepared" cutout object. This does not yet contain the full data.
        The process of preparing (loading the data) can then be started with
        `cutout.prepare()`.

        Parameters
        ----------
        path : str | path-like
            NetCDF from which to load or where to store the cutout.
        module : str or list
            The dataset(s) which works as a basis for the cutout. Available
            modules are "era5", "sarah" and "gebco".
            This is necessary when building a new cutout.
            If more than one module is given, their order determines how atlite
            fills up missing features when preparing the cutout with
            `Cutout.prepare()`. For example `influx_diffuse` is provided by
            the `sarah` and the `era5` module. Prioritizing sarah and setting
            module=['sarah', 'era5'] will load `influx_diffuse` from the sarah
            module and ignoring the era5 'influx_diffuse' data.
        time : str | slice
            Time range to include in the cutout, e.g. "2011" or
            ("2011-01-05", "2011-01-25")
            This is necessary when building a new cutout.
        bounds : DataFrame | Tuple, optional
            The outer bounds of the cutout containing (min.long, min.lat, max.long, max.lat)
            or a single-row DataFrame with [["minx", "miny", "maxx", "maxy"]] column values.
            From GeoPandas DataFrames and Series, this is easily accessible through `.geometry.bounds`.
        x : slice, optional
            Outer longitudinal bounds for the cutout (west, east).
        y : slice, optional
            Outer latitudinal bounds for the cutout (south, north).
        dx : float, optional
            Step size of the x coordinate. The default is 0.25.
        dy : float, optional
            Step size of the y coordinate. The default is 0.25.
        dt : str, optional
            Frequency of the time coordinate. The default is 'h'. Valid are all
            pandas offset aliases.
        chunks : dict or str
            Chunks when opening NetCDF files. For cutout preparation it is recommended
            to chunk only along the time dimension. Defaults to "auto" for existing
            cutouts, which aligns the chunks with the chunks stored in the file, and
            to {'time': 100} for new cutouts.
        data : xr.Dataset
            User provided cutout data. Save the cutout using `Cutout.to_file()`
            afterwards.
        **cutoutparams
            Additional keyword arguments. See Other Parameters below.

        Other Parameters
        ----------------
        sanitize : bool, default True
            Whether to sanitize the data when preparing the cutout. Takes
            effect for 'era5' data loading.
        sarah_dir : str, Path
            Directory of on-disk sarah data. This must be given when using the
            sarah module.
        sarah_interpolate : bool, default True
            Whether to interpolate NaN's in the SARAH data. This takes effect for
            sarah data which has missing data for areas where dawn and
            nightfall happens (ca. 30 min gap).
        gebco_path : str
            Path to find the gebco NetCDF file. Only necessary when including
            the gebco module.
        parallel : bool, default False
            Whether to open dataset in parallel mode. Take effect for all
            xr.open_mfdataset usages.

        Raises
        ------
        TypeError
            If required arguments are missing when building a new cutout.
        ValueError
            If ``bounds`` has an invalid format.
        atlite.schema.IncompatibleCutoutError
            If the cutout's schema version is not supported by this version of
            atlite.

        Warns
        -----
        atlite.schema.OutdatedCutoutWarning
            If the cutout has an older, still supported schema version.

        """  # noqa: DOC502 (IncompatibleCutoutError is raised by check_schema_version)
        path = Path(path).with_suffix(".nc")
        chunks = cutoutparams.pop("chunks", "auto" if path.is_file() else {"time": 100})
        if isinstance(chunks, dict):
            storable_chunks = {f"chunksize_{k}": v for k, v in (chunks or {}).items()}
        else:
            storable_chunks = {}

        # Three cases. First, cutout exists -> take the data.
        # Second, data is given -> take it. Third, else -> build a new cutout
        if path.is_file():
            data = xr.open_dataset(str(path), chunks=chunks)
            check_schema_version(schema_version_from_attrs(data.attrs), path)
            data.attrs.update(storable_chunks)
            if cutoutparams:
                warn(
                    f"Arguments {', '.join(cutoutparams)} are ignored, since "
                    "cutout is already built.",
                    stacklevel=2,
                )
        elif "data" in cutoutparams:
            data = cutoutparams.pop("data")
            require_supported_schema_version(schema_version_from_attrs(data.attrs))
        else:
            logger.info("Building new cutout %s", path)

            if "bounds" in cutoutparams:
                bounds = cutoutparams.pop("bounds")
                # If its a dataframe, we will extract the values
                if isinstance(bounds, pd.DataFrame) and bounds.shape[0] == 1:
                    x1, y1, x2, y2 = bounds.iloc[0][
                        ["minx", "miny", "maxx", "maxy"]
                    ].to_list()
                elif isinstance(bounds, tuple):  # If its a tuple
                    x1, y1, x2, y2 = bounds
                else:
                    raise ValueError(
                        "`bounds` must be a tuple or a DataFrame with a single row entry."
                    )
                cutoutparams.update(x=slice(x1, x2), y=slice(y1, y2))

            try:
                x = cutoutparams.pop("x")
                y = cutoutparams.pop("y")
                time = cutoutparams.pop("time")
                module = cutoutparams.pop("module")
            except KeyError as exc:
                raise TypeError(
                    "Arguments 'time' and 'module' must be "
                    "specified. Spatial bounds must either be "
                    "passed via argument 'bounds' or 'x' and 'y'."
                ) from exc

            # TODO: check for dx, dy, x, y fine with module requirements
            coords = get_coords(x, y, time, **cutoutparams)

            attrs = {
                SCHEMA_VERSION_ATTR: CUTOUT_SCHEMA_VERSION,
                "module": module,
                "prepared_features": [],
                **storable_chunks,
                **cutoutparams,
            }
            data = xr.Dataset(coords=coords, attrs=attrs)

        module_attr = data.attrs.get("module")
        assert module_attr is not None, "Cutout data missing 'module' attribute"
        modules = atleast_1d(module_attr)
        crs = {CRS(datamodules[m].crs) for m in modules}
        assert len(crs) == 1, f"CRS of {module} not compatible"

        self.path = path
        self.data = data

    @property
    def schema_version(self) -> int:
        """Schema version of the cutout's file format."""
        return schema_version_from_attrs(self.data.attrs)

    @property
    def name(self) -> str:
        """Name of the cutout."""
        return self.path.stem

    @property
    def module(self) -> str | list[str]:
        """Data module of the cutout."""
        return cast("str | list[str]", self.data.attrs["module"])

    @property
    def crs(self) -> CRS:
        """Coordinate Reference System of the cutout."""
        return CRS(datamodules[atleast_1d(self.module)[0]].crs)

    @property
    def available_features(self) -> pd.Index:
        """List of available weather data features for the cutout."""
        return available_features(self.module)

    @property
    def chunks(self) -> dict[str, int] | None:
        """Chunking of the cutout data used by dask."""
        chunks = {
            k.lstrip("chunksize_"): v
            for k, v in self.data.attrs.items()
            if k.startswith("chunksize_")
        }
        return None if chunks == {} else chunks

    @property
    def coords(self) -> xr.Coordinates:
        """Geographic coordinates of the cutout."""
        return self.data.coords

    @property
    def shape(self) -> tuple[int, int]:
        """Size of spatial dimensions (y, x) of the cutout data."""
        return len(self.coords["y"]), len(self.coords["x"])

    @property
    def extent(self) -> NDArray:
        """Total extent of the area covered by the cutout (x, X, y, Y)."""
        xs, ys = self.coords["x"].values, self.coords["y"].values
        dx, dy = self.dx, self.dy
        return np.array([
            xs[0] - dx / 2,
            xs[-1] + dx / 2,
            ys[0] - dy / 2,
            ys[-1] + dy / 2,
        ])

    @property
    def bounds(self) -> NDArray:
        """Total bounds of the area covered by the cutout (x, y, X, Y)."""
        return self.extent[[0, 2, 1, 3]]

    @property
    def transform(self) -> rio.Affine:
        """Affine transform of the cutout."""
        return rio.Affine(
            self.dx,
            0,
            self.coords["x"].values[0] - self.dx / 2,
            0,
            self.dy,
            self.coords["y"].values[0] - self.dy / 2,
        )

    @property
    def transform_r(self) -> rio.Affine:
        """Affine transform of the cutout with reverse y-order."""
        return rio.Affine(
            self.dx,
            0,
            self.coords["x"].values[0] - self.dx / 2,
            0,
            -self.dy,
            self.coords["y"].values[-1] + self.dy / 2,
        )

    @property
    def dx(self) -> float:
        """Spatial resolution on the x coordinates.

        Raises
        ------
        ValueError
            If ``x`` is not 1D, finite, strictly increasing, and uniform.
        """  # noqa: DOC502 (raised by _uniform_spacing)
        return _uniform_spacing(self.coords["x"], "x")

    @property
    def dy(self) -> float:
        """Spatial resolution on the y coordinates.

        Raises
        ------
        ValueError
            If ``y`` is not 1D, finite, strictly increasing, and uniform.
        """  # noqa: DOC502 (raised by _uniform_spacing)
        return _uniform_spacing(self.coords["y"], "y")

    @property
    def dt(self) -> str | None:
        """Time resolution of the cutout."""
        return pd.infer_freq(self.coords["time"].to_index())  # type: ignore[no-any-return]

    @property
    def prepared(self) -> bool:
        """Boolean indicating whether all available features are prepared."""
        return self.prepared_features.sort_index().equals(  # type: ignore[no-any-return]
            self.available_features.sort_index()
        )

    @property
    def prepared_features(self) -> pd.Series[Any]:
        """List of prepared features in the cutout."""
        index = [
            (self.data[v].attrs["module"], self.data[v].attrs["feature"])
            for v in self.data
        ]
        index = pd.MultiIndex.from_tuples(index, names=["module", "feature"])
        return pd.Series(list(self.data), index, dtype=object)

    @CachedAttribute
    def grid(self) -> gpd.GeoDataFrame:
        """
        Cutout grid with coordinates and geometries.

        The coordinates represent the centers of the grid cells.

        Returns
        -------
        geopandas.GeoDataFrame
            Frame with coordinate columns 'x' and 'y', and geometries of the
            corresponding grid cells.

        Raises
        ------
        ValueError
            If ``x`` or ``y`` coordinates are not strictly increasing and
            uniformly spaced with at least 2 points.

        """  # noqa: DOC502 (raised via self.dx / self.dy)
        xs, ys = np.meshgrid(self.coords["x"], self.coords["y"])
        coords = np.asarray((np.ravel(xs), np.ravel(ys))).T
        span = np.array([self.dx, self.dy]) / 2
        cells = [box(*c) for c in np.hstack((coords - span, coords + span))]
        return gpd.GeoDataFrame(
            {"x": coords[:, 0], "y": coords[:, 1], "geometry": cells},
            crs=self.crs,
        )

    def sel(
        self,
        path: PathLike | None = None,
        bounds: Sequence[float] | None = None,
        buffer: float = 0,
        **kwargs: Any,
    ) -> Cutout:
        """
        Select parts of the cutout.

        Parameters
        ----------
        path : str | path-like
            File where to store the sub-cutout. Defaults to a temporary file.
        bounds : gpd.GeoSeries.bounds | DataFrame, optional
            The outer bounds of the cutout or as a DataFrame
            containing (min.long, min.lat, max.long, max.lat).
        buffer : float, optional
            Buffer around the bounds. The default is 0.
        **kwargs :
            Passed to `xr.Dataset.sel` for data selection.

        Returns
        -------
        selected : Cutout
            Selected cutout.

        """
        if path is None:
            path = mktemp(
                prefix=f"{self.path.stem}-",
                suffix=self.path.suffix,
                dir=self.path.parent,
            )

        if bounds is not None:
            if buffer > 0:
                bounds = box(*bounds).buffer(buffer).bounds
                assert bounds is not None
            x1, y1, x2, y2 = bounds
            kwargs.update(x=slice(x1, x2), y=slice(y1, y2))
        data = self.data.sel(**kwargs)
        return Cutout(path, data=data)

    def merge(
        self, other: Cutout, path: PathLike | None = None, **kwargs: Any
    ) -> Cutout:
        """
        Merge two cutouts into a single cutout.

        Parameters
        ----------
        other : atlite.Cutout
            Other cutout to merge.
        path : str | path-like
            File where to store the merged cutout. Defaults to a temporary file.
        **kwargs
            Keyword arguments passed to `xarray.merge()`.

        Returns
        -------
        merged : Cutout
            Merged cutout.

        Raises
        ------
        ValueError
            If the cutouts have different schema versions.

        """
        assert isinstance(other, Cutout)

        if self.schema_version != other.schema_version:
            raise ValueError(
                f"Cannot merge cutouts with different schema versions "
                f"({self.schema_version} and {other.schema_version}). "
                "Migrate both to the current version first, then merge. "
                "Use `python -m atlite.migrate` or `atlite.migrate.migrate_cutout`."
            )

        if path is None:
            path = mktemp(
                prefix=f"{self.path.stem}-",
                suffix=self.path.suffix,
                dir=self.path.parent,
            )

        attrs = {**self.data.attrs, **other.data.attrs}
        attrs["module"] = list(set(append(*atleast_1d(self.module, other.module))))
        features = self.prepared_features.index.unique("feature")
        otherfeatures = other.prepared_features.index.unique("feature")
        attrs["prepared_features"] = list(features.union(otherfeatures))

        data = self.data.merge(other.data, **kwargs).assign_attrs(**attrs)

        return Cutout(path, data=data)

    def to_file(self, fn: PathLike | None = None) -> None:
        """
        Save cutout to a NetCDF file.

        Parameters
        ----------
        fn : str | path-like
            File name where to store the cutout, defaults to `cutout.path`.

        """
        if fn is None:
            fn = self.path
        self.data.to_netcdf(fn)

    def __repr__(self) -> str:
        """Return string representation of the cutout.

        Returns
        -------
        str
            Human-readable summary of the cutout.
        """

        def _axis_line(dim: str) -> str:
            raw = np.asarray(self.coords[dim].values)
            flat = raw.ravel()
            if raw.size == 0:
                bstr = "empty"
            elif raw.ndim == 0:
                bstr = f"{float(flat[0]):.2f}"
            else:
                bstr = f"{float(flat[0]):.2f} ⟷ {float(flat[-1]):.2f}"
            try:
                sstr = f"{getattr(self, f'd{dim}'):.2f}"
            except ValueError as err:
                if raw.ndim != 1 or raw.size < 2:
                    sstr = "n/a"
                elif "not uniformly spaced" in str(err):
                    sstr = "non-uniform"
                else:
                    sstr = "invalid"
            return f" {dim} = {bstr}, d{dim} = {sstr}"

        t = np.asarray(self.coords["time"].values)
        tf = t.ravel()
        t_str = (
            f"{np.datetime_as_string(tf[0], unit='D')} ⟷ {np.datetime_as_string(tf[-1], unit='D')}"
            if t.size
            else "empty"
        )
        dt_str = "None" if t.ndim != 1 or t.size < 3 else str(self.dt)
        feats = list(self.prepared_features.index.unique("feature"))
        return (
            f'<Cutout "{self.name}">\n{_axis_line("x")}\n{_axis_line("y")}\n'
            f" time = {t_str}, dt = {dt_str}\n module = {self.module}\n"
            f" prepared_features = {feats}"
        )

    def indicatormatrix(
        self, shapes: Sequence[BaseGeometry], shapes_crs: CrsLike = 4326
    ) -> sp.lil_matrix | sp.csr_matrix:
        """
        Compute the indicatormatrix.

        The indicatormatrix I[i,j] is a sparse representation of the ratio
        of the area in orig[j] lying in dest[i], where orig and dest are
        collections of polygons, i.e.

        A value of I[i,j] = 1 indicates that the shape orig[j] is fully
        contained in shape dest[j].

        Note that the polygons must be in the same crs.

        Parameters
        ----------
        shapes : Collection of shapely polygons
            Shapes to compute the indicator matrix for.
        shapes_crs : int or CRS, default 4326
            CRS of the shapes.

        Returns
        -------
        I : sp.sparse.lil_matrix
            Indicatormatrix

        """
        return compute_indicatormatrix(self.grid, shapes, self.crs, shapes_crs)

    def intersectionmatrix(
        self, shapes: Sequence[BaseGeometry], shapes_crs: CrsLike = 4326
    ) -> sp.lil_matrix | sp.csr_matrix:
        """
        Compute the intersectionmatrix.

        The intersectionmatrix is a sparse matrix with entries (i,j) being one
        if shapes orig[j] and dest[i] are intersecting, and zero otherwise.

        Note that the polygons must be in the same crs.

        Parameters
        ----------
        shapes : Collection of shapely polygons
            Shapes to compute the intersection matrix for.
        shapes_crs : int or CRS, default 4326
            CRS of the shapes.

        Returns
        -------
        I : sp.sparse.lil_matrix
            Intersectionmatrix

        """
        return compute_intersectionmatrix(self.grid, shapes, self.crs, shapes_crs)

    def area(self, crs: CrsLike | None = None) -> xr.DataArray:
        """
        Get the area per grid cell as a DataArray with coords (x,y).

        Parameters
        ----------
        crs : int, optional
            The coordinate reference system (CRS) to use for the calculation.
            Defaults to the crs of the cutout.

        Returns
        -------
        xr.DataArray
            A DataArray containing the area per grid cell with coordinates (x,y).

        """
        if crs is None:
            crs = self.crs

        area = self.grid.to_crs(crs).area
        return xr.DataArray(
            area.values.reshape(self.shape),
            [self.coords["y"], self.coords["x"]],
        )

    def uniform_layout(self) -> xr.DataArray:
        """
        Get a uniform capacity layout for all grid cells.

        Returns
        -------
        xr.DataArray
            Layout with value 1 for all grid cells.
        """
        return xr.DataArray(1, [self.coords["y"], self.coords["x"]])

    def uniform_density_layout(
        self, capacity_density: float, crs: CrsLike | None = None
    ) -> xr.DataArray:
        """
        Get a capacity layout from a uniform capacity density.

        Parameters
        ----------
        capacity_density : float
            Capacity density in capacity/projection unit squared.
        crs : int, optional
            CRS to calculate the total area of grid cells.
            Passed to `Cutout.area()`.

        Returns
        -------
        xr.DataArray
            Capacity layout with dimensions 'x' and 'y' indicating the total
            capacity placed within one grid cell.

        """
        return capacity_density * self.area(crs)

    def equals(self, other: Any) -> bool:
        """
        Compare equality with another cutout, ignoring the path attribute.

        Returns
        -------
        bool
            Whether the two cutouts are equal.
        """
        if not isinstance(other, Cutout):
            return NotImplemented  # type: ignore[no-any-return]
        return bool(self.data.equals(other.data))

    def layout_from_capacity_list(self, data, col="Capacity"):
        """
        Get a capacity layout aligned to the cutout based on a capacity list.

        Parameters
        ----------
        data : pandas.DataFrame
            Capacity list with columns 'x', 'y' and col. Each capacity entry
            is added to the grid cell intersecting with the coordinate (x,y).
        col : str, optional
            Name of the column with capacity values. The default is 'Capacity'.

        Returns
        -------
        xr.DataArray
            Capacity layout with dimensions 'x' and 'y' indicating the total
            capacity placed within one grid cell.

        Example
        -------
        >>> import atlite
        >>> import powerplantmatching as pm

        >>> data = pm.data.OPSD_VRE_country('DE')
        >>> data = (data.query('Fueltype == "Solar"')
                    .rename(columns={'lon':'x', 'lat':'y'}))

        >>> cutout = atlite.Cutout('Germany', x = slice(-5, 15), y = slice(40, 55),
                       time='2013-06-01', module='era5')
        >>> cutout.prepare(features=['influx', 'temperature'])
        >>> layout = cutout.layout_from_capacity_list(data)
        >>> pv = cutout.pv('CdTe', 'latitude_optimal', layout=layout)
        >>> pv.plot()

        """
        x_grid = self.data.x.values
        y_grid = self.data.y.values

        # Find nearest grid indices
        ix = np.searchsorted(x_grid, data.x.values, side="left")
        iy = np.searchsorted(y_grid, data.y.values, side="left")

        # clip if outside of cutout
        ix = np.clip(ix, 0, len(x_grid) - 1)
        iy = np.clip(iy, 0, len(y_grid) - 1)
        # move to best distance - assumes equal size steps; index 0 has no left
        # neighbour (ix - 1 would wrap around to the last cell)
        ix = ix - (
            (ix > 0) & (data.x.values - x_grid[ix - 1] < x_grid[ix] - data.x.values)
        )
        iy = iy - (
            (iy > 0) & (data.y.values - y_grid[iy - 1] < y_grid[iy] - data.y.values)
        )

        data = data.assign(x=x_grid[ix], y=y_grid[iy]).groupby(["y", "x"])[col].sum()
        return data.to_xarray().reindex_like(self.data).fillna(0)

    availabilitymatrix = compute_availabilitymatrix

    # Preparation functions

    prepare = cutout_prepare

    # Conversion and aggregation functions

    convert_and_aggregate = convert_and_aggregate

    cooling_demand = cooling_demand

    heat_demand = heat_demand

    temperature = temperature

    soil_temperature = soil_temperature

    dewpoint_temperature = dewpoint_temperature

    coefficient_of_performance = coefficient_of_performance

    solar_thermal = solar_thermal

    wind = wind

    irradiation = irradiation

    pv = pv

    csp = csp

    runoff = runoff

    hydro = hydro

    line_rating = line_rating
