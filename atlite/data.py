# SPDX-FileCopyrightText: Contributors to atlite <https://github.com/pypsa/atlite>
#
# SPDX-License-Identifier: MIT
"""Management of data retrieval and structure."""

from __future__ import annotations

import gc
import logging
import os
import time
from functools import wraps
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp, mkstemp
from typing import TYPE_CHECKING, Any

import pandas as pd
import xarray as xr
from dask import compute as dask_compute
from dask import delayed
from dask.diagnostics import ProgressBar
from dask.utils import SerializableLock
from numpy import atleast_1d

from atlite.datasets import modules as datamodules
from atlite.schema import (
    SCHEMA_VERSION_ATTR,
    require_current_schema_version,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from atlite._types import DataFormat, PathLike
    from atlite.cutout import Cutout

logger = logging.getLogger(__name__)


def _rename_with_retry(source: Path, target: Path, attempts: int = 20) -> None:
    """Rename a file, retrying while Windows still holds handles on it."""
    for attempt in range(attempts):
        try:
            source.rename(target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            gc.collect()
            time.sleep(0.25)


def get_features(
    cutout: Cutout,
    module: str,
    features: Iterable[str],
    data_format: DataFormat,
    tmpdir: PathLike | None = None,
    monthly_requests: bool = False,
    concurrent_requests: bool = False,
) -> xr.Dataset:
    """
    Load feature datasets for a cutout module.

    Parameters
    ----------
    cutout : atlite.Cutout
        Cutout for which data is retrieved.
    module : str
        Name of the dataset module.
    features : iterable of str
        Feature names to retrieve from the module.
    data_format : str
        Data format requested from the dataset backend.
    tmpdir : str or pathlib.Path, optional
        Directory for intermediate files.
    monthly_requests : bool, optional
        Whether to split requests into monthly chunks.
    concurrent_requests : bool, optional
        Whether to issue monthly requests concurrently.

    Returns
    -------
    xarray.Dataset
        Merged dataset containing the requested features.
    """
    parameters = cutout.data.attrs
    lock = SerializableLock()
    datasets = []
    get_data = datamodules[module].get_data

    for feature in features:
        feature_data = delayed(get_data)(
            cutout,
            feature,
            tmpdir=tmpdir,
            data_format=data_format,
            lock=lock,
            monthly_requests=monthly_requests,
            concurrent_requests=concurrent_requests,
            **parameters,
        )
        datasets.append(feature_data)

    datasets = dask_compute(*datasets)

    ds: xr.Dataset = xr.merge(datasets, compat="equals")
    for v in ds:
        da = ds[v]
        da.attrs["module"] = module
        fd = datamodules[module].features.items()
        da.attrs["feature"] = [k for k, l in fd if v in l].pop()

        if da.chunks is not None:
            da.encoding["chunksizes"] = [c[0] for c in da.chunks]

    return ds


def available_features(module: str | Sequence[str] | None = None) -> pd.Series[str]:
    """
    Inspect the available features of all or a selection of modules.

    Parameters
    ----------
    module : str/list, optional
        Module name(s) which to inspect. The default None will result in all
        modules

    Returns
    -------
    pd.Series
        A Series of all variables. The MultiIndex indicated which module
        provides the variable and with which feature name the variable can be
        obtained.

    """
    features = {name: m.features for name, m in datamodules.items()}
    features_frame = (
        pd
        .DataFrame(features)
        .unstack()
        .dropna()
        .rename_axis(index=["module", "feature"])
        .rename("variables")
    )
    if module is not None:
        features_frame = features_frame.reindex(atleast_1d(module), level="module")
    return features_frame.explode()


def non_bool_dict(d: dict[str, Any]) -> dict[str, Any]:
    """
    Convert boolean dictionary values to integers.

    Parameters
    ----------
    d : dict
        Dictionary to convert.

    Returns
    -------
    dict
        Dictionary with boolean values replaced by ``0`` or ``1``.
    """
    return {k: v if not isinstance(v, bool) else int(v) for k, v in d.items()}


def maybe_remove_tmpdir(
    func: Callable[..., Any],
) -> Callable[..., Any]:
    """
    Wrap a function to manage a temporary directory.

    Parameters
    ----------
    func : callable
        Function accepting a ``tmpdir`` keyword argument.

    Returns
    -------
    callable
        Wrapped function that creates and removes a temporary directory when
        ``tmpdir`` is not provided.
    """

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("tmpdir"):
            res: Any = func(*args, **kwargs)
        else:
            kwargs["tmpdir"] = mkdtemp()
            try:
                res = func(*args, **kwargs)
            finally:
                rmtree(kwargs["tmpdir"])
        return res

    return wrapper


@maybe_remove_tmpdir
def cutout_prepare(
    cutout: Cutout,
    features: str | Sequence[str] | None = None,
    tmpdir: PathLike | None = None,
    data_format: DataFormat = "grib",
    overwrite: bool = False,
    compression: dict[str, Any] | None = None,
    show_progress: bool = False,
    dask_kwargs: dict[str, Any] | None = None,
    monthly_requests: bool = False,
    concurrent_requests: bool = False,
) -> Cutout:
    """
    Prepare all or a selection of features in a cutout.

    This function loads the feature data of a cutout, e.g. influx or runoff.
    When not specifying the `feature` argument, all available features will be
    loaded. The function compares the variables which are already included in
    the cutout with the available variables of the modules specified by the
    cutout. It detects missing variables and stores them into the netcdf file
    of the cutout.


    Parameters
    ----------
    cutout : atlite.Cutout
        The cutout to process.
    features : str/list, optional
        Feature(s) to be prepared. The default slice(None) results in all
        available features.
    tmpdir : str/Path, optional
        Directory in which temporary files (for example retrieved ERA5 netcdf
        files) are stored. If set, the directory will not be deleted and the
        intermediate files can be examined. The path must be a valid path.
    data_format : str, optional
        The data format used to retrieve the data. Only relevant for ERA5 data. The default is 'grib'.
    overwrite : bool, optional
        Whether to overwrite variables which are already included in the
        cutout. The default is False.
    compression : None/dict, optional
        Variable encoding for compression, applied to all variables of the
        cutout when the file is written. The compression is handled via
        xarray.Dataset.to_netcdf(...), for details see:
        https://docs.xarray.dev/en/stable/generated/xarray.Dataset.to_netcdf.html .
        The default uses zlib compression after BitRound quantization to 14
        mantissa bits (relative error below 2**-15 = 3.1e-5), see Klöwer et al.
        (2021), https://doi.org/10.1038/s43588-021-00156-2 . For lossless
        compression, remove 'quantize_mode' and 'significant_digits'. zstd
        ({'compression': 'zstd'}) is faster but cannot be read with pip
        installations of netCDF4 on Windows.
        Default is {'zlib': True, 'complevel': 4, 'shuffle': True,
        'quantize_mode': 'BitRound', 'significant_digits': 14}.
    show_progress : bool, optional
        If True, a progress bar is shown. The default is False.
    dask_kwargs : dict, default {}
        Dict with keyword arguments passed to `dask.compute`.
    monthly_requests : bool, optional
        If True, ERA5 and ERA5-corrected data are requested on a monthly basis.
        This is useful for large cutouts, where the data is requested in smaller
        chunks. The default is False.
    concurrent_requests : bool, optional
        If True, the time-chunked data requests are posted concurrently. The
        default is False.

    Returns
    -------
    cutout : atlite.Cutout
        Cutout with prepared data. The variables are stored in `cutout.data`.


    Raises
    ------
    ValueError
        If ``tmpdir`` is None.
    FileNotFoundError
        If ``tmpdir`` does not exist.
    atlite.schema.IncompatibleCutoutError
        If features is to be added to an existing cutout that is not the recommended
        schema version of the installed version of ``atlite``.
    RuntimeError
        If the data of a module sets the cutout's schema version attribute.

    """  # noqa: DOC502 (IncompatibleCutoutError is raised by require_current_schema_version)
    if dask_kwargs is None:
        dask_kwargs = {}

    if compression is None:
        compression = {
            "zlib": True,
            "complevel": 4,
            "shuffle": True,
            "quantize_mode": "BitRound",
            "significant_digits": 14,
        }

    if cutout.prepared and not overwrite:
        logger.info("Cutout already prepared.")
        return cutout

    require_current_schema_version(cutout.schema_version, cutout.path)

    if tmpdir is None:
        raise ValueError("tmpdir cannot be None")
    temp_dir_path = Path(tmpdir)
    if not temp_dir_path.is_dir():
        raise FileNotFoundError(f"The tmpdir: {temp_dir_path} does not exist.")
    logger.info("Storing temporary files in %s", tmpdir)

    modules_list = atleast_1d(cutout.module).tolist()
    features_normalized = atleast_1d(features) if features else slice(None)
    prepared = set(atleast_1d(cutout.data.attrs["prepared_features"]))

    target = (
        available_features(modules_list).loc[:, features_normalized].drop_duplicates()
    )

    for module in target.index.unique("module"):
        missing_vars = target[module]
        if not overwrite:
            missing_vars = missing_vars[lambda v: ~v.isin(cutout.data)]
        if missing_vars.empty:
            continue
        logger.info("Calculating and writing with module %s:", module)
        missing_features = missing_vars.index.unique("feature")
        ds = get_features(
            cutout,
            module,
            missing_features,
            data_format=data_format,
            tmpdir=tmpdir,
            monthly_requests=monthly_requests,
            concurrent_requests=concurrent_requests,
        )
        if SCHEMA_VERSION_ATTR in ds.attrs:
            raise RuntimeError(
                f"Data of module '{module}' must not contain attribute '{SCHEMA_VERSION_ATTR}'."
            )
        prepared |= set(missing_features)

        cutout.data.attrs.update({"prepared_features": list(prepared)})
        attrs = non_bool_dict(cutout.data.attrs)
        attrs.update(ds.attrs)

        ds = cutout.data.merge(ds[missing_vars.values]).assign_attrs(**attrs)

        if compression:
            for v in ds.data_vars:
                ds[v].encoding.update(compression)

        directory, filename = os.path.split(str(cutout.path))
        fd, tmp = mkstemp(suffix=filename, dir=directory)
        os.close(fd)

        logger.debug("Writing cutout to file...")
        write_job = ds.to_netcdf(tmp, compute=False)
        if show_progress:
            with ProgressBar(minimum=2):
                write_job.compute(**dask_kwargs)
        else:
            write_job.compute(**dask_kwargs)
        del write_job
        if cutout.path.exists():
            cutout.data.close()
            # release lazily opened handles of the old file (Windows cannot
            # replace files that are still open)
            gc.collect()
            cutout.path.unlink()
        _rename_with_retry(Path(tmp), cutout.path)

        cutout.data = xr.open_dataset(cutout.path, chunks="auto")

    return cutout
