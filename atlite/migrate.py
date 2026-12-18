# SPDX-FileCopyrightText: Contributors to atlite <https://github.com/pypsa/atlite>
#
# SPDX-License-Identifier: MIT
"""
Explicit migration of cutouts to the current schema version.

Write the migrated cutout to a new file and keep the original:

```bash
python -m atlite.migrate path/to/cutout.nc --output path/to/migrated.nc
```

or, from Python:

```python
from atlite.migrate import migrate_cutout

migrate_cutout("path/to/cutout.nc", output="path/to/migrated.nc")
```

Overwriting the original file requires ``--in-place`` (``in_place=True``).

Each migration step upgrades a cutout file by exactly one schema version and is
registered in ``MIGRATIONS`` under the version it upgrades from.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import pandas as pd
import xarray as xr

from atlite.datasets.era5 import accumulated_features
from atlite.pv.solar_position import SolarPosition
from atlite.schema import (
    CUTOUT_SCHEMA_VERSION,
    SCHEMA_VERSION_ATTR,
    IncompatibleCutoutError,
    read_schema_version,
    require_supported_schema_version,
    schema_version_from_attrs,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from atlite._types import PathLike

logger = logging.getLogger(__name__)


def _migrate_v0_to_v1(path: Path) -> None:
    """Migrate a cutout file in place from schema version 0 to 1."""
    # v1 only adds the version attribute
    # Appending a dataset without variables updates the meta attributes in the header and leaves the data untouched
    xr.Dataset(attrs={SCHEMA_VERSION_ATTR: 1}).to_netcdf(path, mode="a")


def _fetch_last_hour(ds: xr.Dataset, acc: xr.Dataset) -> xr.Dataset:
    from atlite import Cutout

    (module,) = {da.attrs["module"] for da in acc.values()}
    attrs = {SCHEMA_VERSION_ATTR: 2, "module": module, "prepared_features": []}
    with TemporaryDirectory() as tmpdir:
        data = xr.Dataset(coords=ds.isel(time=[-1]).coords, attrs=attrs)
        cutout = Cutout(Path(tmpdir) / "last.nc", data=data)
        features = sorted({da.attrs["feature"] for da in acc.values()})
        return cutout.prepare(features=features).data[list(acc)].load()


def _migrate_v1_to_v2(path: Path) -> None:
    """
    Migrate a cutout file in place from schema version 1 to 2.

    ERA5 accumulations move from the end to the start of their hour, which
    needs the hour after the cutout from the cutout's module. The solar
    position moves to the midpoint of each period, or for SARAH to the mean
    time of its 30-minute samples.

    Raises
    ------
    IncompatibleCutoutError
        If the cutout has ERA5 accumulations but no hourly time step.
    """
    tmp = path.with_name(f".{path.name}.v2")
    geometry = ["solar_altitude", "solar_azimuth"]
    with xr.open_dataset(path, chunks={}) as ds:
        time = ds.indexes["time"]
        step = time[1] - time[0]
        acc = ds.filter_by_attrs(
            module=lambda m: m in ("era5", "era5-edh"),
            feature=lambda f: f in accumulated_features,
        ).drop_vars(geometry, errors="ignore")
        if acc.data_vars and step != pd.Timedelta(1, "h"):
            raise IncompatibleCutoutError(
                f"Cannot migrate '{path}': ERA5 accumulations need an hourly time step."
            )

        new = xr.Dataset()
        if set(geometry) <= set(ds.data_vars):
            shift = step / 2
            if ds["solar_altitude"].attrs["module"] == "sarah":
                shift -= pd.Timedelta(15, "min")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                sp = SolarPosition(ds.drop_vars(geometry), time_shift=shift)
            new = sp.rename({v: f"solar_{v}" for v in sp.data_vars})
        if acc.data_vars:
            # The value labelled t+1h is the accumulation over [t, t+1h)
            shifted = acc.isel(time=slice(1, None)).assign_coords(time=time[:-1])
            last = _fetch_last_hour(ds, acc)
            new = new.merge(
                xr.concat([shifted, last], "time"), join="exact", compat="no_conflicts"
            )

        for v in new.data_vars:
            new[v].attrs, new[v].encoding = ds[v].attrs, ds[v].encoding
            # Quantize the new values as the original file did
            if bits := new[v].attrs.pop(
                "_QuantizeBitRoundNumberOfSignificantBits", None
            ):
                new[v].encoding |= {
                    "quantize_mode": "BitRound",
                    "significant_digits": int(bits),
                }
        ds.assign(new.data_vars).assign_attrs({SCHEMA_VERSION_ATTR: 2}).to_netcdf(tmp)
    tmp.replace(path)


# Maps the schema version a step upgrades from to the step itself
MIGRATIONS: dict[int, Callable[[Path], None]] = {
    0: _migrate_v0_to_v1,
    1: _migrate_v1_to_v2,
}


def migrate_cutout(
    path: PathLike, output: PathLike | None = None, *, in_place: bool = False
) -> None:
    """
    Migrate a cutout file to the current schema version.

    Exactly one of ``output`` and ``in_place=True`` must be given.

    Parameters
    ----------
    path : str or Path
        Path of the cutout to migrate.
    output : str or Path, optional
        Path where to write the migrated cutout to. Must not exist yet.
    in_place : bool, default False
        Overwrite the original cutout with the migrated cutout.

    Raises
    ------
    ValueError
        If neither or both of ``output`` and ``in_place=True`` are given.
    IncompatibleCutoutError
        If the file is not an atlite cutout or its schema version cannot be
        migrated by this atlite version.
    FileExistsError
        If ``output`` already exists.

    """
    # Overwriting the original must be an explicit choice
    if (output is None) == (not in_place):
        raise ValueError("Specify either an output file or in_place=True")

    path = Path(path)
    with xr.open_dataset(path) as ds:
        attrs = dict(ds.attrs)
    # Files without a version attribute are treated as v0 cutouts, so make sure
    # it is a cutout at all before stamping a version on it
    if "module" not in attrs:
        raise IncompatibleCutoutError(
            f"'{path}' does not appear to be an atlite cutout and is missing the attribute 'module'. "
            f"Aborting."
        )
    version = schema_version_from_attrs(attrs)
    require_supported_schema_version(version, path)

    if output is None:
        target = path
    else:
        output = Path(output)
        if output.exists():
            raise FileExistsError(f"Output file '{output}' already exists.")
        # Migrate a hidden copy next to the output, so `output` only appears
        # once it is complete and the original is not touched before, avoiding
        # corruption on failed upgrades
        target = output.with_name(f".{output.name}.migration")
        shutil.copyfile(path, target)

    try:
        # Actual migration loop. Call all migration functions in order
        for current in range(version, CUTOUT_SCHEMA_VERSION):
            logger.info(
                "Migrating '%s' from schema version %d to %d.",
                path,
                current,
                current + 1,
            )
            MIGRATIONS[current](target)
    except BaseException:
        # Also on KeyboardInterrupt: don't leave a half-migrated copy behind
        if target != path:
            target.unlink(missing_ok=True)
        raise

    if output is not None:
        target.rename(output)


def main(argv: Sequence[str] | None = None) -> int:
    """
    Migrate a cutout from the command line.

    Parameters
    ----------
    argv : sequence of str, optional
        Command line arguments, defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Exit code.

    """
    parser = argparse.ArgumentParser(
        prog="python -m atlite.migrate",
        description="Migrate an atlite cutout to the current schema version "
        f"({CUTOUT_SCHEMA_VERSION}).",
    )
    parser.add_argument("cutout", type=Path, help="Path to the cutout file.")
    # Mirrors migrate_cutout: exactly one destination is required
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument(
        "-o", "--output", type=Path, help="Write to this file, keep the original."
    )
    destination.add_argument(
        "--in-place", action="store_true", help="Overwrite the original file."
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        version = read_schema_version(args.cutout)
        migrate_cutout(args.cutout, args.output, in_place=args.in_place)
    except (IncompatibleCutoutError, OSError) as err:
        # Expected failures: report them without a traceback
        logger.error("%s", err)
        return 1

    logger.info(
        "'%s' has schema version %d (was %d).",
        args.output or args.cutout,
        CUTOUT_SCHEMA_VERSION,
        version,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
