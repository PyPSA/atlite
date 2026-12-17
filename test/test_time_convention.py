# SPDX-FileCopyrightText: Contributors to atlite <https://github.com/pypsa/atlite>
#
# SPDX-License-Identifier: MIT

"""Tests that values labelled t represent the period starting at t."""

import numpy as np
import pandas as pd
import xarray as xr

from atlite import Cutout
from atlite.datasets import era5

TIME = pd.date_range("2013-12-31 20:00", periods=4, freq="h")


def hours(t: pd.DatetimeIndex) -> np.ndarray:
    return ((t - TIME[0]) / pd.Timedelta(1, "h")).to_numpy()


def fake_retrieve_data(variable, year, month, day, time, **_):
    """
    Return ERA5 runoff whose value is the hour of its validity time.

    Returns
    -------
    xr.Dataset
        Raw runoff for all requested hours.
    """
    stamps = [
        f"{y}-{m}-{d} {h}" for y in year for m in month for d in day for h in time
    ]
    t = pd.DatetimeIndex(pd.to_datetime(stamps, errors="coerce").dropna())
    values = np.broadcast_to(hours(t)[:, None, None], (len(t), 2, 2))
    return xr.Dataset(
        {"ro": (("valid_time", "latitude", "longitude"), values)},
        coords={"valid_time": t, "latitude": [50.25, 50.0], "longitude": [0.0, 0.25]},
    )


def test_era5_accumulations_are_start_labelled(tmp_path, monkeypatch):
    """The CDS request includes the next year's first hour, which becomes the last label."""
    monkeypatch.setattr(era5, "retrieve_data", fake_retrieve_data)
    cutout = Cutout(
        tmp_path / "c",
        module="era5",
        x=slice(0, 0.25),
        y=slice(50, 50.25),
        time=slice(TIME[0], TIME[-1]),
    )
    ds = era5.get_data(cutout, "runoff", tmpdir=tmp_path)
    assert ds.indexes["time"].equals(TIME)
    np.testing.assert_array_equal(ds["runoff"].isel(x=0, y=0), hours(TIME) + 1)
