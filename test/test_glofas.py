# SPDX-FileCopyrightText: Contributors to atlite <https://github.com/pypsa/atlite>
#
# SPDX-License-Identifier: MIT

"""Tests for the GloFAS dataset module."""

import numpy as np
import pandas as pd
import xarray as xr

from atlite import Cutout
from atlite.datasets import glofas

DAYS = pd.date_range("2013-12-30", periods=2, freq="D")


def fake_retrieve_data(variable, year, month, day, **_):
    """
    Return GloFAS discharge timestamped at the end of each flow day.

    Returns
    -------
    xr.Dataset
        Discharge equal to the day of year of its timestamp.
    """
    stamps = [
        f"{y}-{m}-{d}"
        for y in [year]
        for m in np.atleast_1d(month)
        for d in np.atleast_1d(day)
    ]
    t = pd.DatetimeIndex(pd.to_datetime(stamps, errors="coerce").dropna())
    values = np.broadcast_to(t.dayofyear.to_numpy()[:, None, None], (len(t), 2, 2))
    return xr.Dataset(
        {"dis24": (("valid_time", "latitude", "longitude"), values)},
        coords={"valid_time": t, "latitude": [50.1, 50.0], "longitude": [0.0, 0.1]},
    )


def test_glofas_includes_last_day(tmp_path, monkeypatch):
    monkeypatch.setattr(glofas, "retrieve_data", fake_retrieve_data)
    cutout = Cutout(
        tmp_path / "c",
        module="glofas",
        x=slice(0, 0.1),
        y=slice(50, 50.1),
        time=slice(DAYS[0], DAYS[-1]),
        dt="D",
    )
    ds = glofas.get_data(cutout, "discharge", tmpdir=tmp_path)
    assert ds.indexes["time"].equals(DAYS)
