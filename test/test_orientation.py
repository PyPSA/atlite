# SPDX-FileCopyrightText: Contributors to atlite <https://github.com/pypsa/atlite>
#
# SPDX-License-Identifier: MIT

"""Tests for solar panel orientation utilities."""

import numpy as np
import pytest
import xarray as xr

from atlite.pv.orientation import make_latitude_optimal


@pytest.mark.parametrize(
    ("lat_deg", "expected_slope_deg", "expected_azimuth_deg"),
    [
        (0.0, 0.0, 180.0),
        (25.0, 0.87 * 25.0, 180.0),
        (-25.0, 0.87 * 25.0, 0.0),
        (26.0, 0.76 * 26.0 + 3.1, 180.0),
        (40.0, 0.76 * 40.0 + 3.1, 180.0),
        (-40.0, 0.76 * 40.0 + 3.1, 0.0),
        (50.0, 0.76 * 50.0 + 3.1, 180.0),
        (55.0, 40.0, 180.0),
        (-55.0, 40.0, 0.0),
    ],
)
def test_latitude_optimal_tilt_and_azimuth(
    lat_deg, expected_slope_deg, expected_azimuth_deg
):
    lat = xr.DataArray([np.radians(lat_deg)], coords={"y": [lat_deg]}, dims=["y"])
    lon = xr.DataArray([0.0], coords={"y": [lat_deg]}, dims=["y"])

    res = make_latitude_optimal()(lon, lat, xr.Dataset())

    np.testing.assert_allclose(np.degrees(res["slope"].values), [expected_slope_deg])
    np.testing.assert_allclose(
        np.degrees(res["azimuth"].values), [expected_azimuth_deg]
    )
