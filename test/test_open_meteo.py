# SPDX-FileCopyrightText: Contributors to atlite <https://github.com/pypsa/atlite>
#
# SPDX-License-Identifier: MIT

"""Tests for forecast cutouts from the Open-Meteo API."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import requests
from requests.adapters import HTTPAdapter

from atlite import Cutout
from atlite.datasets import open_meteo
from atlite.wind import extrapolate_wind_speed

DAY = "2025-02-10"


class FakeAPI:
    """Answer Open-Meteo requests with weather fields defined per location."""

    def __init__(self):
        self.calls = []
        self.limits = []  # reasons of rate limit errors returned before any data
        self.hourly = {
            "wind_speed_10m": lambda x, y: 5.0,
            "wind_speed_100m": lambda x, y: 8.0,
            "wind_direction_100m": lambda x, y: 270.0,
            "direct_radiation": lambda x, y: 300.0,
            "diffuse_radiation": lambda x, y: 100.0,
            # encodes the location, to check that values land in the right cell
            "temperature_2m": lambda x, y: x + 100 * y,
            "soil_temperature_100_to_255cm": lambda x, y: 8.0,
            "dewpoint_2m": lambda x, y: 2.0,
        }

    def get(self, url, params, timeout):
        self.calls.append(dict(params))
        if self.limits:
            reason = self.limits.pop(0)
            return SimpleNamespace(ok=False, status_code=429, text=reason)
        xs = [float(v) for v in params["longitude"].split(",")]
        ys = [float(v) for v in params["latitude"].split(",")]
        if url == open_meteo.elevation_url:
            return self._response({"elevation": ys})
        end = f"{params['end_date']} 23:00"
        time = pd.date_range(params["start_date"], end, freq="h")
        variables = params["hourly"].split(",")
        body = [
            {
                "hourly": {
                    "time": time.strftime("%Y-%m-%dT%H:%M").tolist(),
                    **{v: [self.hourly[v](x, y)] * len(time) for v in variables},
                }
            }
            for x, y in zip(xs, ys, strict=True)
        ]
        return self._response(body if len(body) > 1 else body[0])

    @staticmethod
    def _response(body):
        return SimpleNamespace(ok=True, status_code=200, json=lambda: body)


@pytest.fixture
def api(monkeypatch):
    fake = FakeAPI()
    monkeypatch.setattr(open_meteo, "_session", lambda: fake)
    return fake


@pytest.fixture
def cutout(tmp_path):
    # central Germany, 11 x 11 = 121 grid cells
    return Cutout(
        tmp_path / "forecast.nc",
        module="open_meteo",
        x=slice(8, 10.5),
        y=slice(50, 52.5),
        time=DAY,
        open_meteo_api="historical-forecast",
    )


def small_cutout(tmp_path, time=DAY, **params):
    return Cutout(
        tmp_path / "small.nc",
        module="open_meteo",
        x=slice(8, 9),
        y=slice(50, 51),
        time=time,
        **params,
    )


def test_cutout_reaches_into_the_future(tmp_path):
    tomorrow = pd.Timestamp.now().normalize() + pd.Timedelta(days=1)
    time = slice(tomorrow, tomorrow + pd.Timedelta(hours=47))
    cutout = small_cutout(tmp_path, time)
    assert (
        cutout
        .coords["time"]
        .to_index()
        .equals(pd.date_range(time.start, time.stop, freq="h"))
    )


def test_large_cutouts_are_requested_in_batches(cutout, api):
    open_meteo.get_data(cutout, "temperature")
    assert [len(c["latitude"].split(",")) for c in api.calls] == [100, 21]


def test_values_land_in_their_grid_cell(cutout, api):
    ds = open_meteo.get_data(cutout, "temperature")
    t = ds["temperature"].isel(time=0)
    expected = t.x + 100 * t.y + 273.15
    np.testing.assert_allclose(t, expected.transpose(*t.dims))


def test_minutely_limit_is_waited_out(cutout, api, monkeypatch):
    waits: list[float] = []
    monkeypatch.setattr(open_meteo.time, "sleep", waits.append)
    api.limits = ["Minutely API request limit exceeded."]
    ds = open_meteo.get_data(cutout, "temperature")
    assert waits == [60]
    assert ds["temperature"].notnull().all()


def test_rate_limits_are_never_retried_silently():
    adapter = open_meteo._session().get_adapter("https://api.open-meteo.com")
    assert isinstance(adapter, HTTPAdapter)
    retry = adapter.max_retries
    assert not retry.is_retry("GET", 429, has_retry_after=True)
    assert retry.is_retry("GET", 503)


def test_hourly_limit_fails_fast(cutout, api):
    api.limits = ["Hourly API request limit exceeded."]
    with pytest.raises(RuntimeError, match="Hourly API request limit"):
        open_meteo.get_data(cutout, "temperature")


@pytest.mark.parametrize(
    ("blows_from", "blows_towards"),
    [(0, np.pi), (90, 1.5 * np.pi), (180, 0), (270, 0.5 * np.pi)],
    ids=["northerly", "easterly", "southerly", "westerly"],
)
def test_wind_azimuth_points_where_the_wind_goes(
    cutout, api, blows_from, blows_towards
):
    api.hourly["wind_direction_100m"] = lambda x, y: blows_from
    ds = open_meteo.get_data(cutout, "wind")
    np.testing.assert_allclose(ds["wnd_azimuth"], blows_towards)


def test_power_law_recovers_wind_at_10m(cutout, api):
    ds = open_meteo.get_data(cutout, "wind")
    wnd10m = extrapolate_wind_speed(ds, to_height=10, method="power")
    np.testing.assert_allclose(wnd10m, 5.0)


def test_calm_wind_has_no_shear(cutout, api):
    api.hourly["wind_speed_10m"] = lambda x, y: 0.0
    ds = open_meteo.get_data(cutout, "wind")
    np.testing.assert_array_equal(ds["wnd_shear_exp"], 0.0)


def test_unknown_api_is_rejected(tmp_path, api):
    cutout = small_cutout(tmp_path, open_meteo_api="nowcast")
    with pytest.raises(ValueError, match="open_meteo_api"):
        cutout.prepare()


def test_model_is_passed_to_the_api(tmp_path, api):
    cutout = small_cutout(tmp_path, open_meteo_model="icon_d2")
    open_meteo.get_data(cutout, "wind", **cutout.data.attrs)
    assert api.calls[0]["models"] == "icon_d2"


def test_prepared_cutout_gives_wind_and_solar_forecasts(cutout, api):
    cutout.prepare()
    assert set(cutout.data) == set(cutout.available_features)
    height = cutout.data["height"]
    np.testing.assert_allclose(height, height.y.broadcast_like(height))

    wind = cutout.wind(
        "Vestas_V112_3MW", interpolation_method="power", capacity_factor=True
    )
    assert ((wind > 0) & (wind < 1)).all()

    # solar needs albedo and top-of-atmosphere radiation from another module
    with pytest.raises(KeyError):
        cutout.pv(panel="CSi", orientation="latitude_optimal")


def test_live_api_returns_plausible_forecast(tmp_path):
    cutout = small_cutout(tmp_path, open_meteo_api="historical-forecast")
    try:
        ds = open_meteo.get_data(cutout, "temperature", **cutout.data.attrs)
    except requests.ConnectionError:
        pytest.skip("Open-Meteo is not reachable")
    except RuntimeError as err:
        if "limit exceeded" not in str(err):
            raise
        pytest.skip("Open-Meteo API limit reached")
    assert ds["temperature"].shape == (24, 5, 5)
    assert ((ds["temperature"] > 233) & (ds["temperature"] < 313)).all()
