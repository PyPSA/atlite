# SPDX-FileCopyrightText: Contributors to atlite <https://github.com/pypsa/atlite>
#
# SPDX-License-Identifier: MIT
"""
Module for creating cutouts from weather forecasts of the Open-Meteo API.

[Open-Meteo](https://open-meteo.com) serves forecasts and reanalyses of many
national weather services through one free API for non-commercial use, without
an account. The cutout parameter ``open_meteo_api`` selects the endpoint:

- ``"forecast"`` (default): the latest forecast, from a few months back to
  16 days ahead.
- ``"historical-forecast"``: an archive of past forecasts, stitched together
  from the first hours of each model run.
- ``"archive"``: reanalysis data, mainly ERA5.

The cutout parameter ``open_meteo_model`` selects a weather model, e.g.
``"icon_d2"`` or ``"ecmwf_ifs025"``. By default, Open-Meteo combines the
best models for each location.
"""

from __future__ import annotations

import logging
import time
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import requests
import xarray as xr
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from atlite.pv.solar_position import SolarPosition

if TYPE_CHECKING:
    from atlite.cutout import Cutout

logger = logging.getLogger(__name__)

crs = 4326

features = {
    "height": ["height"],
    "wind": ["wnd100m", "wnd_shear_exp", "wnd_azimuth"],
    "influx": ["influx_direct", "influx_diffuse", "solar_altitude", "solar_azimuth"],
    "temperature": ["temperature", "soil temperature", "dewpoint temperature"],
}

static_features = {"height"}

urls = {
    "forecast": "https://api.open-meteo.com/v1/forecast",
    "historical-forecast": "https://historical-forecast-api.open-meteo.com/v1/forecast",
    "archive": "https://archive-api.open-meteo.com/v1/archive",
}
elevation_url = "https://api.open-meteo.com/v1/elevation"
max_locations = 100


def _session() -> requests.Session:
    """
    Create a session that retries requests after server errors.

    Returns
    -------
    requests.Session
        Session with retries.
    """
    retry = Retry(
        total=5,
        backoff_factor=2,
        status_forcelist=[500, 502, 503, 504],
        respect_retry_after_header=False,  # would wait up to an hour at API limits
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def _request(cutout: Cutout, url: str, params: dict[str, Any]) -> list[Any]:
    """
    Request ``url`` for all grid cell centres of a cutout.

    The API accepts at most ``max_locations`` locations per request. Each
    location counts as at least one call towards the API limits. When the limit
    per minute is reached, the request is repeated after one minute.

    Returns
    -------
    list
        Responses, in the order of the grid cells (by ``y``, then ``x``).

    Raises
    ------
    RuntimeError
        If a request fails, e.g. because the hourly or daily limit is reached.
    """
    x, y = np.meshgrid(cutout.coords["x"].values, cutout.coords["y"].values)
    x, y = x.ravel().round(5), y.ravel().round(5)
    logger.info("Open-Meteo: Requesting %d locations from %s", x.size, url)
    session = _session()
    responses = []
    for i in range(0, x.size, max_locations):
        batch = slice(i, i + max_locations)
        locations = {
            "longitude": ",".join(map(str, x[batch])),
            "latitude": ",".join(map(str, y[batch])),
        }
        r = session.get(url, params=params | locations, timeout=300)
        while r.status_code == 429 and "Minutely" in r.text:
            logger.info("Open-Meteo: Limit of calls per minute reached, waiting.")
            time.sleep(60)
            r = session.get(url, params=params | locations, timeout=300)
        if not r.ok:
            raise RuntimeError(f"Open-Meteo request failed: {r.text}")
        data = r.json()
        responses.extend(data if isinstance(data, list) else [data])
    return responses


def _on_grid(cutout: Cutout, values: list[Any], dims: tuple[str, ...]) -> xr.DataArray:
    """
    Arrange values ordered by grid cell on the cutout grid.

    Returns
    -------
    xarray.DataArray
        Values with dimensions ``("y", "x", *dims)`` and ``lon``/``lat`` aliases.
    """
    x, y = cutout.coords["x"].values, cutout.coords["y"].values
    data = np.array(values, dtype=float)
    data = data.reshape(len(y), len(x), *data.shape[1:])
    da = xr.DataArray(data, {"y": y, "x": x}, dims=("y", "x", *dims))
    return da.assign_coords(lon=da.x, lat=da.y)


def retrieve_data(cutout: Cutout, variables: list[str], **params: Any) -> xr.Dataset:
    """
    Download hourly Open-Meteo variables for all grid cells of a cutout.

    Parameters
    ----------
    cutout : atlite.Cutout
        Cutout defining the target grid and time range.
    variables : list of str
        Open-Meteo variable names, e.g. ``"wind_speed_100m"``.
    **params
        Cutout creation parameters. Uses ``open_meteo_api`` and
        ``open_meteo_model``.

    Returns
    -------
    xarray.Dataset
        Dataset with the Open-Meteo variables on the cutout grid.

    Raises
    ------
    ValueError
        If ``open_meteo_api`` is unknown.
    """
    api = params.get("open_meteo_api", "forecast")
    if api not in urls:
        raise ValueError(f"open_meteo_api must be one of {list(urls)}, not {api!r}.")

    time = cutout.coords["time"].to_index()
    query = {
        "hourly": ",".join(variables),
        "start_date": f"{time[0]:%Y-%m-%d}",
        "end_date": f"{time[-1]:%Y-%m-%d}",
        "wind_speed_unit": "ms",
        "timezone": "GMT",
    }
    if "open_meteo_model" in params:
        query["models"] = params["open_meteo_model"]

    logger.info("Open-Meteo: Requesting %s from the %s API", variables, api)
    responses = _request(cutout, urls[api], query)
    ds = xr.Dataset({
        v: _on_grid(cutout, [r["hourly"][v] for r in responses], ("time",))
        for v in variables
    })
    ds = ds.assign_coords(time=pd.to_datetime(responses[0]["hourly"]["time"]))
    return ds.transpose("time", "y", "x").sel(time=time)


def get_data_wind(cutout: Cutout, **params: Any) -> xr.Dataset:
    """
    Retrieve wind speed at 100 m, the wind shear exponent and the wind azimuth.

    Returns
    -------
    xarray.Dataset
        Dataset containing ``wnd100m``, ``wnd_shear_exp`` and ``wnd_azimuth``.
    """
    variables = ["wind_speed_10m", "wind_speed_100m", "wind_direction_100m"]
    ds = retrieve_data(cutout, variables, **params)

    wnd10m, wnd100m = ds["wind_speed_10m"], ds["wind_speed_100m"]
    # with calm wind at either height, assume constant speed over height
    with np.errstate(divide="ignore", invalid="ignore"):
        shear = np.log(wnd10m / wnd100m) / np.log(10 / 100)
    shear = shear.where((wnd10m > 0) & (wnd100m > 0), 0.0)

    # Open-Meteo gives the direction the wind comes from, atlite where it goes
    azimuth = (ds["wind_direction_100m"] + 180) % 360 * np.pi / 180

    return xr.Dataset({
        "wnd100m": wnd100m.assign_attrs(
            units="m s**-1", long_name="100 metre wind speed"
        ),
        "wnd_shear_exp": shear.assign_attrs(units="", long_name="wind shear exponent"),
        "wnd_azimuth": azimuth.assign_attrs(
            units="rad", long_name="100 metre wind azimuth"
        ),
    })


def get_data_influx(cutout: Cutout, **params: Any) -> xr.Dataset:
    """
    Retrieve direct and diffuse solar radiation and the solar position.

    Returns
    -------
    xarray.Dataset
        Dataset containing ``influx_direct``, ``influx_diffuse``,
        ``solar_altitude`` and ``solar_azimuth``.
    """
    ds = retrieve_data(cutout, ["direct_radiation", "diffuse_radiation"], **params)
    ds = ds.rename(direct_radiation="influx_direct", diffuse_radiation="influx_diffuse")
    for v in ds.data_vars:
        ds[v] = ds[v].clip(min=0.0).assign_attrs(units="W m**-2")

    # like ERA5, radiation is the mean of the preceding hour
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        sp = SolarPosition(ds, time_shift=pd.to_timedelta("-30 minutes"))
    sp = sp.rename({v: f"solar_{v}" for v in sp.data_vars})
    return xr.merge([ds, sp])


def get_data_temperature(cutout: Cutout, **params: Any) -> xr.Dataset:
    """
    Retrieve air, soil and dewpoint temperature.

    Returns
    -------
    xarray.Dataset
        Dataset containing ``temperature``, ``soil temperature`` and
        ``dewpoint temperature`` in Kelvin.
    """
    names = {
        "temperature_2m": "temperature",
        "soil_temperature_100_to_255cm": "soil temperature",
        "dewpoint_2m": "dewpoint temperature",
    }
    ds = retrieve_data(cutout, list(names), **params).rename(names)
    for v in ds.data_vars:
        ds[v] = (ds[v] + 273.15).assign_attrs(units="K")
    return ds


def get_data_height(cutout: Cutout, **params: Any) -> xr.Dataset:
    """
    Retrieve the terrain height at the grid cell centres.

    Returns
    -------
    xarray.Dataset
        Dataset containing ``height``.
    """
    responses = _request(cutout, elevation_url, {})
    height = _on_grid(cutout, [h for r in responses for h in r["elevation"]], ())
    return xr.Dataset({"height": height.assign_attrs(units="m")})


_HANDLERS = {
    "wind": get_data_wind,
    "influx": get_data_influx,
    "temperature": get_data_temperature,
    "height": get_data_height,
}


def get_data(cutout: Cutout, feature: str, **creation_parameters: Any) -> xr.Dataset:
    """
    Retrieve Open-Meteo data for one feature of a cutout.

    Parameters
    ----------
    cutout : atlite.Cutout
        Cutout defining the target grid and time range.
    feature : str
        Feature name to retrieve. Must be one of ``features``.
    **creation_parameters
        Cutout creation parameters. ``open_meteo_api`` selects the endpoint,
        ``open_meteo_model`` the weather model. Other parameters are ignored.

    Returns
    -------
    xarray.Dataset
        Prepared dataset for the requested feature.

    Raises
    ------
    ValueError
        If the cutout is not hourly.
    """
    if cutout.dt not in ("h", "1h"):
        raise ValueError("open_meteo only supports hourly cutouts.")
    logger.info("Requesting data for feature %s...", feature)
    return _HANDLERS[feature](cutout, **creation_parameters)
