# SPDX-FileCopyrightText: Contributors to atlite <https://github.com/pypsa/atlite>
#
# SPDX-License-Identifier: MIT

"""
Synthetic cutouts and river basins for offline tests.

The data are small and made up, but follow simple physics, so that atlite's
conversion functions can run on them without downloading ERA5.
"""

import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import box

from atlite import Cutout
from atlite.pv.solar_position import SolarPosition
from atlite.schema import CUTOUT_SCHEMA_VERSION, SCHEMA_VERSION_ATTR

# Grid spacing in degrees, the same as ERA5.
DX = 0.25
DY = 0.25

# Sunlight arriving at the top of the atmosphere, in W/m², when the sun is
# straight overhead.
SOLAR_CONSTANT = 1361.0

# Longitudes (x) and latitudes (y) of the grid cell centres.
X = np.round(np.arange(0.0, 2.0 + DX / 2, DX), 9)
Y = np.round(np.arange(50.0, 51.0 + DY / 2, DY), 9)


def make_grid(start: str = "2013-01-01", days: int = 7) -> xr.Dataset:
    """
    Create an empty cutout dataset with ERA5-like coordinates and attributes.

    Parameters
    ----------
    start : str, default "2013-01-01"
        First time label.
    days : int, default 7
        Number of days of hourly time steps.

    Returns
    -------
    xarray.Dataset
        Dataset with ``time``, ``y``, ``x``, ``lon`` and ``lat`` coordinates
        and no data variables yet.
    """
    time = pd.date_range(start, periods=days * 24, freq="h")
    ds = xr.Dataset(coords={"time": time, "y": Y, "x": X})
    ds = ds.assign_coords(lon=ds.coords["x"], lat=ds.coords["y"])
    ds.attrs.update({
        SCHEMA_VERSION_ATTR: CUTOUT_SCHEMA_VERSION,
        "module": "era5",
        "prepared_features": [],
        "dx": DX,
        "dy": DY,
        "dt": "h",
    })
    return ds


def add_height(ds: xr.Dataset) -> xr.Dataset:
    """
    Add a static ground height field, as ERA5's ``height`` feature.

    The ground rises gently from 50 m in the south-west corner to 250 m in the
    north-east corner. Height does not change with time.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset from `make_grid`.

    Returns
    -------
    xarray.Dataset
        The same dataset with a ``height`` variable in metres.
    """
    height = 50 + 50 * ds["x"] + 100 * (ds["y"] - 50)
    ds["height"] = height.transpose("y", "x").assign_attrs(
        units="m", long_name="Height", module="era5", feature="height"
    )
    ds.attrs["prepared_features"] = [*ds.attrs["prepared_features"], "height"]
    return ds


def add_wind(ds: xr.Dataset, seed: int = 0) -> xr.Dataset:
    """
    Add ERA5-like wind variables: speed, direction, roughness and shear.

    The 100 m wind speed changes slowly from hour to hour (each hour is mostly
    the previous hour plus a small random change), as real wind does. The
    random numbers come from ``seed``, so the same seed always gives the same
    wind.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset from `make_grid`.
    seed : int, default 0
        Seed of the random number generator.

    Returns
    -------
    xarray.Dataset
        The same dataset with ``wnd100m``, ``wnd_azimuth``, ``roughness`` and
        ``wnd_shear_exp``.
    """
    rng = np.random.default_rng(seed)
    hours = np.arange(ds.sizes["time"])
    # A map of zeros; adding it spreads a value over every grid cell.
    every_cell = 0 * ds["y"] + 0 * ds["x"]

    # Wind speed at 100 m in m/s: each hour keeps 95% of the previous hour's
    # difference from the mean of 7 m/s and adds a small random change.
    speed = np.empty(len(hours))
    speed[0] = 7.0
    for t in hours[1:]:
        speed[t] = 7.0 + 0.95 * (speed[t - 1] - 7.0) + rng.normal(0.0, 1.0)
    speed = np.clip(speed, 0.0, None)
    speed_series = xr.DataArray(speed, coords={"time": ds["time"]})
    # Windier in the west than in the east (10% more at x=0, 10% less at x=2).
    local_factor = 1.1 - 0.1 * ds["x"] + every_cell
    ds["wnd100m"] = (speed_series * local_factor).transpose("time", "y", "x")
    ds["wnd100m"].attrs.update(units="m s**-1", long_name="100 metre wind speed")

    # Direction the wind comes from, in radians (0 north, pi/2 east, pi south,
    # 3pi/2 west): mostly from the west, swinging slowly over three days.
    azimuth = 1.5 * np.pi + 0.5 * np.sin(2 * np.pi * hours / 72)
    azimuth_series = xr.DataArray(azimuth, coords={"time": ds["time"]})
    ds["wnd_azimuth"] = (azimuth_series + every_cell).transpose("time", "y", "x")
    ds["wnd_azimuth"].attrs.update(units="rad", long_name="100 metre wind azimuth")

    # Surface roughness in metres: open farmland in the west (0.03 m) to more
    # trees and buildings in the east (0.23 m).
    ds["roughness"] = (0.03 + 0.1 * ds["x"] + every_cell).transpose("y", "x")
    ds["roughness"].attrs.update(units="m", long_name="Forecast surface roughness")

    # Wind shear exponent, computed from the roughness so that the logarithmic
    # and the power law agree between 10 m and 100 m.
    z0 = ds["roughness"]
    ds["wnd_shear_exp"] = np.log(np.log(100 / z0) / np.log(10 / z0)) / np.log(10)
    ds["wnd_shear_exp"].attrs.update(units="", long_name="wind shear exponent")

    for name in ["wnd100m", "wnd_azimuth", "roughness", "wnd_shear_exp"]:
        ds[name].attrs.update(module="era5", feature="wind")
    ds.attrs["prepared_features"] = [*ds.attrs["prepared_features"], "wind"]
    return ds


def add_temperature(ds: xr.Dataset) -> xr.Dataset:
    """
    Add ERA5-like air, soil and dewpoint temperatures in Kelvin.

    The air is 5 °C on average at sea level, 6.5 K colder per km of height,
    and follows a day and night cycle: coldest at 03:00, warmest at 15:00.
    The deep soil does not feel the day and night cycle. The dewpoint is
    always below the air temperature.

    Call ``add_height`` first, because the temperature depends on the height.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset from ``make_grid`` with ``height`` already added.

    Returns
    -------
    xr.Dataset
        The same dataset with ``temperature``, ``soil temperature`` and
        ``dewpoint temperature`` added.
    """
    hour_of_day = ds["time"].dt.hour
    # +1 at 15:00, -1 at 03:00, and 0 on average over a whole day.
    day_cycle = np.cos(2 * np.pi * (hour_of_day - 15) / 24)
    # Air gets colder by 6.5 K for every 1000 m of height.
    mean_air = 273.15 + 5.0 - 0.0065 * ds["height"]

    ds["temperature"] = (mean_air + 4.0 * day_cycle).transpose("time", "y", "x")
    ds["temperature"].attrs.update(units="K", long_name="2 metre temperature")

    every_hour = 0 * day_cycle
    soil = 273.15 + 10.0 - 0.0065 * ds["height"] + every_hour
    ds["soil temperature"] = soil.transpose("time", "y", "x")
    ds["soil temperature"].attrs.update(units="K", long_name="Soil temperature level 4")

    # The gap between air and dewpoint is 1 K at night and 5 K in the afternoon.
    gap = 3.0 + 2.0 * day_cycle
    dewpoint = ds["temperature"] - gap
    ds["dewpoint temperature"] = dewpoint.transpose("time", "y", "x")
    ds["dewpoint temperature"].attrs.update(
        units="K", long_name="2 metre dewpoint temperature"
    )

    for name in ["temperature", "soil temperature", "dewpoint temperature"]:
        ds[name].attrs.update(module="era5", feature="temperature")
    ds.attrs["prepared_features"] = [*ds.attrs["prepared_features"], "temperature"]
    return ds


def add_sun_position(ds: xr.Dataset, middle_of_step: pd.Timedelta) -> xr.Dataset:
    """
    Add the sun's height and direction in the sky, computed by atlite.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset from ``make_grid``.
    middle_of_step : pd.Timedelta
        Time from each label back to the middle of its step: minus 30
        minutes for hourly data.

    Returns
    -------
    xr.Dataset
        The same dataset with ``solar_altitude`` and ``solar_azimuth`` set.
    """
    # atlite warns that this way of computing the sun position will change;
    # that does not matter here.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        sun = SolarPosition(ds, time_shift=middle_of_step).compute()
    ds["solar_altitude"] = sun["altitude"].transpose("time", "y", "x")
    ds["solar_altitude"].attrs.update(
        units="rad", long_name="Solar altitude", module="era5", feature="influx"
    )
    ds["solar_azimuth"] = sun["azimuth"].transpose("time", "y", "x")
    ds["solar_azimuth"].attrs.update(
        units="rad", long_name="Solar azimuth", module="era5", feature="influx"
    )
    return ds


def add_sunlight(ds: xr.Dataset) -> xr.Dataset:
    """
    Add ERA5-like sunlight variables, in W/m².

    The sun position comes from atlite itself. The sunlight at the top of the
    atmosphere follows from the sun's height in the sky, and is zero at night.
    Clouds and air let 60 % of it reach the ground: 70 % of that comes
    straight from the sun (direct) and 30 % from the whole sky (diffuse).

    Parameters
    ----------
    ds : xr.Dataset
        Dataset from ``make_grid``.

    Returns
    -------
    xr.Dataset
        The same dataset with ``influx_toa``, ``influx_direct``,
        ``influx_diffuse``, ``albedo``, ``solar_altitude`` and
        ``solar_azimuth`` added.
    """
    # Like ERA5, each value is the mean of the hour before its label, so the
    # sun position is taken in the middle of that hour.
    ds = add_sun_position(ds, middle_of_step=-pd.Timedelta("30min"))

    # The higher the sun, the more sunlight. Below the horizon: none.
    sun_up = ds["solar_altitude"].clip(min=0)
    ds["influx_toa"] = SOLAR_CONSTANT * np.sin(sun_up)
    ds["influx_toa"].attrs.update(
        units="W m**-2", long_name="TOA incident solar radiation"
    )
    # Clouds and air let 60 % through: 70 % of it direct, 30 % diffuse.
    ground = 0.6 * ds["influx_toa"]
    ds["influx_direct"] = 0.7 * ground
    ds["influx_direct"].attrs.update(
        units="W m**-2", long_name="Total sky direct solar radiation at surface"
    )
    ds["influx_diffuse"] = 0.3 * ground
    ds["influx_diffuse"].attrs.update(
        units="W m**-2", long_name="Surface diffuse solar radiation downwards"
    )
    # The ground reflects 20 % of the sunlight back up.
    ds["albedo"] = xr.full_like(ds["influx_toa"], 0.2)
    ds["albedo"].attrs.update(units="(0 - 1)", long_name="Albedo")

    for name in ["influx_toa", "influx_direct", "influx_diffuse", "albedo"]:
        ds[name].attrs.update(module="era5", feature="influx")
    ds.attrs["prepared_features"] = [*ds.attrs["prepared_features"], "influx"]
    return ds


def add_runoff(ds: xr.Dataset) -> xr.Dataset:
    """
    Add ERA5-like runoff: the depth of water that flows off the land, in m.

    Like ERA5, each value is the water collected during the hour before its
    label. A little water flows off all the time (0.1 mm per hour), and a
    storm on the third day adds 1 mm per hour for 12 hours.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset from ``make_grid``.

    Returns
    -------
    xr.Dataset
        The same dataset with ``runoff`` added.
    """
    hours = np.arange(ds.sizes["time"])
    # A map of zeros; adding it spreads a value over every grid cell.
    every_cell = 0 * ds["y"] + 0 * ds["x"]

    depth = np.full(len(hours), 0.0001)
    storm = (hours >= 48) & (hours < 60)
    depth[storm] += 0.001
    depth_series = xr.DataArray(depth, coords={"time": ds["time"]})

    ds["runoff"] = (depth_series + every_cell).transpose("time", "y", "x")
    ds["runoff"].attrs.update(
        units="m", long_name="Runoff", module="era5", feature="runoff"
    )
    ds.attrs["prepared_features"] = [*ds.attrs["prepared_features"], "runoff"]
    return ds


def change_step(ds: xr.Dataset, step: str) -> xr.Dataset:
    """
    Turn an hourly dataset into a coarser one, such as three-hourly.

    Each new step covers whole hours and is labelled at its end, like ERA5.
    Runoff is summed over the hours of a step; everything else is averaged.
    The sun position is computed again for the middle of each new step,
    because angles cannot be averaged across a full turn.

    Parameters
    ----------
    ds : xr.Dataset
        Hourly dataset with all features added.
    step : str
        The new step, a whole number of hours such as ``"3h"``.

    Returns
    -------
    xr.Dataset
        A new dataset with the coarser step.
    """
    hours_per_step = pd.Timedelta(step) // pd.Timedelta("1h")
    # The hour labelled 00:00 belongs to the day before, so the first step
    # starts with the hour labelled 01:00; hours left over at the end are
    # dropped.
    hours = ds.isel(time=slice(1, None))
    groups = hours.coarsen(
        time=hours_per_step, boundary="trim", coord_func={"time": "max"}
    )
    new = groups.mean(keep_attrs=True)
    new["runoff"] = groups.sum(keep_attrs=True)["runoff"]
    new = new.transpose("time", "y", "x")

    # atlite keeps a sun position that is already there, so drop it first.
    new = new.drop_vars(["solar_altitude", "solar_azimuth"])
    new = add_sun_position(new, middle_of_step=-pd.Timedelta(step) / 2)
    new.attrs["dt"] = step
    return new


def make_synthetic_cutout(
    path: str | Path, time: slice, step: str = "1h", seed: int = 0
) -> Cutout:
    """
    Make a small synthetic cutout with every ERA5 feature, without downloads.

    Parameters
    ----------
    path : str or Path
        Name of the cutout file. The cutout stays in memory; nothing is
        written.
    time : slice
        First and last day, such as ``slice("2013-01-01", "2013-01-07")``.
    step : str, default "1h"
        Time step. Coarser steps are derived from the hourly data.
    seed : int, default 0
        Seed for the random wind; the same seed gives the same cutout.

    Returns
    -------
    atlite.Cutout
        The synthetic cutout.
    """
    first_day = pd.Timestamp(time.start)
    days = (pd.Timestamp(time.stop) - first_day).days + 1
    ds = make_grid(start=str(first_day.date()), days=days)
    ds = add_height(ds)
    ds = add_wind(ds, seed=seed)
    ds = add_temperature(ds)
    ds = add_sunlight(ds)
    ds = add_runoff(ds)
    if step != "1h":
        ds = change_step(ds, step)
    return Cutout(path, data=ds)


def make_synthetic_basins() -> gpd.GeoDataFrame:
    """
    Make HydroBASINS-like river basins that fit the synthetic cutout.

    River 1 is a chain of three basins: 10 flows into 11, 11 into 12, and 12
    into the sea. Basin 10 lies half outside the cutout. River 2 is a single
    basin, 20, next to basin 12 but not connected to it.

    ``DIST_MAIN`` is the distance in km along the river to the sea. With the
    default flow speed of 1 m/s (3.6 km/h), water from basin 11 needs 10 hours
    to reach the outlet of basin 12, and water from basin 10 needs 20 hours.

    Returns
    -------
    gpd.GeoDataFrame
        One row per basin with ``HYBAS_ID``, ``NEXT_DOWN``, ``DIST_MAIN`` and
        ``geometry``, in EPSG:4326.
    """
    # The cutout's cells reach from x = -0.125 to 2.125 and y = 49.875 to
    # 51.125, so these boxes follow cell edges.
    rows = [
        # River 1: 10 -> 11 -> 12 -> sea (NEXT_DOWN = 0 means the sea)
        {
            "HYBAS_ID": 10,
            "NEXT_DOWN": 11,
            "DIST_MAIN": 72.0,
            "geometry": box(-0.625, 49.875, 0.375, 50.625),
        },
        {
            "HYBAS_ID": 11,
            "NEXT_DOWN": 12,
            "DIST_MAIN": 36.0,
            "geometry": box(0.375, 49.875, 1.125, 50.625),
        },
        {
            "HYBAS_ID": 12,
            "NEXT_DOWN": 0,
            "DIST_MAIN": 0.0,
            "geometry": box(1.125, 49.875, 2.125, 50.625),
        },
        # River 2: 20 -> sea
        {
            "HYBAS_ID": 20,
            "NEXT_DOWN": 0,
            "DIST_MAIN": 0.0,
            "geometry": box(1.125, 50.625, 2.125, 51.125),
        },
    ]
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")
