# SPDX-FileCopyrightText: Contributors to atlite <https://github.com/pypsa/atlite>
#
# SPDX-License-Identifier: MIT

"""Tests for the synthetic cutout used in offline tests."""

import socket

import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import box
from synthetic import (
    add_height,
    add_runoff,
    add_sunlight,
    add_temperature,
    add_wind,
    make_grid,
    make_synthetic_basins,
    make_synthetic_cutout,
)

from atlite import Cutout


def test_grid_shape():
    ds = make_grid(days=2)
    assert ds.sizes == {"time": 48, "y": 5, "x": 9}


def test_grid_is_accepted_by_atlite(tmp_path):
    cutout = Cutout(tmp_path / "grid.nc", data=make_grid())
    assert cutout.shape == (5, 9)
    assert cutout.dx == 0.25
    assert cutout.dy == 0.25
    assert len(cutout.coords["time"]) == 7 * 24


def test_height(tmp_path):
    ds = add_height(make_grid())
    height = ds["height"]
    assert height.dims == ("y", "x")
    assert height.attrs["units"] == "m"
    assert float(height.min()) == 50.0
    assert float(height.max()) == 250.0

    cutout = Cutout(tmp_path / "height.nc", data=ds)
    assert ("era5", "height") in cutout.prepared_features.index


def test_wind_variables():
    ds = add_wind(make_grid())
    assert ds["wnd100m"].dims == ("time", "y", "x")
    assert ds["wnd_azimuth"].dims == ("time", "y", "x")
    assert ds["roughness"].dims == ("y", "x")
    assert ds["wnd_shear_exp"].dims == ("y", "x")

    assert float(ds["wnd100m"].min()) >= 0
    assert float(ds["wnd_azimuth"].min()) >= 0
    assert float(ds["wnd_azimuth"].max()) < 2 * np.pi

    # Wind changes slowly: each hour is strongly linked to the hour before.
    speed = ds["wnd100m"].isel(y=0, x=0).to_numpy()
    assert np.corrcoef(speed[:-1], speed[1:])[0, 1] > 0.8


def test_wind_same_seed_gives_same_wind():
    first = add_wind(make_grid(), seed=0)["wnd100m"]
    again = add_wind(make_grid(), seed=0)["wnd100m"]
    other = add_wind(make_grid(), seed=1)["wnd100m"]
    xr.testing.assert_equal(first, again)
    assert not first.equals(other)


def test_wind_conversion(tmp_path):
    cutout = Cutout(tmp_path / "wind.nc", data=add_wind(add_height(make_grid())))

    hourly = cutout.wind(turbine="Vestas_V112_3MW", aggregate_time=None)
    assert isinstance(hourly, xr.DataArray)
    assert hourly.dims == ("time", "y", "x")
    assert float(hourly.min()) >= 0
    assert float(hourly.max()) <= 1

    log_law = cutout.wind(turbine="Vestas_V112_3MW", aggregate_time="mean")
    power_law = cutout.wind(
        turbine="Vestas_V112_3MW", aggregate_time="mean", interpolation_method="power"
    )
    assert isinstance(log_law, xr.DataArray)
    assert isinstance(power_law, xr.DataArray)
    np.testing.assert_allclose(log_law, power_law, rtol=0.05)


def test_temperature_variables():
    ds = add_temperature(add_height(make_grid()))
    names = ["temperature", "soil temperature", "dewpoint temperature"]
    for name in names:
        assert ds[name].dims == ("time", "y", "x")
        assert ds[name].attrs["units"] == "K"
    air = ds["temperature"]
    # The first day starts at 00:00, so position 3 is 03:00 and 15 is 15:00.
    first_day = air.isel(y=0, x=0, time=slice(0, 24)).to_numpy()
    assert np.argmin(first_day) == 3
    assert np.argmax(first_day) == 15
    # Higher ground is colder.
    assert float(air.isel(time=0, y=0, x=0)) > float(air.isel(time=0, y=-1, x=-1))
    # The deep soil does not change during the day.
    soil = ds["soil temperature"]
    assert bool((soil == soil.isel(time=0)).all())
    # The dewpoint is always below the air temperature.
    assert bool((ds["dewpoint temperature"] < air).all())


def test_heat_demand(tmp_path):
    ds = add_temperature(add_height(make_grid()))
    cutout = Cutout(tmp_path / "temperature.nc", data=ds)
    demand = cutout.heat_demand(threshold=15.0, aggregate_time=None)
    assert isinstance(demand, xr.DataArray)
    assert demand.sizes["time"] == 7
    # The daily mean air temperature is 5 °C minus 6.5 K per km of height,
    # so the heat demand is 15 - that, the same on every day.
    expected = 15.0 - (5.0 - 0.0065 * ds["height"])
    for day in range(7):
        np.testing.assert_allclose(demand.isel(time=day), expected)


def test_sunlight_variables():
    ds = add_sunlight(make_grid())
    toa = ds["influx_toa"]
    assert toa.dims == ("time", "y", "x")
    assert toa.attrs["units"] == "W m**-2"
    # No sunlight at night, and never more than the solar constant.
    night = ds["solar_altitude"] <= 0
    assert float(toa.where(night).max()) == 0
    assert float(toa.max()) <= 1361
    # Some sunlight in the middle of the day.
    assert float(toa.max()) > 0
    # 60 % of the sunlight at the top reaches the ground.
    ground = ds["influx_direct"] + ds["influx_diffuse"]
    np.testing.assert_allclose(ground, 0.6 * toa)


def test_pv_conversion(tmp_path):
    ds = add_sunlight(add_temperature(add_height(make_grid())))
    cutout = Cutout(tmp_path / "pv.nc", data=ds)
    pv = cutout.pv(
        panel="CSi", orientation={"slope": 30.0, "azimuth": 180.0}, aggregate_time=None
    )
    assert isinstance(pv, xr.DataArray)
    assert pv.dims == ("time", "y", "x")
    assert float(pv.min()) >= 0
    assert float(pv.max()) <= 1
    # Solar panels make nothing at night and something during the day.
    night = ds["influx_toa"] == 0
    assert float(pv.where(night).max()) == 0
    assert float(pv.max()) > 0


def test_runoff_variable():
    ds = add_runoff(make_grid())
    runoff = ds["runoff"]
    assert runoff.dims == ("time", "y", "x")
    assert runoff.attrs["units"] == "m"
    # There is never a negative amount of water.
    assert float(runoff.min()) >= 0
    # The storm on the third day gives the most runoff.
    hourly = runoff.isel(y=0, x=0)
    assert float(hourly.isel(time=50)) > float(hourly.isel(time=10))


def test_runoff_conversion(tmp_path):
    cutout = Cutout(tmp_path / "runoff.nc", data=add_runoff(make_grid()))
    total = cutout.runoff(weight_with_height=False, aggregate_time="sum")
    assert isinstance(total, xr.DataArray)
    assert total.dims == ("y", "x")
    # 0.1 mm for each of the 168 hours, plus 1 mm for each of the 12 storm hours.
    expected = 168 * 0.0001 + 12 * 0.001
    np.testing.assert_allclose(total, expected)


WEEK = slice("2013-01-01", "2013-01-07")


def test_make_synthetic_cutout(tmp_path):
    cutout = make_synthetic_cutout(tmp_path / "hourly.nc", time=WEEK)
    assert isinstance(cutout, Cutout)
    assert len(cutout.coords["time"]) == 7 * 24
    features = set(cutout.prepared_features.index.get_level_values("feature"))
    assert features == {"height", "wind", "temperature", "influx", "runoff"}


def test_three_hourly_from_hourly(synthetic_cutout, synthetic_cutout_3h):
    hourly = synthetic_cutout.data
    coarse = synthetic_cutout_3h.data
    # Steps are labelled at their end: 03:00, 06:00, ... The hour labelled
    # 00:00 on the first day and the last two hours do not fill a whole step.
    assert coarse.sizes["time"] == (7 * 24 - 3) // 3
    assert coarse["time"][0] == pd.Timestamp("2013-01-01 03:00")
    assert coarse.attrs["dt"] == "3h"

    # The step labelled 12:00 holds the hours labelled 10:00, 11:00 and 12:00:
    # runoff is their sum, sunlight their mean.
    noon = coarse.sel(time="2013-01-01 12:00")
    hours = hourly.sel(time=slice("2013-01-01 10:00", "2013-01-01 12:00"))
    np.testing.assert_allclose(noon["runoff"], hours["runoff"].sum("time"))
    np.testing.assert_allclose(noon["influx_toa"], hours["influx_toa"].mean("time"))

    # No water is lost or added: the totals over the same hours are equal.
    covered = hourly["runoff"].isel(time=slice(1, 1 + 3 * coarse.sizes["time"]))
    np.testing.assert_allclose(coarse["runoff"].sum("time"), covered.sum("time"))


def test_three_hourly_conversions(synthetic_cutout_3h):
    cutout = synthetic_cutout_3h
    pv = cutout.pv(
        panel="CSi", orientation={"slope": 30.0, "azimuth": 180.0}, aggregate_time=None
    )
    assert isinstance(pv, xr.DataArray)
    night = cutout.data["influx_toa"] == 0
    assert float(pv.where(night).max()) == 0
    assert float(pv.max()) > 0
    demand = cutout.heat_demand(aggregate_time=None)
    assert isinstance(demand, xr.DataArray)
    assert demand.sizes["time"] == 7


def test_basins_table():
    basins = make_synthetic_basins().set_index("HYBAS_ID")

    assert set(basins.index) == {10, 11, 12, 20}
    # River 1 is the chain 10 -> 11 -> 12 -> sea; river 2 is basin 20 alone.
    assert basins["NEXT_DOWN"].to_dict() == {10: 11, 11: 12, 12: 0, 20: 0}
    # Further upstream means further from the sea.
    dist = basins["DIST_MAIN"]
    assert dist[10] > dist[11] > dist[12] == 0

    # Basin 10 lies half outside the cutout.
    cutout_area = box(-0.125, 49.875, 2.125, 51.125)
    basin_10 = basins.geometry[10]
    assert basin_10.intersection(cutout_area).area == 0.5 * basin_10.area


def test_hydro_inflow(synthetic_cutout, synthetic_basins):
    cutout = synthetic_cutout
    basins = synthetic_basins
    # Two plants close together, but on different rivers.
    plants = pd.DataFrame(
        {"lon": [1.6, 1.6], "lat": [50.4, 50.9]},
        index=pd.Index(["river_1", "river_2"], name="plant"),
    )

    inflow = cutout.hydro(plants, basins, aggregate_time=None)

    assert inflow.dims == ("plant", "time")
    assert inflow.sizes["time"] == 168

    # Basin areas in m2 (equal-area projection, as atlite uses).
    area = basins.set_index("HYBAS_ID").to_crs({"proj": "cea"}).area
    calm = 0.0001  # m of runoff per hour without the storm
    storm = 0.001  # extra m per hour during the storm (hours 48 to 59)
    river_1 = inflow.sel(plant="river_1").values
    river_2 = inflow.sel(plant="river_2").values
    river_1_area = area[10] + area[11] + area[12]

    # Calm hour: inflow = water depth x area of all basins upstream, in m3.
    # Basin 10 counts with its whole area, although half of it is outside.
    np.testing.assert_allclose(river_1[10], river_1_area * calm)
    np.testing.assert_allclose(river_2[10], area[20] * calm)

    # The storm reaches plant 1 in three waves: from basin 12 at once,
    # from basin 11 after 10 hours, from basin 10 after 20 hours.
    np.testing.assert_allclose(river_1[50], river_1_area * calm + area[12] * storm)
    np.testing.assert_allclose(river_1[63], river_1_area * calm + area[11] * storm)
    np.testing.assert_allclose(river_1[70], river_1_area * calm + area[10] * storm)
    # Plant 2 sees only its own basin's storm, with no delay.
    np.testing.assert_allclose(river_2[50], area[20] * (calm + storm))
    np.testing.assert_allclose(river_2[63], area[20] * calm)

    # No water lost or added: the week's inflow is all the runoff upstream.
    week_depth = 168 * calm + 12 * storm
    np.testing.assert_allclose(river_1.sum(), river_1_area * week_depth)


def test_same_inputs_give_same_cutout(tmp_path):
    first = make_synthetic_cutout(tmp_path / "first.nc", time=WEEK).data
    again = make_synthetic_cutout(tmp_path / "again.nc", time=WEEK).data
    other = make_synthetic_cutout(tmp_path / "other.nc", time=WEEK, seed=1).data

    # Same inputs give exactly the same data, so test results never change.
    xr.testing.assert_identical(first, again)
    # The seed changes only the random part: the wind.
    assert not first["wnd100m"].equals(other["wnd100m"])
    xr.testing.assert_identical(first["influx_toa"], other["influx_toa"])


def test_works_without_internet(
    monkeypatch, tmp_path, synthetic_cutout, synthetic_basins
):
    def no_internet(*args, **kwargs):
        raise OSError("This test must not use the internet.")

    # Any attempt to open a network connection now fails.
    monkeypatch.setattr(socket.socket, "connect", no_internet)

    # Building a cutout needs no internet, and nor do the five conversions
    # on the shared fixtures.
    make_synthetic_cutout(tmp_path / "offline.nc", time=WEEK)
    cutout = synthetic_cutout
    plants = pd.DataFrame(
        {"lon": [1.6], "lat": [50.4]}, index=pd.Index(["river_1"], name="plant")
    )
    results = [
        cutout.wind(turbine="Vestas_V112_3MW", aggregate_time=None),
        cutout.pv(
            panel="CSi",
            orientation={"slope": 30.0, "azimuth": 180.0},
            aggregate_time=None,
        ),
        cutout.runoff(weight_with_height=False, aggregate_time=None),
        cutout.heat_demand(aggregate_time=None),
        cutout.hydro(plants, synthetic_basins, aggregate_time=None),
    ]
    for result in results:
        assert isinstance(result, xr.DataArray)
        assert bool(np.isfinite(result).all())
