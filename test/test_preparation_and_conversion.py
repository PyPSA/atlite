#!/usr/bin/env python3

# SPDX-FileCopyrightText: Contributors to atlite <https://github.com/pypsa/atlite>
#
# SPDX-License-Identifier: MIT
"""
Created on Mon May 11 11:15:41 2020.

@author: fabian
"""

import base64
import os
import sys
from datetime import date
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import urllib3
import xarray as xr
from dateutil.relativedelta import relativedelta
from obstore.store import MemoryStore
from shapely.geometry import LineString as Line
from shapely.geometry import Point
from zarr.storage import ObjectStore

import atlite
from atlite import Cutout
from atlite.datasets import cds_helper, era5_edh, glofas
from atlite.datasets.cds_helper import _area, download_cds, sanitize_chunks
from atlite.datasets.era5_edh import (
    _EDH_URL,
    _get_edh_auth_header,
    download_edh,
    get_data,
)

urllib3.disable_warnings()

# %% Predefine tests for cutout

TIME = "2013-01-01"
BOUNDS = (-4, 56, 1.5, 62)
SARAH_DIR = os.getenv("SARAH_DIR", "/home/vres/climate-data/sarah_v2")
GEBCO_PATH = os.getenv("GEBCO_PATH", "/home/vres/climate-data/GEBCO_2014_2D.nc")


def all_notnull_test(cutout):
    """Test if no nan's in the prepared data occur."""
    assert cutout.data.notnull().all()


def prepared_features_test(cutout):
    """Verify that prepared features contain all variables in cutout.data."""
    assert set(cutout.prepared_features) == set(cutout.data)


def merge_test(cutout, other, target_modules):
    merge = cutout.merge(other, compat="override")
    assert set(merge.module) == set(target_modules)


def wrong_recreation(cutout):
    with pytest.warns(UserWarning):
        Cutout(path=cutout.path, module="somethingelse")


def capacities_test(cutout):
    capacities = cutout.grid[["x", "y"]]
    # distort grid to not match the grid that well
    capacities["x"] += 0.01
    capacities["y"] += 0.01

    # set capacity to x coordinate
    capacities["capacity"] = capacities["x"]

    capacity_cutout = cutout.layout_from_capacity_list(capacities, col="capacity")

    # coordinates should be mapped back to the cell without distortion
    assert (capacity_cutout[:, 0] == capacities["x"][0]).all()
    # sum should match
    assert capacity_cutout.sum() == capacities["x"].sum()


def pv_test(cutout, time=TIME, skip_optimal_sum_test=False):
    """
    Test the atlite.Cutout.pv function with different settings.

    Compare optimal orientation with flat orientation.
    """
    orientation = {"slope": 0.0, "azimuth": 0.0}
    cap_factor = cutout.pv(atlite.resource.solarpanels.CdTe, orientation)

    assert cap_factor.notnull().all()
    assert cap_factor.sum() > 0

    production = cutout.pv(
        atlite.resource.solarpanels.CdTe, orientation, layout=cap_factor
    )

    assert production.notnull().all()
    assert production.sel(time=time + " 00:00") == 0

    cells = cutout.grid
    cells = cells.assign(regions=["lower"] * 200 + ["upper"] * (len(cells) - 200))
    shapes = cells.dissolve("regions")
    production, capacity = cutout.pv(
        atlite.resource.solarpanels.CdTe,
        orientation,
        layout=cap_factor,
        shapes=shapes,
        return_capacity=True,
    )
    cap_per_region = (
        cells
        .assign(cap_factor=cap_factor.stack(spatial=["y", "x"]).values)
        .groupby("regions")
        .cap_factor.sum()
    )

    assert all(cap_per_region.round(3) == capacity.round(3))

    # Now compare with optimal orienation
    cap_factor_opt = cutout.pv(atlite.resource.solarpanels.CdTe, "latitude_optimal")

    if not skip_optimal_sum_test:
        assert cap_factor_opt.sum() > cap_factor.sum()

    production_opt = cutout.pv(
        atlite.resource.solarpanels.CdTe, "latitude_optimal", layout=cap_factor_opt
    )

    assert production_opt.sel(time=time + " 00:00") == 0

    if not skip_optimal_sum_test:
        assert production_opt.sum() > production.sum()

    # now use the non simple trigon model
    production_other = cutout.pv(
        atlite.resource.solarpanels.CdTe,
        "latitude_optimal",
        layout=cap_factor_opt,
        trigon_model="other",
    )

    assert production_other.sel(time=time + " 00:00") == 0
    # should be roughly the same
    assert (production_other.sum() / production_opt.sum()).round(0) == 1

    # now another solarpanel with bofinger model
    production_other = cutout.pv(
        atlite.resource.solarpanels.KANEKA,
        "latitude_optimal",
        layout=cap_factor_opt,
    )

    assert production_other.sel(time=time + " 00:00") == 0
    # should be roughly the same
    assert (production_other.sum() / production_opt.sum()).round(0) == 1


def pv_tracking_test(cutout):
    """
    Test the atlite.Cutout.pv function with different tracking settings and
    compare results.
    """
    orientation = {"slope": 0.0, "azimuth": 180.0}
    # tracking = None is the default option
    cap_factor = cutout.pv(
        atlite.resource.solarpanels.CSi,
        orientation,
        capacity_factor=True,
    )
    cap_factor_tracking_0axis = cutout.pv(
        atlite.resource.solarpanels.CSi,
        orientation,
        tracking=None,
        capacity_factor=True,
    )

    assert cap_factor_tracking_0axis.notnull().all()
    assert cap_factor_tracking_0axis.sum() > 0
    assert cap_factor.mean() == cap_factor_tracking_0axis.mean()

    # calculate with tracking = 'horizontal', 'tilted_horizontal', 'vertical' and 'dual', and compare tracking option results
    cap_factor_tracking_1axis_h = cutout.pv(
        atlite.resource.solarpanels.CSi,
        orientation,
        tracking="horizontal",
        capacity_factor=True,
    )

    cap_factor_tracking_1axis_th = cutout.pv(
        atlite.resource.solarpanels.CSi,
        orientation,
        tracking="tilted_horizontal",
        capacity_factor=True,
    )

    cap_factor_tracking_1axis_v = cutout.pv(
        atlite.resource.solarpanels.CSi,
        orientation,
        tracking="vertical",
        capacity_factor=True,
    )

    cap_factor_tracking_2axis = cutout.pv(
        atlite.resource.solarpanels.CSi,
        orientation,
        tracking="dual",
        capacity_factor=True,
    )

    assert cap_factor_tracking_1axis_v.notnull().all()
    assert cap_factor_tracking_1axis_v.sum() > 0
    assert cap_factor_tracking_1axis_v.mean() >= cap_factor_tracking_0axis.mean()

    assert cap_factor_tracking_1axis_h.notnull().all()
    assert cap_factor_tracking_1axis_h.sum() > 0
    assert cap_factor_tracking_1axis_h.mean() >= cap_factor_tracking_0axis.mean()

    assert cap_factor_tracking_1axis_th.notnull().all()
    assert cap_factor_tracking_1axis_th.sum() > 0
    assert cap_factor_tracking_1axis_th.mean() >= cap_factor_tracking_0axis.mean()

    assert cap_factor_tracking_2axis.notnull().all()
    assert cap_factor_tracking_2axis.sum() > 0
    assert cap_factor_tracking_2axis.mean() >= cap_factor_tracking_1axis_v.mean()
    assert cap_factor_tracking_2axis.mean() >= cap_factor_tracking_1axis_h.mean()
    assert cap_factor_tracking_2axis.mean() >= cap_factor_tracking_1axis_th.mean()


def csp_test(cutout):
    """
    Test the atlite.Cutout.csp function with different for different settings
    and technologies.
    """
    # Test technology = "solar tower"
    st = cutout.csp(atlite.cspinstallations.SAM_solar_tower, capacity_factor=True)

    assert st.notnull().all()
    assert (st >= 0).all()
    assert (st <= 1).all()

    # Efficiencies <= 1 should lead to the conversion to always be less than perfect
    st = cutout.csp(atlite.cspinstallations.SAM_solar_tower)
    ll = cutout.csp(atlite.cspinstallations.lossless_installation)
    assert (st <= ll).all()

    # Test technology = "parabolic trough"
    pt = cutout.csp(atlite.cspinstallations.SAM_parabolic_trough, capacity_factor=True)

    assert pt.notnull().all()
    assert (pt >= 0).all()
    assert (pt <= 1).all()

    # Efficiencies <= 1 should lead to the conversion to always be less than perfect
    pt = cutout.csp(atlite.cspinstallations.SAM_parabolic_trough)
    ll = cutout.csp(atlite.cspinstallations.lossless_installation)
    assert (pt <= ll).all()


def solar_thermal_test(cutout):
    """Test the atlite.Cutout.solar_thermal function with different settings."""
    cap_factor = cutout.solar_thermal()
    assert cap_factor.notnull().all()
    assert cap_factor.sum() > 0


def heat_demand_test(cutout):
    """Test the atlite.Cutout.heat_demand function with different settings."""
    demand = cutout.heat_demand()
    assert demand.notnull().all()
    assert demand.sum() > 0


def soil_temperature_test(cutout):
    """Test the atlite.Cutout.soil_temperature function with different settings."""
    demand = cutout.soil_temperature()
    assert demand.notnull().all()
    assert demand.sum() > 0


def dewpoint_temperature_test(cutout):
    """
    Test the atlite.Cutout.dewpoint_temperature function with different
    settings.
    """
    demand = cutout.dewpoint_temperature()
    assert demand.notnull().all()
    assert demand.sum() > 0


def wind_test(cutout):
    """
    Test the atlite.Cutout.wind function with two different layouts.

    The standard layout proportional to the capacity factors must have a
    lower production than a layout proportionally to the capacity layout
    squared.
    """
    cap_factor = cutout.wind(atlite.windturbines.Enercon_E101_3000kW)

    assert cap_factor.notnull().all()
    assert cap_factor.sum() > 0

    production = cutout.wind(atlite.windturbines.Enercon_E101_3000kW, layout=cap_factor)

    assert production.notnull().all()
    assert production.sum() > 0

    # Now create a better layout with same amount of installed power
    better_layout = (cap_factor**2) / (cap_factor**2).sum() * cap_factor.sum()
    better_production = cutout.wind(
        atlite.windturbines.Enercon_E101_3000kW, layout=better_layout
    )

    assert better_production.sum() > production.sum()

    # now use smooth wind power curve
    production = cutout.wind(
        atlite.windturbines.Enercon_E101_3000kW, layout=cap_factor, smooth=True
    )

    assert production.notnull().all()
    assert production.sum() > 0

    # test with different power law interpolation method
    production = cutout.wind(
        atlite.windturbines.Enercon_E101_3000kW,
        layout=cap_factor,
        interpolation_method="power",
    )


def runoff_test(cutout):
    """
    Test the atlite.Cutout.runoff function.

    First check if the total of all capacity factors is not null. Then
    compare the runoff at sites which belong to the lower (altitude)
    half of the map, with the runoff at higher sites. The runoff at the
    lower sites (mostly at sea level) should have a smaller capacity
    factor total and production.
    """
    cap_factor = cutout.runoff()
    assert cap_factor.notnull().all()
    assert cap_factor.sum() > 0

    height = cutout.data.height.load()
    q = np.quantile(height, 0.5)
    lower_area = height <= q
    higher_area = height > q
    assert cap_factor.where(lower_area).sum() < cap_factor.where(higher_area).sum()

    low_level_prod = cutout.runoff(layout=cap_factor.where(lower_area, 0))
    high_level_prod = cutout.runoff(layout=cap_factor.where(higher_area, 0))
    assert low_level_prod.sum() < high_level_prod.sum()


def hydro_test(cutout):
    """Test the atlite.Cutout.hydro function."""
    plants = pd.DataFrame(
        cutout.grid.loc[[0], ["x", "y"]].values, columns=["lon", "lat"]
    )
    basins = gpd.GeoDataFrame(
        {
            "geometry": [cutout.grid.geometry[0]],
            "HYBAS_ID": [0],
            "DIST_MAIN": 10,
            "NEXT_DOWN": None,
        },
        index=[0],
        crs=cutout.crs,
    )
    ds = cutout.hydro(plants, basins)
    assert ds.sel(plant=0).sum() > 0


def line_rating_test(cutout):
    shapes = [Line([Point(-3, 57), Point(0, 60)])]
    resistance = 0.06 * 1e-3
    i = cutout.line_rating(shapes, resistance)
    assert i.notnull().all().item()


def coefficient_of_performance_test(cutout):
    """Test the coefficient_of_performance function."""
    cap_factor = cutout.coefficient_of_performance(source="air")
    assert cap_factor.notnull().all()
    assert cap_factor.sum() > 0

    cap_factor = cutout.coefficient_of_performance(source="soil")
    assert cap_factor.notnull().all()
    assert cap_factor.sum() > 0


class TestERA5:
    @staticmethod
    def test_data_module_arguments_era5(cutout_era5):
        """
        All data variables should have an attribute to which module they
        belong.
        """
        for _v in cutout_era5.data:
            assert cutout_era5.data.attrs["module"] == "era5"

    @staticmethod
    def test_all_non_na_era5(cutout_era5):
        """Every cells should have data."""
        assert np.isfinite(cutout_era5.data).all()

    @staticmethod
    def test_all_non_na_era5_coarse(cutout_era5_coarse):
        """Every cells should have data."""
        assert np.isfinite(cutout_era5_coarse.data).all()

    @staticmethod
    @pytest.mark.skipif(
        os.name == "nt",
        reason="This test breaks on windows machine on CI due to unknown reasons.",
    )
    def test_all_non_na_era5_weird_resolution(cutout_era5_weird_resolution):
        """Every cells should have data."""
        assert np.isfinite(cutout_era5_weird_resolution.data).all()

    @staticmethod
    def test_dx_dy_preservation_era5(cutout_era5):
        """The coordinates should be the same after preparation."""
        assert np.allclose(np.diff(cutout_era5.data.x), 0.25)
        assert np.allclose(np.diff(cutout_era5.data.y), 0.25)

    @staticmethod
    def test_dx_dy_preservation_era5_coarse(cutout_era5_coarse):
        """The coordinates should be the same after preparation."""
        assert np.allclose(
            np.diff(cutout_era5_coarse.data.x), cutout_era5_coarse.data.attrs["dx"]
        )
        assert np.allclose(
            np.diff(cutout_era5_coarse.data.y), cutout_era5_coarse.data.attrs["dy"]
        )

    @staticmethod
    @pytest.mark.skipif(
        os.name == "nt",
        reason="This test breaks on windows machine on CI due to unknown reasons.",
    )
    def test_dx_dy_preservation_era5_weird_resolution(cutout_era5_weird_resolution):
        """The coordinates should be the same after preparation."""
        assert np.allclose(
            np.diff(cutout_era5_weird_resolution.data.x),
            cutout_era5_weird_resolution.data.attrs["dx"],
        )
        assert np.allclose(
            np.diff(cutout_era5_weird_resolution.data.y),
            cutout_era5_weird_resolution.data.attrs["dy"],
        )

    @staticmethod
    def test_compare_with_get_data_era5(cutout_era5, tmp_path):
        """
        The prepared data should be exactly the same as from the low level
        function.
        """
        # TODO Needs fix
        pass
        # influx = atlite.datasets.era5.get_data(cutout_era5, "influx", tmpdir=tmp_path)
        # assert_allclose(
        #     influx.influx_toa, cutout_era5.data.influx_toa, atol=1e-5, rtol=1e-5
        # )

    @staticmethod
    def test_prepared_features_era5(cutout_era5):
        return prepared_features_test(cutout_era5)

    @staticmethod
    @pytest.mark.skipif(
        sys.platform == "win32", reason="NetCDF update not working on windows"
    )
    @staticmethod
    def test_wrong_loading(cutout_era5):
        wrong_recreation(cutout_era5)

    @staticmethod
    def test_capacities(cutout_era5):
        return capacities_test(cutout_era5)

    @staticmethod
    def test_pv_era5(cutout_era5):
        return pv_test(cutout_era5)

    @staticmethod
    def test_pv_tracking_era5(cutout_era5):
        return pv_tracking_test(cutout_era5)

    @staticmethod
    def test_pv_era5_2days_crossing_months(cutout_era5_2days_crossing_months):
        """See https://github.com/PyPSA/atlite/issues/256."""  # noqa: DOC201
        return pv_test(cutout_era5_2days_crossing_months, time="2013-03-01")

    @staticmethod
    def test_pv_era5_3h_sampling(cutout_era5_3h_sampling):
        assert pd.infer_freq(cutout_era5_3h_sampling.data.time) == "3h"
        return pv_test(cutout_era5_3h_sampling)

    @staticmethod
    def test_pv_era5_and_era5t(cutout_era5t):
        """
        CDSAPI returns ERA5T data for the *previous* month, and ERA5 data for
        the *second-previous* month. We request data spanning 2 days between the 2
        months to test merging ERA5 data with ERA5T.

        See documentation here: https://confluence.ecmwf.int/pages/viewpage.action?pageId=173385064

        Note: the above page says that ERA5 data are made available with a *3* month delay,
        but experience shows that it's with a *2* month delay. Hence the test with previous
        vs. second-previous month.

        Returns
        -------
        object
            PV test result.
        """
        today = date.today()
        first_day_this_month = today.replace(day=1)
        first_day_prev_month = first_day_this_month - relativedelta(months=1)
        last_day_second_prev_month = first_day_prev_month - relativedelta(days=1)

        # If ERA5 and ERA5T data are merged successfully, there should be no null values
        # in any of the features of the cutout
        for feature in cutout_era5t.data.values():
            assert feature.notnull().to_numpy().all()

        # temporarily skip the optimal sum test, as there seems to be a bug in the
        # optimal orientation calculation. See https://github.com/PyPSA/atlite/issues/358
        pv_test(
            cutout_era5t,
            time=str(last_day_second_prev_month),
            skip_optimal_sum_test=True,
        )
        return pv_test(
            cutout_era5t, time=str(first_day_prev_month), skip_optimal_sum_test=True
        )

    @staticmethod
    def test_wind_era5(cutout_era5):
        return wind_test(cutout_era5)

    @staticmethod
    def test_runoff_era5(cutout_era5):
        return runoff_test(cutout_era5)

    @staticmethod
    def test_hydro_era5(cutout_era5):
        return hydro_test(cutout_era5)

    @staticmethod
    def test_solar_thermal_era5(cutout_era5):
        return solar_thermal_test(cutout_era5)

    @staticmethod
    def test_heat_demand_era5(cutout_era5):
        return heat_demand_test(cutout_era5)

    @staticmethod
    def test_soil_temperature_era5(cutout_era5):
        return soil_temperature_test(cutout_era5)

    @staticmethod
    def test_dewpoint_temperature_era5(cutout_era5):
        return dewpoint_temperature_test(cutout_era5)

    @staticmethod
    def test_line_rating_era5(cutout_era5):
        return line_rating_test(cutout_era5)


class TestGlofas:
    @staticmethod
    def test_area():
        """_area returns the CDS bounding box as [north, west, south, east]."""
        coords = {"x": xr.DataArray([1.0, 2.0, 3.0]), "y": xr.DataArray([50.0, 51.0])}
        assert _area(coords) == [51.0, 1.0, 50.0, 3.0]

    @staticmethod
    def test_sanitize_chunks():
        """Chunk dims are remapped to CDS names; non-dict specs pass through."""
        assert sanitize_chunks({"time": 1, "x": 10, "y": 20}) == {
            "valid_time": 1,
            "longitude": 10,
            "latitude": 20,
        }
        assert sanitize_chunks("auto") == "auto"

    @staticmethod
    def test_retrieval_times():
        """Time coords are grouped into static / yearly / monthly CDS requests."""
        coords = xr.Dataset(
            coords={"time": pd.date_range("2020-01-30", "2020-02-02")}
        ).coords
        # static: only the first timestamp
        assert glofas.retrieval_times(coords, static=True) == {
            "year": "2020",
            "month": "01",
            "day": "30",
        }
        # default: one request per year, grouping all its months and days
        (yearly,) = glofas.retrieval_times(coords)
        assert yearly["year"] == "2020"
        assert yearly["month"] == ["01", "02"]
        assert yearly["day"] == ["30", "31", "01", "02"]
        # monthly: one request per (year, month)
        monthly = glofas.retrieval_times(coords, monthly_requests=True)
        assert [m["month"] for m in monthly] == [["01"], ["02"]]
        assert [m["day"] for m in monthly] == [["30", "31"], ["01", "02"]]

    @staticmethod
    def test_rename_and_clean_coords():
        """dis24/lon/lat/valid_time are renamed, coords rounded, lon/lat mirrored."""
        ds = xr.Dataset(
            {"dis24": (("valid_time", "latitude", "longitude"), np.ones((1, 2, 2)))},
            coords={
                "valid_time": pd.date_range("2020-01-01", periods=1),
                "latitude": [50.0, 51.0],
                "longitude": [0.123456789, 1.0],
                "number": 0,
            },
        )
        out = glofas._rename_and_clean_coords(ds)
        assert "discharge" in out.data_vars
        assert set(out.dims) >= {"time", "x", "y"}
        assert "number" not in out.coords  # dropped
        assert out.x.values[0] == pytest.approx(0.12346)  # rounded to 5 decimals
        np.testing.assert_array_equal(out.lon.values, out.x.values)  # lon mirrors x
        np.testing.assert_array_equal(out.lat.values, out.y.values)

    @staticmethod
    def test_download_cds(monkeypatch, tmp_path):
        """Arguments should be passed to cdsapi cleanly."""
        calls: dict[str, Any] = {}

        class FakeClient:
            def __init__(self, **kwargs):
                calls["client"] = kwargs

            def retrieve(self, name, request, target):
                calls["retrieve"] = (name, request, target)

        monkeypatch.setattr(cds_helper.cdsapi, "Client", FakeClient)
        request = {"variable": ["2m_temperature"], "year": "2013"}
        target = tmp_path / "out.grib"
        download_cds("product", request, target, api_key="k", retry_max=3)
        assert calls["retrieve"] == ("product", request, str(target))
        assert calls["client"]["key"] == "k"
        assert calls["client"]["retry_max"] == 3


@pytest.mark.skipif(
    not Path(SARAH_DIR).exists(), reason="'sarah_dir' is not a valid path"
)
class TestSarah:
    @staticmethod
    def test_all_non_na_sarah(cutout_sarah):
        """Every cells should have data."""
        assert np.isfinite(cutout_sarah.data).all()

    @staticmethod
    def test_all_non_na_sarah_fine(cutout_sarah_fine):
        """Every cells should have data."""
        assert np.isfinite(cutout_sarah_fine.data).all()

    @staticmethod
    def test_all_non_na_sarah_weird_resolution(cutout_sarah_weird_resolution):
        """Every cells should have data."""
        assert np.isfinite(cutout_sarah_weird_resolution.data).all()

    @staticmethod
    def test_dx_dy_preservation_sarah(cutout_sarah):
        """The coordinates should be the same after preparation."""
        assert np.allclose(np.diff(cutout_sarah.data.x), 0.25)
        assert np.allclose(np.diff(cutout_sarah.data.y), 0.25)

    @staticmethod
    def test_prepared_features_sarah(cutout_sarah):
        return prepared_features_test(cutout_sarah)

    @staticmethod
    def test_merge(cutout_sarah, cutout_era5):
        return merge_test(cutout_sarah, cutout_era5, ["sarah", "era5"])

    @staticmethod
    def test_pv_sarah(cutout_sarah):
        return pv_test(cutout_sarah)

    @staticmethod
    def test_wind_sarah(cutout_sarah):
        return wind_test(cutout_sarah)

    @staticmethod
    def test_runoff_sarah(cutout_sarah):
        return runoff_test(cutout_sarah)


@pytest.mark.skipif(
    not Path(GEBCO_PATH).exists(), reason="'gebco_path' is not a valid path"
)
class TestGebco:
    @staticmethod
    def test_all_non_na_gebco(cutout_gebco):
        """Every cells should have data."""
        assert np.isfinite(cutout_gebco.data).all()


class TestERA5EDH:
    """
    era5_edh cutouts should match era5 cutouts in structure and values.

    We assume era5.py cutouts are correct, and only test whether era5_edh.py
    cutouts have the same structure and contain the same numerical values.
    """

    # Per-variable absolute tolerances measured against CDS across all three
    # EDH fixtures (1-day, 3h-sampled, and 2-day crossing months). Set just
    # above the observed worst-case abs diff so any regression bigger than the
    # GRIB-pack precision floor is caught. ``RTOL`` adds the precision floor of
    # BitRound quantization to 14 mantissa bits applied by default when writing
    # cutouts: each value is off by up to 2**-15 relative, so two by 2**-14.
    RTOL = 2**-14
    TOLERANCES: dict[str, float] = {
        "albedo": 1e-3,
        "dewpoint temperature": 0.13,
        "height": 0.2,
        "influx_diffuse": 0.3,
        "influx_direct": 0.15,
        "influx_toa": 0.3,
        "roughness": 3e-4,
        "runoff": 1e-7,
        "soil temperature": 0.13,
        "solar_altitude": 1e-5,
        "solar_azimuth": 1e-5,
        "temperature": 0.13,
        "wnd100m": 0.01,
        "wnd_azimuth": 5e-4,
        "wnd_shear_exp": 4e-4,
    }

    @staticmethod
    def _assert_compatible_cutouts(reference, candidate):
        ref = reference.data
        cand = candidate.data

        assert set(cand.data_vars) == set(ref.data_vars)
        assert set(cand.coords) == set(ref.coords)
        assert dict(cand.sizes) == dict(ref.sizes)
        assert set(candidate.prepared_features) == set(reference.prepared_features)
        assert set(cand.attrs["prepared_features"]) == set(
            ref.attrs["prepared_features"]
        )

        for attr in ("dx", "dy"):
            if attr in cand.attrs or attr in ref.attrs:
                assert cand.attrs.get(attr) == ref.attrs.get(attr)

        for coord in sorted(ref.coords):
            xr.testing.assert_equal(cand.coords[coord], ref.coords[coord])

        for var in sorted(ref.data_vars):
            assert cand[var].dims == ref[var].dims
            assert cand[var].attrs["feature"] == ref[var].attrs["feature"]
            assert cand[var].attrs["module"] == cand.attrs["module"]
            assert ref[var].attrs["module"] == ref.attrs["module"]

        cand_units = {var: cand[var].attrs.get("units") for var in sorted(cand)}
        ref_units = {var: ref[var].attrs.get("units") for var in sorted(ref)}
        assert cand_units == ref_units

    @staticmethod
    def _assert_allclose(reference, candidate, variables, *, atol, rtol=0):
        """Assert per-variable closeness."""
        for var in variables:
            v_atol = atol[var] if isinstance(atol, dict) else atol
            cand = candidate[var]
            if var == "wnd_azimuth":
                # wind_azimuth is an angle, so it wraps around zero. we must
                # move the candidate onto the branch of the reference
                ref = reference[var]
                cand = ref + (cand - ref + np.pi) % (2 * np.pi) - np.pi
            xr.testing.assert_allclose(cand, reference[var], atol=v_atol, rtol=rtol)

    @pytest.mark.parametrize(
        ("era5_fixture", "edh_fixture"),
        [
            ("cutout_era5", "cutout_era5_edh"),
            ("cutout_era5_3h_sampling", "cutout_era5_edh_3h_sampling"),
            (
                "cutout_era5_2days_crossing_months",
                "cutout_era5_edh_2days_crossing_months",
            ),
        ],
    )
    def test_all_features_identical(self, request, era5_fixture, edh_fixture):
        """
        At native 0.25° resolution era5_edh should match era5 across every feature
        within the per-variable tolerances, including 3h sampling and month crossings.
        """
        reference = request.getfixturevalue(era5_fixture)
        candidate = request.getfixturevalue(edh_fixture)
        self._assert_compatible_cutouts(reference, candidate)
        common = sorted(reference.data.data_vars)
        self._assert_allclose(
            reference.data,
            candidate.data,
            common,
            atol=self.TOLERANCES,
            rtol=self.RTOL,
        )

    @staticmethod
    def test_3h_sampling_preserved(cutout_era5_edh_3h_sampling):
        """era5_edh should preserve coarser hourly sampling."""
        assert pd.infer_freq(cutout_era5_edh_3h_sampling.data.time) == "3h"

    @staticmethod
    def test_download_edh(edh_available, tmp_path):
        """EDH downloads should be the expected subset."""
        request = {
            "variable": ["u10", "stl1"],
            "time": ("2013-01-01 00:00", "2013-01-01 02:00"),
            "area": [57, -1, 56, 1],
        }
        ds = xr.load_dataset(download_edh(request, tmp_path / "edh.nc"))
        assert set(ds.data_vars) == {"u10", "stl1"}
        # 3 hours, 57..56 N and -1..1 E (across the 0/360 seam) at 0.25 degrees
        assert ds.sizes == {"valid_time": 3, "latitude": 5, "longitude": 9}
        assert ds.to_dataarray().notnull().all()


def _fake_edh_store(monkeypatch):
    dims = ("valid_time", "latitude", "longitude")
    coords = {
        "valid_time": pd.date_range("2013-01-01", periods=4, freq="h"),
        "latitude": np.arange(90.0, -90.5, -10.0),
        "longitude": np.arange(0.0, 360.0, 10.0),
    }
    data = np.random.default_rng(0).random((4, 19, 36))
    ds = xr.Dataset({"u10": (dims, data), "t2m": (dims, data)}, coords=coords)
    store = MemoryStore()
    ds.to_zarr(ObjectStore(store), zarr_format=2)
    monkeypatch.setattr(era5_edh.HTTPStore, "from_url", lambda url, **kwargs: store)


class TestERA5EDHOffline:
    """Unit tests for era5_edh that need neither network nor credentials."""

    @staticmethod
    def test_non_native_resolution_raises(cutouts_path):
        cutout = Cutout(
            path=cutouts_path / "cutout_era5-edh_coarse.nc",
            module="era5-edh",
            bounds=BOUNDS,
            time=TIME,
            dx=0.5,
            dy=0.5,
        )
        with pytest.raises(ValueError, match="0.25"):
            get_data(cutout, "wind")

    @staticmethod
    def test_auth_header_from_env(monkeypatch):
        monkeypatch.setenv("EARTHDATAHUB_API_KEY", "my-key")
        expected = "Basic " + base64.b64encode(b"edh:my-key").decode()
        assert _get_edh_auth_header() == expected

    @staticmethod
    def test_auth_header_from_argument(monkeypatch):
        monkeypatch.setenv("EARTHDATAHUB_API_KEY", "env-key")
        expected = "Basic " + base64.b64encode(b"edh:arg-key").decode()
        assert _get_edh_auth_header(api_key="arg-key") == expected

    @staticmethod
    def test_auth_header_from_netrc(monkeypatch, tmp_path):
        monkeypatch.delenv("EARTHDATAHUB_API_KEY", raising=False)
        host = _EDH_URL.split("/")[2]
        netrc_file = tmp_path / ".netrc"
        netrc_file.write_text(f"machine {host}\nlogin edh\npassword secret\n")
        netrc_file.chmod(0o600)
        monkeypatch.chdir(tmp_path)
        expected = "Basic " + base64.b64encode(b"edh:secret").decode()
        assert _get_edh_auth_header() == expected

    @staticmethod
    def test_auth_header_missing_credentials_raises(monkeypatch, tmp_path):
        monkeypatch.delenv("EARTHDATAHUB_API_KEY", raising=False)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(os.path, "expanduser", lambda _: str(tmp_path))
        with pytest.raises(RuntimeError, match="DestinE API key"):
            _get_edh_auth_header()

    @staticmethod
    def test_download_edh(monkeypatch, tmp_path):
        """EDH downloads should subset across the 0/360 seam."""
        _fake_edh_store(monkeypatch)
        request = {
            "variable": "u10",
            "time": ("2013-01-01 01:00", "2013-01-01 02:00"),
            "area": [20, -20, -20, 20],
        }
        ds = xr.load_dataset(download_edh(request, tmp_path / "edh.nc", api_key="k"))
        assert list(ds.data_vars) == ["u10"]
        assert ds.valid_time.size == 2
        np.testing.assert_array_equal(ds.longitude, [-20, -10, 0, 10, 20])
        np.testing.assert_array_equal(ds.latitude, [20, 10, 0, -10, -20])

    @staticmethod
    def test_download_edh_whole_globe(monkeypatch, tmp_path):
        """A global area should select every longitude."""
        _fake_edh_store(monkeypatch)
        request = {
            "variable": ["u10", "t2m"],
            "time": ("2013-01-01", "2013-01-02"),
            "area": [90, -180, -90, 180],
        }
        ds = xr.load_dataset(download_edh(request, tmp_path / "g.nc", api_key="k"))
        assert ds.sizes == {"valid_time": 4, "latitude": 19, "longitude": 36}
        assert (np.diff(ds.longitude) > 0).all()
