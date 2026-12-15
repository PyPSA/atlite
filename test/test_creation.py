#!/usr/bin/env python3

# SPDX-FileCopyrightText: Contributors to atlite <https://github.com/pypsa/atlite>
#
# SPDX-License-Identifier: MIT
"""
Created on Wed May  6 15:23:13 2020.

@author: fabian
"""

# IDEAS for tests

import numpy as np
import pandas as pd
import pytest
import rasterio as rio
from xarray.testing import assert_equal

from atlite import Cutout

TIME = "2013-01-01"
X0 = -4.0
Y0 = 56.0
X1 = 1.5
Y1 = 61.0


@pytest.fixture
def ref():
    return Cutout(
        path="creation_ref", module="era5", bounds=(X0, Y0, X1, Y1), time=TIME
    )


def test_name(ref):
    assert ref.name == "creation_ref"


def test_module(ref):
    assert ref.module == "era5"


def test_crs(ref):
    assert ref.crs == "EPSG:4326"


def test_shape(ref):
    assert ref.shape == (21, 23)


def test_extent(ref):
    reference_extent = [-4.125, 1.625, 55.875, 61.125]
    assert all(x == y for x, y in zip(ref.extent, reference_extent, strict=False))


def test_bounds(ref):
    reference_extent = [-4.125, 55.875, 1.625, 61.125]
    assert all(x == y for x, y in zip(ref.bounds, reference_extent, strict=False))


def test_transform(ref):
    reference_affine = rio.Affine(
        0.25, 0.00, -4.125, 0.00, 0.25, 55.875, 0.00, 0.00, 1.00
    )
    assert reference_affine == ref.transform


def test_equals(ref):
    test_cutout = Cutout(
        path="creation_ref", module="era5", bounds=(X0, Y0, X1, Y1), time=TIME
    )
    assert ref.equals(test_cutout)


def test_transform_r(ref):
    reference_affine = rio.Affine(
        0.25, 0.00, -4.125, 0.00, -0.25, 61.125, 0.00, 0.00, 1.00
    )
    assert reference_affine == ref.transform_r


def test_odd_bounds_coords(ref):
    cutout = Cutout(
        path="odd_bounds",
        module="era5",
        time=TIME,
        bounds=(X0 - 0.1, Y0 - 0.02, X1 + 0.03, Y1 + 0.13),
    )
    assert_equal(cutout.coords.to_dataset(), ref.coords.to_dataset())


def test_xy_coords(ref):
    cutout = Cutout(
        path="xy", module="era5", time=TIME, x=slice(X0, X1), y=slice(Y0, Y1)
    )
    assert_equal(cutout.coords.to_dataset(), ref.coords.to_dataset())


def test_xy_reversed_coords(ref):
    cutout = Cutout(
        path="xy_r", module="era5", time=TIME, x=slice(X1, X0), y=slice(Y1, Y0)
    )
    assert_equal(cutout.coords.to_dataset(), ref.coords.to_dataset())


def test_time_sclice_coords(ref):
    cutout = Cutout(
        path="time_slice",
        module="era5",
        time=slice("2013-01-01", "2013-01-01"),
        x=slice(X0, X1),
        y=slice(Y0, Y1),
    )
    assert_equal(cutout.coords.to_dataset(), ref.coords.to_dataset())


def test_auto_chunking(ref):
    cutout = Cutout(
        path="auto_chunking",
        module="era5",
        time=slice("2013-01-01", "2013-01-01"),
        x=slice(X0, X1),
        y=slice(Y0, Y1),
        chunks="auto",
    )
    assert_equal(cutout.coords.to_dataset(), ref.coords.to_dataset())


def test_dx_dy_dt():
    """
    Test the properties dx, dy, dt of atlite.Cutout.

    The spatial resolution can be changed through the creation_params dx
    and dy, the time resolution is hard coded (deep in the modules...)
    to one hour.
    """
    dx = 0.5
    dy = 1
    cutout = Cutout(
        path="resolution",
        module="era5",
        time=slice("2013-01-01", "2013-01-01"),
        x=slice(X0, X1),
        y=slice(Y0, Y1),
        dx=dx,
        dy=dy,
    )
    assert dx == cutout.dx
    assert dy == cutout.dy
    assert cutout.dt == "h"


def test_available_features(ref):
    modules = ref.available_features.index.unique("module")
    assert len(modules) == 1
    assert modules[0] == "era5"

    cutout = Cutout(
        path="sarah_first",
        module=["sarah", "era5"],
        time=slice("2013-01-01", "2013-01-01"),
        x=slice(X0, X1),
        y=slice(Y0, Y1),
    )
    modules = cutout.available_features.index.unique("module")
    assert len(modules) == 2
    assert len(cutout.available_features) > len(ref.available_features)


def test_sel(ref):
    cutout = ref.sel(x=slice(X0 + 2, X1 - 1), y=slice(Y0 + 1, Y1 - 2))
    assert cutout.coords["x"][0] - ref.coords["x"][0] == 2
    assert cutout.coords["y"][-1] - ref.coords["y"][-1] == -2


def test_layout_from_area_density(ref):
    density = 0.01  # MW / m^2
    crs = 3035  # in meter
    layout = ref.uniform_density_layout(density, crs=crs)
    assert layout.dims == ("y", "x")
    assert layout.shape == (ref.data.y.size, ref.data.x.size)
    assert np.isclose(ref.area(crs=crs).sum() * density, layout.sum())


def test_layout_from_capacity_list_edge_cells(ref):
    x = ref.coords["x"].values
    y = ref.coords["y"].values
    data = pd.DataFrame({
        "x": [x[0], x[0] - 0.1, x[1], x[-1], x[-1] + 0.1],
        "y": [y[1], y[1], y[0], y[0] - 0.1, y[-1]],
        "Capacity": [1.0, 2.0, 4.0, 8.0, 16.0],
    })
    layout = ref.layout_from_capacity_list(data)

    # plants on or before the first cell centre stay in the first column/row
    assert layout.sel(x=x[0], y=y[1]) == 3.0
    assert layout.sel(x=x[1], y=y[0]) == 4.0
    assert layout.sel(x=x[-1], y=y[0]) == 8.0
    assert layout.sel(x=x[-1], y=y[-1]) == 16.0
    assert layout.sum() == data["Capacity"].sum()


def _base_cutout(tmp_path):
    return Cutout(
        tmp_path / "b.nc", module="era5", bounds=(0, 50, 3, 53), dx=1, dy=1, time=TIME
    )


def _cutout_with_xy(tmp_path, xs, ys=None):
    ds = _base_cutout(tmp_path).data.drop_vars(["lon", "lat"], errors="ignore")
    ds = ds.reindex(x=np.arange(len(xs))).assign_coords(x=xs)
    if ys is not None:
        ds = ds.reindex(y=np.arange(len(ys))).assign_coords(y=ys)
    return Cutout(tmp_path / "custom.nc", data=ds)


def test_non_uniform_spatial_resolution_raises(tmp_path):
    base = _base_cutout(tmp_path)
    for dim, sel_kw, ok_dim, label in [
        ("dx", {"x": [0, 1, 3]}, "dy", "dx = non-uniform"),
        ("dy", {"y": [50, 51, 53]}, "dx", "dy = non-uniform"),
    ]:
        bad = base.sel(**sel_kw)
        assert getattr(bad, ok_dim) == 1.0 and label in repr(bad)
        for prop in (dim, "extent", "bounds", "transform", "transform_r", "grid"):
            with pytest.raises(ValueError, match="not uniformly spaced"):
                getattr(bad, prop)

    rec = base.sel(x=[0, 1, 3]).sel(x=[0, 1])
    assert rec.dx == 1.0
    assert rec.grid.geometry.iloc[1].centroid.x == pytest.approx(
        rio.transform.xy(rec.transform, 0, 1)[0]
    )


def test_spatial_resolution_edge_cases(tmp_path):
    base = _base_cutout(tmp_path)
    for sel_arg, tok in [([0], "n/a"), (0, "n/a"), ([], "x = empty, dx = n/a")]:
        sub = base.sel(x=sel_arg)
        assert tok in repr(sub)
        with pytest.raises(ValueError, match="at least 2 points"):
            _ = sub.dx
    for n_t in (1, 2):
        assert "dt = None" in repr(base.sel(time=base.coords["time"].values[:n_t]))

    split = np.r_[-180.0, -180.0 + np.cumsum([0.25024] * 720 + [0.24976] * 720)]
    t = np.linspace(0.0, 1.0, 2000)
    gl = np.polynomial.legendre.leggauss(96)[0]
    nu = ("not uniformly spaced", "dx = non-uniform")
    for bad_x, (match, label) in [
        ([3.0, 2.0, 1.0], ("strictly increasing", "dx = invalid")),
        ([0.0, 1.0, 1.0], ("strictly increasing", "dx = invalid")),
        ([0.0, np.nan, 2.0], ("non-finite", "dx = invalid")),
        ([0.0, 1.0, np.inf], ("non-finite", "dx = invalid")),
        ([0.0, 0.25, 0.5, 0.7503, 1.0003], nu),
        ([0.0, 1e-13, 3e-13], nu),
        ([4e6, 4e6 + 4.0, 4e6 + 9.0, 4e6 + 12.0], nu),
        ([4e6, 4e6 + 100.0, 4e6 + 201.0, 4e6 + 300.0], nu),
        (split, nu),
        (10.0 * t + 0.002 * t * (1.0 - t), nu),
        (np.sort(np.rad2deg(np.arcsin(gl)))[60:80], nu),
    ]:
        bad = _cutout_with_xy(tmp_path, np.asarray(bad_x))
        assert label in repr(bad)
        with pytest.raises(ValueError, match=match):
            _ = bad.dx

    for coords, exp in [
        (np.array([0.0, 1e-9, 2e-9, 3e-9]), 1e-9),
        (np.array([0.0, 6e-9, 12e-9]), 6e-9),
        (np.array([0, 1, 2], dtype=np.int64), 1.0),
        (np.array([-1e308, 0.0, 1e308]), 1e308),
    ]:
        assert _cutout_with_xy(tmp_path, coords).dx == pytest.approx(exp)


@pytest.mark.parametrize(
    ("rng", "promote"),
    [
        ((-180.0, -178.0, 0.05), False),
        ((178.0, 180.0, 0.01), True),
        ((4e6, 4.01e6, 100.3), True),
    ],
)
def test_float32_uniform_coordinates_allowed(tmp_path, rng, promote):
    xs_f32 = np.arange(*rng, dtype=np.float64).astype(np.float32)
    assert len(np.unique(np.diff(xs_f32.astype(np.float64)))) > 1
    xs = xs_f32.astype(np.float64) if promote else xs_f32
    ys = np.array([50.0, 50.05], dtype=np.float32)
    cutout = _cutout_with_xy(tmp_path, xs, ys.astype(np.float64) if promote else ys)
    assert cutout.dx == pytest.approx(rng[2], rel=1e-4)
    assert cutout.dy == pytest.approx(0.05, rel=1e-4)
    for col in (1, len(xs) // 2, len(xs) - 1):
        assert cutout.grid.geometry.iloc[col].centroid.x == pytest.approx(
            rio.transform.xy(cutout.transform, 0, col)[0], abs=5e-3 * rng[2]
        )
