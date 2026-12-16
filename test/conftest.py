# SPDX-FileCopyrightText: Contributors to atlite <https://github.com/pypsa/atlite>
#
# SPDX-License-Identifier: MIT

"""Shared pytest fixtures for atlite tests."""

import os
import random
import time
import urllib.error
import urllib.request
import warnings
from datetime import date
from pathlib import Path

import pytest
from dateutil.relativedelta import relativedelta
from synthetic import make_synthetic_basins, make_synthetic_cutout

from atlite import Cutout
from atlite.datasets.era5_edh import _EDH_URL, _get_edh_auth_header

TIME = "2013-01-01"
BOUNDS = (-4, 56, 1.5, 62)
SARAH_DIR = os.getenv("SARAH_DIR", "/home/vres/climate-data/sarah_v2")
GEBCO_PATH = os.getenv("GEBCO_PATH", "/home/vres/climate-data/GEBCO_2014_2D.nc")
SYNTHETIC_TIME = slice("2013-01-01", "2013-01-07")

CDS_API_CONFIGURED = bool(os.environ.get("CDSAPI_URL") and os.environ.get("CDSAPI_KEY"))


def _edh_reachable(max_attempts: int = 8) -> bool:
    """
    Check that EDH is reachable and serving us data, with credentials.

    Returns
    -------
    bool
        True if EDH responded successfully, False otherwise.
    """
    try:
        req = urllib.request.Request(
            f"{_EDH_URL}/.zmetadata",
            headers={"Authorization": _get_edh_auth_header()},
        )
    except RuntimeError:
        return False  # no credentials configured

    # in some contexts EDH bounces requests, e.g. if multiple CI instances
    # are trying to reach it at the same time. here we retry with exponential
    # backoff and some jitter to eliminate contention
    for attempt in range(max_attempts):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return bool(resp.status < 400)
        except urllib.error.HTTPError as err:
            # 4xx are permanent (bad/expired credentials); don't retry.
            # 429 (Too Many Requests) is the exception: it signals contention,
            # so back off and retry like a 5xx.
            if err.code < 500 and err.code != 429:
                warnings.warn(
                    f"EDH rejected the request ({err.code}); check your "
                    "credentials. EDH tests will be skipped",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return False
        except (urllib.error.URLError, TimeoutError):
            pass
        if attempt < max_attempts - 1:
            time.sleep(min(30, 2 ** (attempt + 1)) + random.uniform(0, 1))
    warnings.warn(
        "EDH credentials are configured but EDH did not respond; "
        "EDH tests will be skipped",
        RuntimeWarning,
        stacklevel=2,
    )
    return False


def pytest_addoption(parser):
    parser.addoption(
        "--cache-path",
        action="store",
        default=None,
        help="Specify path for atlite cache files to not use temporary directory",
    )


@pytest.fixture(scope="session", autouse=True)
def cutouts_path(tmp_path_factory, pytestconfig):
    custom_path = pytestconfig.getoption("--cache-path")
    if custom_path:
        path = Path(custom_path)
        path.mkdir(parents=True, exist_ok=True)
        return path
    return tmp_path_factory.mktemp("atlite_cutouts")


def _prepare_era5_cutout(path, prepare_kwargs=None, **kwargs):
    cutout = Cutout(path=path, module="era5", bounds=BOUNDS, **kwargs)
    if not path.exists() and not CDS_API_CONFIGURED:
        pytest.skip("CDS API not configured and no cached cutout available")
    cutout.prepare(**(prepare_kwargs or {}))
    return cutout


@pytest.fixture(scope="session")
def cutout_era5(cutouts_path):
    tmp_path = cutouts_path / "cutout_era5.nc"
    return _prepare_era5_cutout(tmp_path, time=TIME)


@pytest.fixture(scope="session")
def cutout_era5_mon(cutouts_path):
    tmp_path = cutouts_path / "cutout_era5_mon.nc"
    return _prepare_era5_cutout(
        tmp_path,
        time=TIME,
        prepare_kwargs={"monthly_requests": True, "concurrent_requests": False},
    )


@pytest.fixture(scope="session")
def cutout_era5_mon_concurrent(cutouts_path):
    tmp_path = cutouts_path / "cutout_era5_mon_concurrent.nc"
    return _prepare_era5_cutout(
        tmp_path,
        time=TIME,
        prepare_kwargs={"monthly_requests": True, "concurrent_requests": True},
    )


@pytest.fixture(scope="session")
def cutout_era5_3h_sampling(cutouts_path):
    tmp_path = cutouts_path / "cutout_era5_3h_sampling.nc"
    time = [
        f"{TIME} 00:00",
        f"{TIME} 03:00",
        f"{TIME} 06:00",
        f"{TIME} 09:00",
        f"{TIME} 12:00",
        f"{TIME} 15:00",
        f"{TIME} 18:00",
        f"{TIME} 21:00",
    ]
    return _prepare_era5_cutout(tmp_path, time=time)


@pytest.fixture(scope="session")
def cutout_era5_2days_crossing_months(cutouts_path):
    tmp_path = cutouts_path / "cutout_era5_2days_crossing_months.nc"
    return _prepare_era5_cutout(tmp_path, time=slice("2013-02-28", "2013-03-01"))


@pytest.fixture(scope="session")
def cutout_era5_coarse(cutouts_path):
    tmp_path = cutouts_path / "cutout_era5_coarse.nc"
    return _prepare_era5_cutout(tmp_path, time=TIME, dx=0.5, dy=0.7)


@pytest.fixture(scope="session")
def cutout_era5_weird_resolution(cutouts_path):
    tmp_path = cutouts_path / "cutout_era5_weird_resolution.nc"
    return _prepare_era5_cutout(tmp_path, time=TIME, dx=0.132, dy=0.32)


@pytest.fixture(scope="session")
def cutout_era5_reduced(cutouts_path):
    tmp_path = cutouts_path / "cutout_era5_reduced.nc"
    return Cutout(path=tmp_path, module="era5", bounds=BOUNDS, time=TIME)


@pytest.fixture(scope="session")
def cutout_era5_overwrite(cutouts_path, cutout_era5_reduced):
    tmp_path = cutouts_path / "cutout_era5_overwrite.nc"
    return Cutout(path=tmp_path, module="era5", bounds=BOUNDS, time=TIME)
    # cutout.data = cutout.data.drop_vars("influx_direct")
    # cutout.prepare("influx", overwrite=True)
    # TODO Needs to be fixed


@pytest.fixture(scope="session")
def cutout_era5t(cutouts_path):
    tmp_path = cutouts_path / "cutout_era5t.nc"

    today = date.today()
    first_day_this_month = today.replace(day=1)
    first_day_prev_month = first_day_this_month - relativedelta(months=1)
    last_day_second_prev_month = first_day_prev_month - relativedelta(days=1)

    return _prepare_era5_cutout(
        tmp_path, time=slice(last_day_second_prev_month, first_day_prev_month)
    )


@pytest.fixture(scope="session")
def cutout_sarah(cutouts_path):
    tmp_path = cutouts_path / "cut_out_sarah.nc"
    cutout = Cutout(
        path=tmp_path,
        module=["sarah", "era5"],
        bounds=BOUNDS,
        time=TIME,
        sarah_dir=SARAH_DIR,
    )
    cutout.prepare()
    return cutout


@pytest.fixture(scope="session")
def cutout_sarah_fine(cutouts_path):
    tmp_path = cutouts_path / "cutout_sarah_fine.nc"
    cutout = Cutout(
        path=tmp_path,
        module="sarah",
        bounds=BOUNDS,
        time=TIME,
        dx=0.05,
        dy=0.05,
        sarah_dir=SARAH_DIR,
    )
    cutout.prepare()
    return cutout


@pytest.fixture(scope="session")
def cutout_sarah_weird_resolution(cutouts_path):
    tmp_path = cutouts_path / "cutout_sarah_weird_resolution.nc"
    cutout = Cutout(
        path=tmp_path,
        module="sarah",
        bounds=BOUNDS,
        time=TIME,
        dx=0.132,
        dy=0.32,
        sarah_dir=SARAH_DIR,
    )
    cutout.prepare()
    return cutout


def _prepare_era5_edh_cutout(path, prepare_kwargs=None, **kwargs):
    cutout = Cutout(path=path, module="era5-edh", bounds=BOUNDS, **kwargs)
    if not path.exists() and not _edh_reachable():
        pytest.skip(
            "EDH credentials missing or host not reachable, "
            "and no cached cutout available"
        )
    cutout.prepare(**(prepare_kwargs or {}))
    return cutout


@pytest.fixture(scope="session")
def cutout_era5_edh(cutouts_path):
    return _prepare_era5_edh_cutout(cutouts_path / "cutout_era5-edh.nc", time=TIME)


@pytest.fixture(scope="session")
def cutout_era5_edh_3h_sampling(cutouts_path):
    time = [
        f"{TIME} 00:00",
        f"{TIME} 03:00",
        f"{TIME} 06:00",
        f"{TIME} 09:00",
        f"{TIME} 12:00",
        f"{TIME} 15:00",
        f"{TIME} 18:00",
        f"{TIME} 21:00",
    ]
    return _prepare_era5_edh_cutout(
        cutouts_path / "cutout_era5-edh_3h_sampling.nc", time=time
    )


@pytest.fixture(scope="session")
def cutout_era5_edh_2days_crossing_months(cutouts_path):
    return _prepare_era5_edh_cutout(
        cutouts_path / "cutout_era5-edh_2days_crossing_months.nc",
        time=slice("2013-02-28", "2013-03-01"),
    )


@pytest.fixture(scope="session")
def cutout_gebco(cutouts_path):
    tmp_path = cutouts_path / "cutout_gebco.nc"
    cutout = Cutout(
        path=tmp_path,
        module="gebco",
        bounds=BOUNDS,
        time=TIME,
        gebco_path=GEBCO_PATH,
    )
    cutout.prepare()
    return cutout


# Synthetic data for offline tests: built in memory, no download, no file.
@pytest.fixture(scope="session")
def synthetic_cutout(cutouts_path):
    # One week of hourly weather.
    return make_synthetic_cutout(cutouts_path / "synthetic.nc", time=SYNTHETIC_TIME)


@pytest.fixture(scope="session")
def synthetic_cutout_3h(cutouts_path):
    # The same week in three-hour steps.
    return make_synthetic_cutout(
        cutouts_path / "synthetic_3h.nc", time=SYNTHETIC_TIME, step="3h"
    )


@pytest.fixture(scope="session")
def synthetic_basins():
    # River basins that fit the synthetic cutouts.
    return make_synthetic_basins()
