# SPDX-FileCopyrightText: Contributors to atlite <https://github.com/pypsa/atlite>
#
# SPDX-License-Identifier: MIT

"""Tests for downloading SARAH data from the EUMETSAT Data Store (#447)."""

import io
import zipfile
from contextlib import contextmanager

import pandas as pd
import xarray as xr

from atlite.datasets import sarah


class FakeProduct(str):
    size = 1

    @contextmanager
    def open(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as zf:
            zf.writestr(f"{self}.nc", str(self))
        buffer.seek(0)
        yield buffer


class FakeCollection:
    names = ["SISin20190101", "SISin20190102", "SIDin20190101", "SIDin20190102"]

    def search(self, dtstart, dtend, title):
        self.query = (dtstart, dtend)
        return [FakeProduct(n) for n in self.names if n.startswith(title[:5])]


def test_retrieve_data_downloads_missing_files(tmp_path, monkeypatch):
    collection = FakeCollection()
    monkeypatch.setattr(sarah, "load_credentials", lambda: ("key", "secret"))
    monkeypatch.setattr(sarah.eumdac, "AccessToken", lambda credentials: None)
    monkeypatch.setattr(
        sarah.eumdac,
        "DataStore",
        lambda token: type(
            "Store", (), {"get_collection": lambda self, _: collection}
        )(),
    )
    (tmp_path / "manual").mkdir()
    (tmp_path / "manual" / "SISin20190101.nc").write_text("manual")
    time = pd.date_range("2019-01-01 12:00", "2019-01-02 06:00", freq="h")

    sarah.retrieve_data(tmp_path, xr.Coordinates({"time": time}))

    assert collection.query == ("2019-01-01T12:00:00Z", "2019-01-02T12:00:00Z")
    assert (tmp_path / "manual" / "SISin20190101.nc").read_text() == "manual"
    assert sorted(f.name for f in tmp_path.glob("*")) == [
        "SIDin20190101.nc",
        "SIDin20190102.nc",
        "SISin20190102.nc",
        "manual",
    ]
    assert (tmp_path / "SIDin20190102.nc").read_text() == "SIDin20190102"
