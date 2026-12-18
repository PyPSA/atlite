<!--
SPDX-FileCopyrightText: Contributors to atlite <https://github.com/pypsa/atlite>

SPDX-License-Identifier: CC-BY-4.0
-->

# Conventions

atlite applies the following conventions to geospatial and temporal data.

## Grid coordinates

Following the `xarray` conventions, grid coordinates are sorted such that both
`x` and `y` are ascending.

The coordinates are points in the **centre** of the grid cells.
[`Cutout.grid`][atlite.Cutout.grid] returns the grid as a GeoPandas
`GeoDataFrame` with coordinates and geometries. The coordinates are the
centroids of the geometries, the grid cells. For example, this cutout

``` python
cutout = atlite.Cutout(
    "example", module="era5", x=slice(5, 10), y=slice(30, 35), time="2013"
)
```

has centroids starting at 5° for `x` (longitude) and 30° for `y` (latitude).
With the default resolution of 0.25° x 0.25° per grid cell, the cutout
therefore covers longitudes from 4.875° to 10.125° and latitudes from
29.875° to 35.125°. [`Cutout.extent`][atlite.Cutout.extent] returns these bounds:

``` python
>>> cutout.extent
array([ 4.875, 10.125, 29.875, 35.125])
```

## Time

All times are in UTC. In hourly cutouts, a value labelled `t` represents the
hour from `t` to `t+1h`, as in [`pandas`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.resample.html):

- ERA5 radiation and runoff are means over this hour. ERA5 stores them at the end
  of the hour ([ERA5 documentation](https://confluence.ecmwf.int/display/CKB/ERA5%3A+data+documentation)),
  so atlite downloads one more hour and labels them by the start.
- SARAH radiation is the mean of the instantaneous satellite images at `t` and
  `t+30min`. atlite calculates its solar position at `t+15min`, the mean time of
  the images.
- For ERA5, the solar position is calculated for the middle of the hour.
- ERA5 temperature and wind are the values at `t`.

Cutouts with a schema version below 2 label ERA5 radiation and runoff by the end
of the hour. [Migrate them](migrating-cutouts.md) or create them again.
