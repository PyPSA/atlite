<!--
SPDX-FileCopyrightText: Contributors to atlite <https://github.com/pypsa/atlite>

SPDX-License-Identifier: CC-BY-4.0
-->

# Release Notes

## Upcoming Release

!!! info "Upcoming Release"

    The features listed below are not released yet, but will be part of the next release!
    To use the features already you have to install the `master` branch, e.g.
    `pip install git+https://github.com/pypsa/atlite`.

### Breaking

- Rename the solar panel `KANENA` to `KANEKA`
  ([#536](https://github.com/PyPSA/atlite/pull/536)).
- Values labelled `t` now represent the period that starts at `t`, as in pandas and
  PyPSA: ERA5 radiation and runoff move one hour earlier, and the solar position
  moves to the middle of each period (cutout schema version 2). Migrate older
  cutouts with `python -m atlite.migrate`
  ([#523](https://github.com/PyPSA/atlite/issues/523),
  [#355](https://github.com/PyPSA/atlite/issues/355)).

### Features

- Add argument `freq` to `Cutout.heat_demand` and `Cutout.cooling_demand` to set
  the temperature averaging period (default `"1D"`; `None` gives degree hours)
  ([#553](https://github.com/PyPSA/atlite/pull/553)).

### Bug fixes

- GloFAS cutouts now include their last day.
- Fix `convert_and_aggregate` failing when `matrix` is an `xarray.DataArray` and
  no `index` is given. The first dimension of `matrix` is now used as the index
  ([#557](https://github.com/PyPSA/atlite/pull/557)).
- `Cutout.layout_from_capacity_list` no longer puts plants that lie on or before
  the first cell centre (westernmost column, southernmost row) into the last
  column or row of the cutout ([#559](https://github.com/PyPSA/atlite/pull/559)).
- Fix the tilt offset of the `latitude_optimal` orientation for latitudes between
  25° and 50° (`3.1°` instead of `0.31°`). PV results with this orientation change
  ([#556](https://github.com/PyPSA/atlite/pull/556)).
- With `add_cutout_windspeed=True`, the zero-power cut-out is now added just above the
  highest wind speed of the power curve instead of at it, so the power listed for that
  wind speed still applies ([#554](https://github.com/PyPSA/atlite/pull/554)).

## [v0.8.0](https://github.com/PyPSA/atlite/releases/tag/v0.8.0) (23rd November 2026)

### Breaking

- `Cutout.prepare` now quantizes all variables with BitRound to 14 mantissa bits
  (relative error below 3.1e-5) and compresses with zlib at level 4 instead of 9.
  This includes variables prepared earlier. To keep the old behaviour, pass
  `compression={"zlib": True, "complevel": 9, "shuffle": True}`. Requires
  `netCDF4>=1.6.0` ([#529](https://github.com/PyPSA/atlite/pull/529)).
- Version the cutout data format with the attribute `atlite_cutout_schema_version`.
  Older cutouts still load with a warning, but must be migrated before
  `Cutout.prepare` can add features or cutouts of different versions can be merged.
  See [Migrating Cutouts](home/migrating-cutouts.md)
  ([#533](https://github.com/PyPSA/atlite/pull/533)).

### Deprecations

- The misnamed solar panel `KANENA` will be renamed to `KANEKA` in v0.9.0
  ([#536](https://github.com/PyPSA/atlite/pull/536)).

### Features

- Add support for Python 3.14 ([#532](https://github.com/PyPSA/atlite/pull/532)).
- Add `dc_ac_ratio` argument to `Cutout.pv` to clip the output at the inverter
  capacity in each grid cell. The output is then per unit of AC capacity
  ([#550](https://github.com/PyPSA/atlite/pull/550)).

### Performance

- Open cutouts with `chunks="auto"` by default instead of `{"time": 100}`, so that
  dask chunks align with the chunks stored in the file. This speeds up conversions
  but can increase peak memory; pass `chunks` to reduce it
  ([#527](https://github.com/PyPSA/atlite/pull/527)).
- Keep `csp` lazy and chunked, as well as `pv` and `irradiation` for
  `trigon_model="other"` and `tracking="tilted_horizontal"`. The check for negative
  diffuse irradiation now only runs at log level `DEBUG`
  ([#527](https://github.com/PyPSA/atlite/pull/527)).
- Compute `line_rating` for all lines in one vectorised dask operation instead of one
  task per line ([#527](https://github.com/PyPSA/atlite/pull/527)).

### Bug fixes

- Fix `trigon_model="other"` returning NaN in cells without irradiation data, e.g.
  north of 65° N in SARAH cutouts. Such cells now count as zero
  ([#528](https://github.com/PyPSA/atlite/pull/528)).
- Fix `compute_indicatormatrix` and `compute_intersectionmatrix` for geometries with
  a non-default index ([#534](https://github.com/PyPSA/atlite/pull/534)).
- Fix `pad_extent` failing for rasters whose corner lies outside the projection
  domain, e.g. in `ESRI:54009` ([#541](https://github.com/PyPSA/atlite/pull/541)).
- Fix `ExclusionContainer.add_raster` ignoring `codes=0`. `codes` now also accepts
  numpy arrays, and an empty list excludes no cells
  ([#525](https://github.com/PyPSA/atlite/pull/525)).
- Fix `Cutout.hydro` failing with `pandas>=3.1`
  ([#542](https://github.com/PyPSA/atlite/pull/542)).
- `Cutout.hydro` now raises a clear `ValueError` if a plant lies outside all basins
  ([#548](https://github.com/PyPSA/atlite/pull/548)).

### Documentation

- Migrate the documentation from Sphinx to MkDocs Material and move the examples
  to `docs/examples` ([#544](https://github.com/PyPSA/atlite/pull/544)).
- Rewrite the README and replace the workflow chart
  ([#545](https://github.com/PyPSA/atlite/pull/545)).
- Fix broken links ([#537](https://github.com/PyPSA/atlite/pull/537)).

## [v0.7.0](https://github.com/PyPSA/atlite/releases/tag/v0.7.0) (3rd October 2026)

### Breaking

- Drop support for Python 3.10. atlite now requires Python 3.11 or above
  ([#507](https://github.com/PyPSA/atlite/pull/507)).
- Add the required dependencies `zarr>=3`, `obstore>=0.9` and `eccodeslib`
  (not on Windows) ([#507](https://github.com/PyPSA/atlite/pull/507)).
- Rewrite CSP conversion to model the collector geometry. `convert_csp` now uses
  `SurfaceOrientation` with tracking (horizontal for parabolic trough, dual-axis for
  solar tower) instead of the former `atlite.csp` module, which was removed. This
  changes the CSP output. The `working-with-csp` example was updated accordingly
  ([#504](https://github.com/PyPSA/atlite/pull/504)).

### Features

- Add an Earth Data Hub (EDH) source for ERA5 as a new dataset module `era5-edh`,
  which serves data without the CDS processing queue. Configure a DestinE API key
  (see [installation instructions](home/installation.md)) and pass `module="era5-edh"` when creating a cutout.
  Only the native 0.25°×0.25° grid is supported; use `module="era5"` (CDS) for
  other resolutions ([#507](https://github.com/PyPSA/atlite/pull/507)).
- Add the GloFAS dataset with daily river discharge. `cutout.hydro()` now returns
  discharge if `cutout.module` contains `"glofas"`
  ([#498](https://github.com/PyPSA/atlite/pull/498)).
- Add `buffer_geometry` argument to `ExclusionContainer.add_raster`. Choose
  between the historic `"diamond"` buffer (default) and a new `"circular"`
  buffer that computes a geometrically accurate Euclidean buffer, correct in
  diagonal directions ([#513](https://github.com/PyPSA/atlite/pull/513)).
- `SurfaceOrientation` now also accepts a plain orientation dict
  (`{"slope": ..., "azimuth": ...}`) in addition to a callable
  ([#504](https://github.com/PyPSA/atlite/pull/504)).
- Add type annotations and NumPy-style docstrings across the code base, checked
  with `mypy` and stricter `ruff` rules. String options now use `Literal`
  types ([#492](https://github.com/PyPSA/atlite/pull/492)).

### Bug fixes

- Fix `Cutout.line_rating` passing line azimuth in radians while
  `convert_line_rating` interpreted `psi` as degrees. Azimuths are now
  computed in degrees, matching the documented unit
  ([#492](https://github.com/PyPSA/atlite/pull/492)).
- Fix raster exclusions being wrongly applied with rasterio 1.5.1, which
  perturbs source values colliding with the reprojection nodata value. Rasters
  added with `nodata=0` excluded their whole extent
  ([#518](https://github.com/PyPSA/atlite/pull/518)).
- Fix `regrid` failing on inputs with multiple spatial chunks (e.g. SARAH).
  Dask now merges the spatial chunks before reprojection
  ([#504](https://github.com/PyPSA/atlite/pull/504)).
- Fix `get_oedb_windturbineconfig` applying the documented `turbine_type`
  search parameter to the value of `name`. Searching by `turbine_type`
  alone raised `KeyError: 'name'`, and combining it with `name` silently
  ignored the requested turbine type ([#519](https://github.com/PyPSA/atlite/pull/519)).
- Fix the `units` and `long_name` attributes of the ERA5 variables `height`
  (was geopotential `m**2 s**-2`), `wnd_azimuth` (was the `u100` wind
  component) and `solar_altitude`/`solar_azimuth` (inherited `latitude`).
  Only metadata changes, values are unchanged
  ([#521](https://github.com/PyPSA/atlite/pull/521)).
- Fix `aggregate_matrix` (used by `convert_and_aggregate` with `matrix`,
  `shapes` or `layout`) raising a `TypeError` with xarray 2026.9.0. For
  data not backed by dask, a `pandas.MultiIndex` passed as `index` to
  `convert_and_aggregate` is now kept; before, it was replaced by its level names
  ([#524](https://github.com/PyPSA/atlite/pull/524)).

## [v0.6.1](https://github.com/PyPSA/atlite/releases/tag/v0.6.1) (21st April 2026)

### Bug fixes

- Fix backwards compatibility of `aggregate_matrix`.

## [v0.6.0](https://github.com/PyPSA/atlite/releases/tag/v0.6.0) (15th April 2026)

### Features

- Add `aggregate_time={"sum", "mean", None}` to `convert_and_aggregate` for temporal
  aggregation with and without spatial aggregation, and deprecate `capacity_factor`/`capacity_factor_timeseries`
  in favor of it

### Bug fixes

- Fix regression when `ExclusionContainer` encounters a raster with an invalid CRS
  ([#500](https://github.com/PyPSA/atlite/pull/500)).

- Fix MultiIndex specific `FutureWarning` in `convert_and_aggregate` ([#501](https://github.com/PyPSA/atlite/pull/501)).

[v0.5.0](https://github.com/PyPSA/atlite/releases/tag/v0.5.0) (13th March 2026)
=======================================================================================

### Breaking

- Default `add_cutout_windspeed` to `True` in `get_windturbineconfig`, meaning power curves
  without an explicit cut-out wind speed now automatically get zero power appended at the highest
  listed wind speed. This may change wind power output for affected turbine configurations.
  The `DeprecationWarning` from v0.2.12 has been removed
  ([#316](https://github.com/PyPSA/atlite/pull/316)).
- Updated minimum geopandas requirement to `>=0.10.0` ([#444](https://github.com/PyPSA/atlite/pull/444)).

### Features

- Add new onshore turbine models: eno 126 3.5 MW, eno 126 4 MW, and eno 126 4.8 MW
  (turbines that match more closely the PyPSA/technologydata cost assumptions)
  ([#446](https://github.com/PyPSA/atlite/pull/446)).
- Document per-cell capacity factor extraction via `capacity_factor_timeseries=True` without
  aggregation arguments; add structured return value docs to `convert_and_aggregate` and usage
  examples to `wind()`/`pv()` ([#481](https://github.com/PyPSA/atlite/pull/481)).

### Bug fixes

- Fix incorrect surface azimuth calculation for 1-axis horizontal and 1-axis tilted horizontal
  solar tracking, and fix azimuth wrapping logic in `SurfaceOrientation`
  ([#467](https://github.com/PyPSA/atlite/pull/467)).
- Fix `reproject_shapes()` to preserve coordinate order by enforcing (x=lon, y=lat) with
  `always_xy=True` when transforming from one CRS to another
  ([#462](https://github.com/PyPSA/atlite/pull/462)).
- Fix `atlite.Cutout()` to be able to handle the `bounds` argument as a `DataFrame` in
  accordance with the docstring ([#445](https://github.com/PyPSA/atlite/pull/445)).
- Raise a `FileNotFoundError` if the `temp_dir` explicitly specified for cutout preparation
  does not exist instead of failing with an obfuscated error message
  ([#445](https://github.com/PyPSA/atlite/pull/445)).
- Fix calls to `cdsapi` for ERA5 to be compliant with current API syntax
  ([#414](https://github.com/PyPSA/atlite/pull/414) and [#454](https://github.com/PyPSA/atlite/pull/454)).
- Fix a performance issue where xarray searches all combinations in
  `layout_from_capacity_list` ([#483](https://github.com/PyPSA/atlite/pull/483)).
- Addressed `rasterio` DeprecationWarning on `crs.is_valid`
  ([#453](https://github.com/PyPSA/atlite/pull/453)).
- Fix example notebooks to work with latest geopandas version
  ([#482](https://github.com/PyPSA/atlite/pull/482)).

## [v0.4.1](https://github.com/PyPSA/atlite/releases/tag/v0.4.1) (12th May 2025)

- ERA5 data is now by default using the `grib` backend instead of the `netcdf` backend of the CDS.
  This change became necessary, as the `netcdf` backend became size-limited, cf. (<https://forum.ecmwf.int/t/limitation-change-on-netcdf-era5-requests/12477>).
  Side effects include that downloads of ERA5 data should now be faster and possible for larger extends,
  with a downside of more processing locally and larger temporary storage requirements.
  The yielded cutouts should be identical in their data to previous cutouts.
  You can still use the `netcdf` backend by passing `data_format='netcdf'` to the `cutout.prepare()` method.
  ([#439](https://github.com/PyPSA/atlite/issues/439))

## [v0.4.0](https://github.com/PyPSA/atlite/releases/tag/v0.4.0) (30th January 2025)

- The methods `convert_cooling_demand` and `cooling_demand` are implemented
  to evaluate cooling demand using the cooling degree-days approximation.
  ([#415](https://github.com/PyPSA/atlite/pull/415), [#422](https://github.com/PyPSA/atlite/pull/422))

- Added support for Python 3.13 release and dropped support for Python 3.9.
  While Python 3.9 still gets security updates until October 2025, core
  dependencies of atlite are dropping support for Python 3.9 (e.g. `numpy`) and
  active support is only provided for the most recent versions (see [here](https://endoflife.date/python)). It is recommended to upgrade to the latest
  Python version if possible. Note that there might be some issues with
  Windows and Python 3.13, which are not yet resolved.
  ([#418](https://github.com/PyPSA/atlite/pull/418))

- Added support for `numpy>=2`. ([#419](https://github.com/PyPSA/atlite/pull/419))

### Bug fixes

- Fix mismatched dim lengths during rechunking.
  ([#423](https://github.com/PyPSA/atlite/pull/423))

- Exclude versions 1.4.0 and 1.4.1 of `rasterio` due to a bug in these
  versions causing flipped axes in `cutout.compute_availabilitymatrix()`.
  ([#420](https://github.com/PyPSA/atlite/pull/420))

## [v0.3.0](https://github.com/PyPSA/atlite/releases/tag/v0.3.0) (21st November 2024)

### Features

- Add power law interpolation method as a new argument to `cutout.wind`
  ([#402](https://github.com/PyPSA/atlite/pull/402))

- Use `dask.array` functions in favour of `numpy` functions
  ([#367](https://github.com/PyPSA/atlite/pull/367))

- Improved CI, testing, linting and build process
  ([#388](https://github.com/PyPSA/atlite/pull/388),
  [#392](https://github.com/PyPSA/atlite/pull/392),
  [#394](https://github.com/PyPSA/atlite/pull/394),
  [#399](https://github.com/PyPSA/atlite/pull/399),
  [#309](https://github.com/PyPSA/atlite/pull/409))

### Bug fixes

- Adapt ERA5T merge to new CDS API ([#391](https://github.com/PyPSA/atlite/pull/391))

- Fixes issues with dependency updates
  ([#381](https://github.com/PyPSA/atlite/pull/381),
  [#387](https://github.com/PyPSA/atlite/pull/387))

- Use `dask.array` functions in favour of `numpy` functions.
  ([#367](https://github.com/PyPSA/atlite/pull/367),

## [v0.2.14](https://github.com/PyPSA/atlite/releases/tag/v0.2.14) (23rd August 2024)

- Compatibility with new CDS infrastructure for ERA5 cutouts. Update your API
  key at <https://cds-beta.climate.copernicus.eu/how-to-api> and use the new API
  endpoint `https://cds-beta.climate.copernicus.eu/api` in your
  `~/.cdsapirc` file. The old CDS infrastructure can still be accessed when
  the `~/.cdsapirc` uses the old endpoint.

- Adds option to toggle whether ERA5 downloads are requested in monthly or
  annual chunks with keyword argument `cutout.prepare(monthly_requests=True)`.
  The default is now annual requests. The monthly requests can also be posted
  concurrently using `cutout.prepare(monthly_requests=True,
  concurrent_requests=True)`.

- Improved parallelization of `atlite.convert.build_line_rating` by adding
  keyword arguments for `dask.compute` (`dask_kwargs={}`) and an option to
  disable the progressbar (`show_progress=False`).

- Default to `show_progress=False` for performance reasons.

- Numpy version temporarily limited to <2.

- Remove long deprecated functions and cutout arguments / attributes.

## Version 0.2.13

- Added solar tracking support for irradiation; e.g. `cutout.irradiation(tracking='horizontal')`. ([#340](https://github.com/PyPSA/atlite/pull/340))
- Added SARAH-3 compatibility (SARAH-2 can still be used). ([#352](https://github.com/PyPSA/atlite/pull/352))
- Fixed passing of `disable_progressbar` argument to `compute_availabilitymatrix()` to disable the progress bar. ([#356](https://github.com/PyPSA/atlite/pull/356))
- Added dewpoint temperature to the list of features fetched from ERA5. ([#342](https://github.com/PyPSA/atlite/pull/342))
- Added option to compute capacity factor time series per grid cell. ([#330](https://github.com/PyPSA/atlite/pull/330))
- Fixed pandas deprecations.
- Fixed build of documentation.

## Version 0.2.12

- Fix: the wind turbine power curve is checked for a missing cut-out wind speed and an option to add a
  cut-out wind speed at the end of the power curve is introduced. From the next release v0.2.13, adding
  a cut-out wind speed will be the default behavior ([GH #316](https://github.com/PyPSA/atlite/pull/316))
- Compatibility with xarray >= 2023.09.: The chunked spatial dimension in `aggregate` was raising an error with the new xarray version. This is fixed now.
- Bug fix: Some wind turbine models did not include a cut-out wind speed, potentially causing overestimated power generation in windy conditions. Cut-out wind speeds were added to the following affected wind turbine models ([GH #314](https://github.com/PyPSA/atlite/issues/314)):
    - NREL_ReferenceTurbine_2016CACost_10MW_offshore
    - NREL_ReferenceTurbine_2016CACost_6MW_offshore
    - NREL_ReferenceTurbine_2016CACost_8MW_offshore
    - NREL_ReferenceTurbine_2019ORCost_12MW_offshore
    - NREL_ReferenceTurbine_2019ORCost_15MW_offshore
    - NREL_ReferenceTurbine_2020ATB_12MW_offshore
    - NREL_ReferenceTurbine_2020ATB_15MW_offshore
    - NREL_ReferenceTurbine_2020ATB_18MW_offshore
- Fix: the wind turbine power curve is checked for a missing cut-out wind speed and an option to add a
  cut-out wind speed at the end of the power curve is introduced. From the next release v0.2.13, adding
  a cut-out wind speed will be the default behavior.
- A cutout can now be loaded with setting chunks to `auto`.
- The Cutout class has a new function `area` which return a DataArray with dimensions (x,y) with the area of each grid cell.
- The Cutout class has a new function `layout_from_area_density` which returns a capacity layout with the capacity per grid cell based on the area density.

## Version 0.2.11

- With this release, we change the license from copyleft GPLv3 to the more liberal MIT license with the consent of all major contributors [#263](https://github.com/PyPSA/atlite/pull/263).
- Added 1-axis horizontal, 1-axis tilted horizontal, 1-axis vertical, and 2-axis tracking options for solar PV; e.g. `cutout.pv(tracking='horizontal')`.
- Added small documentation for get_windturbineconfig
- The deprecated functions `grid_cells` and `grid_coordinates` were removed.
- Feature: Cutouts are now compressed differently during the `.prepare(...)` step using the native compression feature of netCDF files.
    This increases time to build a cutout but should reduce cutout file sizes.
    Existing cutouts are not affected. To also compress existing cutouts, load and save them using `xarray` with
    compression specified, see [the xarray documentation](https://docs.xarray.dev/en/stable/generated/xarray.Dataset.to_netcdf.html)
    for details.
- Feature: Cutouts from `ERA5` are now downloaded for each month rather than for each year.
  This allows for spatially larger cutouts (worldwide) which previously exceed the maximum
  download size from ERA5.
- Doc: A subsection on how to reduce `cutout` sizes has been added to the documentation.
- Bug notice: An bug in one of `atlite` package dependencies (`xarray`) can lead to `nan` values when using `atlite`.
    A workaround is implemented in `atlite` which reduces the performance when building cutouts, especially for ERA5 cutouts.
    The `nan` values in `cutouts` which are affected by the bug can not be recoevered and the `cutout` needs to be downloaded again.
    For more details on the bug, see the [xarray issue tracker](https://github.com/pydata/xarray/issues/7691).
- The exclusions calculation for geometries not overlapping with the raster was fixed.
- The ExclusionContainer has new functions `compute_shape_availability` and `plot_shape_availability`. These functions ease the inspection of excluded areas within single and multiple geometries.
- Support for newly released ERA5 back extension to 1940.
- Feature: Added the `irradiation` method to `cutout` to access raw irradiation data, as well as the `irradiation=total` keyword to the `TiltedIrradiation` method for a way of accessing `direct`, `diffuse`, and `ground` reflected irradiation quantities separately when needed.
    A new example jupyter notebook `building_stock_weather_aggregation.ipynb` has also been added to demonstrate a use case for the added functionality.

## Version 0.2.10

- atlite now supports shapely >= v2.0.
- Bugfix: For certain time spans, the ERA5 influx data would be incorrectly shifted by 12 hours.
  This is now fixed and influx data is **always** shifted by minus 30 minutes.
  See [#256](https://github.com/PyPSA/atlite/issues/256#issuecomment-1271446531) for details.
- Bugfix: The hydro inflow calculation was relying on a wrong distance calculation in `atlite.hydro.shift_and_aggregate_runoff_for_plants`. This is now fixed.
- Add a reference to the PyPSA ecosystem community server hosted on [Discord](https://discord.gg/AnuJBk23FU)
- Bugfix: building cutouts spanning the most recent few months resulted in errors due to the
  mixing of `ERA5` and `ERA5T` data returned from the CDSAPI.
  See [#190](https://github.com/PyPSA/atlite/issues/190) for details.

## Version 0.2.9

- Enable rasterio >1.2.10. Allows now to use the new rasterio 1.3.0 version.

## Version 0.2.8

- Bugfix: When creating cutouts using SARAH2 data, an error was previously wrongly thrown if exactly
  the data was available as input as required. The error is now correctly thrown only if
  insufficient SARAH data is available.
- Bugfix: When only adding geometries to an `atlite.ExclusionContainer` the geometries were previously
  not opened and an error was thrown. The error did not occur if one or more shapes were included.
  Error is corrected and geometry-only exclusions can now be calculated. (GH Issue #225)
- atlite now includes the reference turbines from the NREL turbine archive (see: <https://nrel.github.io/turbine-models/>). Available turbines can be consulted using `atlite.windturbines` and can be passed as string argument, e.g. `coutout.wind(turbine)`.
- Bugfix: Downsampling the availability matrix (high resolution to low resolution) failed. Only rasters with 0 or 1
  were produced. Expected are also floats between 0 and 1 (GH Issue #238). Changing the rasterio version solved this.
  See solution ([#240](https://github.com/PyPSA/atlite/pull/240)).
- Breaking Change: Due to better performance and memory efficiency the method of matrix summation, as well as the matrix dtpyes within `shape_availability()` in `atlite.gis`, have been changed.
  The returned object `masked` (numpy.array) is now dtype `bool` instead of `float64`. This can create broken workflows, if `masked` is not transformed ahead of certain operations ([#243](https://github.com/PyPSA/atlite/pull/243)).
- Bugfix: Avoid NaN values into the hydro inflows

## Version 0.2.7

- The function `SolarPosition` does not return the atmospheric insolation anymore. This data variable was not used by any of the currently supported modules.

## Version 0.2.6

- atlite now supports calculating dynamic line ratings based on the IEEE-738 standard ([#189](https://github.com/PyPSA/atlite/pull/189)).
- The wind feature provided by ERA5 now also calculates the wind angle `wnd_azimuth` in range [0 - 2π) spanning the circle from north in clock-wise direction (0 is north, π/2 is east, -π is south, 3π/2 is west).
- A new intersection matrix function was added, which works similarly to incidence matrix but has boolean values.
- atlite now supports two CSP (concentrated solar power) technologies, solar tower and parabolic trough. See (<https://atlite.readthedocs.io/en/latest/examples/working-with-csp.html>) for details.
- The solar position (azimuth and altitude) are now part of the cutout feature `influx`. Cutouts created with earlier versions will become incompatible with the next major.
- Automated upload of code coverage reports via Codecov.
- DataArrays returned by `.pv(...)` and `.wind(...)` now have a clearer name and 'units' attribute.
- If the `matrix` argument in conversion functions (`.pv(...)`, `.wind(...)` etc.) is a `DataArray`, the alignment of the coordinate axis with the cutout grid is double-checked.
- Due to ambiguity, conversion functions (`.pv(...)`, `.wind(...)` etc.) now raise an `ValueError` if shapes and matrix are given.
- atlite now supports calculating of heat pump coefficients of performance ([#145](https://github.com/PyPSA/atlite/pull/145)).
- Enabled the GitHub feature "Cite this repository" to generate a BibTeX file (Added a `CITATION.cff` file to the repository).

### Bug fixes
- The solar position for ERA5 cutouts is now calculated for half a time step earlier (time-shift by `cutout.dt/2`) to account for the aggregated nature of ERA5 variables (see [#158](https://github.com/PyPSA/atlite/issues/158)). The fix is only applied to newly created cutouts. Previously created cutouts do not profit from this fix and need to be recreated `cutout.prepare(overwrite=True)`.
- The functions `make_latitude` and `make_latitude_optimal` were not converting degrees to radian correctly. This resulted in a wrong calculation of the power output when using the orientation `latitude_optimal` or `latitude` in the `pv` conversion function. We are sorry for inconveniences.

## Version 0.2.5

- Clarification for `ExclusionContainer.add_raster(..)` that `codes=..` does not accept `lambda`-functions in combination with `multiprocessing`.
- Internal change: We are moving to `black` for internal code formatting.
- Fix ignored keywords in convert_and_aggregate(...) for capacity_layout=True.

## Version 0.2.4

- Fix cutout merge and update for xarray `>=v0.18.0` ([#147](https://github.com/PyPSA/atlite/issues/147))
- Set multiprocessing context to `spawn` for ensuring equal computation across all platforms.

## Version 0.2.3

- The progressbar used in `atlite.gis.availability_matrix` is now a `tqdm` progressbar which displays better in parallel executions.
- The function `layout_from_capacity_list` was added to the cutout class. It is a convenience function that calculates the aggregated capacities per cutout grid cells (layout) based on a list of capacities with coordinates, e.g. list of wind turbines.
- The dask version was fixed to a xarray-compatible versions (see <https://github.com/dask/dask/issues/7583>)

## Version 0.2.2

This update is mainly due to fixes in the data handling of the SARAH module. If you work with the SARAH data, we encourage you to update.

- Fixed compatibility with xarray v0.17.
- Fixed sarah data for `dx = dy = 0.05`. Due to the float32 dtype of the sarah coordinates, the cutout coordinates were corrupted when merging. This was fixed in the sarah module by converting the coordinates to float64. This also speeds up the cutout creation for more coarse grained cutouts.
- Fixed sarah data for a time frequency of 30 minutes. This was raising an assertion error as the (new) pandas frequency string for 30 minutes is '30T' not '30min'.
- Fix the `regrid` function in `atlite.gis` for target coords which are not having the same bounds as the original `xarray.Dataset`. The previous implementation was leading to a small shift of coordinates in the preparation of SARAH data.

## Version 0.2.1
- The `regrid` function in `atlite.gis` was fixed. The previous implementation set an affine transform starting at the center of a cell at the origin. The corrected transform starts at the real origin (origin of the origin cell). Further a padding of the extent ensures that all values are taken into account in the target projection.
- Exclusion Calculation is now possible with `atlite` (find an usage example at Examples -> Calculate Landuse Availability), Therefore

    - a new class  `atlite.gis.ExclusionContainer`  was added. It serves as a container of rasters and geometries which should be excluded from the landuse availability.
    - `Cutout` has a new `availabilitymatrix` function which calculates the overlap of weather cells with shapes while excluding areas based on an `ExclusionContainer`.
    - `Cutout` has now a affine transform property (`rasterio.Affine`).
- Fix resolution for dx and dy unequal to 0.25: Due to floating point precision errors, loading data with ERA5 corrupted the cutout coordinates. This was fixed by converting the dtype of era5 coordinates to float64 and rounding. Corresponding tests were added.
- Round cutout.dx and cutout.dy in order to prevent precision errors.
- Allow passing keyword arguments to `dask.compute` in `convert_and_aggregate` functions.
- The Cutout class has a new property `bounds` (same as extent but in different order).

### Breaking Change
- `Cutout.extent` was adjusted to cover the whole cutout area. The extent is now a numpy array. Before, it indicated the coordinates of the centers of the corner cells.

## Version 0.2

### Major changes

- atlite now **requires Python 3.6 or higher**.
- We changed the atlite backend for storing cutout data.
  Existing cutouts either need to be migrated with the
  appropriate functions or (what we recommended) recreated.
- The backend change also includes some changes to the API.
  Most notably:

    - The `xarray` for cutouts is now exposed as `Cutout.data`
    - The `Cutout.meta` attribute was deprecated in favour of
    `Cutout.data.attrs`
    - `xarray` and `dask` can now handle some data caching
    automatically.
    If you wish to preload some data before your calculation,
    you can now use `Cutout.data.load()` to load all of the
    cutouts data into memory.
    *(Warning: Requires a large enough memory.)*
    - The `Cutout` class has a new property `grid`, a GeoPandas DataFrame
    which combines and deprecates `grid_cells()` and `grid_coordinates()`
- The order of coordinates (indices) for `Cutouts` changed: `x` and `y` (e.g. longitude and latitude) are now both ascending (before: `x` ascending and `y` descending).
- Following the lead of geopandas, pyproj, cartopy and rasterio, atlite now uses Coordinate Reference System (`CRS`) instead of the old   fashioned projection strings.

### New features

- You can now use wind turbine configurations as stored in the
  [Open Energy Database](https://openenergy-platform.org/dataedit/view/supply/turbine_library)
  using the string prefix `"oedb:"` when specifying a turbine,
  e.g. `"oedb:Enercon_E-141/4200"`.
- atlite now has and uses a new configuration system.
  See the new section on [configuration](https://atlite.readthedocs.io/en/latest/configuration.html)
  for details.
- It is possible to merge two cutouts together, using `Cutout.merge`

### Breaking changes

- The argument `show_progress` of function `atlite.convert.convert_and_aggregate` does not take strings anymore.
- The argument `layout` of function `atlite.convert.convert_and_aggregate` must be a `xarray.DataArray`.
- Due to the change of the order of coordinates in cutouts the order of coordinates in `matrix` passed to `convert_*` functions
    changed likewise: `x` and `y` are both ascending now.
- Due to the change of the order of coordinates in cutouts the order of elements returned by `grid_coordinates()` has changed.
- Due to the change of the order of coordinates in cutouts the order of elements in the attribute `grid_cells` has changed.

## Version 0.0.4

- support negative latitudes to PV panel orientation
- add support for ERA5 back extension to 1950
- add PROJ>=7 valid 'aea' projection string

## Version 0.0.3

Brings a minor bug fix and prepares for the next version jump to version 0.2.

- Fix heat demand hourshift for xarray 0.15.1
- Add Travis CI and simplified release management
