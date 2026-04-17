#!/usr/bin/env python3
"""
Create a boolean land mask on a 0.5-degree global grid using Natural Earth
110m land shapefiles via cartopy and save as NetCDF.
"""

import numpy as np
import netCDF4 as nc
from shapely.geometry import Point
from shapely.ops import unary_union
from shapely.prepared import prep
import cartopy.io.shapereader as shpreader
from datetime import datetime

# ── Grid definition (matches existing processed datasets) ──────────────────
lat = np.arange(-89.75, 90.0, 0.5)   # -89.75 to 89.75
lon = np.arange(-179.75, 180.0, 0.5)  # -179.75 to 179.75

print(f"Grid size: {len(lat)} lat x {len(lon)} lon = {len(lat) * len(lon)} cells")

# ── Load Natural Earth 110m land polygons ──────────────────────────────────
print("Loading Natural Earth 110m land shapefiles...")
shpfile = shpreader.natural_earth(resolution="110m", category="physical", name="land")
reader = shpreader.Reader(shpfile)
land_geom = unary_union(list(reader.geometries()))
prepared_land = prep(land_geom)
print("Land geometry prepared.")

# ── Build the mask ─────────────────────────────────────────────────────────
print("Building land mask (this may take a moment)...")
mask = np.zeros((len(lat), len(lon)), dtype=np.int8)

for i, la in enumerate(lat):
    for j, lo in enumerate(lon):
        if prepared_land.contains(Point(lo, la)):
            mask[i, j] = 1
    if (i + 1) % 36 == 0:
        print(f"  ... processed {i + 1}/{len(lat)} latitude rows")

# ── Summary ────────────────────────────────────────────────────────────────
n_land = int(mask.sum())
n_ocean = mask.size - n_land
print(f"\nLand cells:  {n_land:>7,}  ({100 * n_land / mask.size:.1f}%)")
print(f"Ocean cells: {n_ocean:>7,}  ({100 * n_ocean / mask.size:.1f}%)")

# ── Save to NetCDF ─────────────────────────────────────────────────────────
out_path = "/Users/stephencropper/Projects/roots/data/land_mask_0.5deg.nc"
print(f"\nSaving to {out_path} ...")

ds = nc.Dataset(out_path, "w", format="NETCDF4")

ds.createDimension("lat", len(lat))
ds.createDimension("lon", len(lon))

lat_var = ds.createVariable("lat", "f4", ("lat",))
lat_var.units = "degrees_north"
lat_var.long_name = "latitude"
lat_var[:] = lat

lon_var = ds.createVariable("lon", "f4", ("lon",))
lon_var.units = "degrees_east"
lon_var.long_name = "longitude"
lon_var[:] = lon

land_var = ds.createVariable("land", "i1", ("lat", "lon"), zlib=True)
land_var.long_name = "land mask"
land_var.units = "1"
land_var.description = "Boolean land mask: 1 = land, 0 = ocean"
land_var[:] = mask

ds.description = "Global land mask on a 0.5-degree grid"
ds.source = "Natural Earth 110m land shapefiles via cartopy"
ds.resolution = "0.5 degree"
ds.history = f"Created {datetime.utcnow():%Y-%m-%d %H:%M:%S} UTC"

ds.close()
print("Done.")
