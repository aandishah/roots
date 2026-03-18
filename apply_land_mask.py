"""
Apply land mask and 60S-60N latitude clipping to all processed output files.

Reads the land mask from data/land_mask_0.5deg.nc, then for each processed
NetCDF in output/, masks ocean cells to NaN and clips to 60S-60N.
Overwrites the original files.
"""

import numpy as np
import xarray as xr
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
MASK_PATH = ROOT / "data" / "land_mask_0.5deg.nc"
OUTPUT_DIR = ROOT / "output"

# Latitude bounds
LAT_MIN = -60.0
LAT_MAX = 60.0


def apply_mask_and_clip(nc_path: Path, land_mask: xr.DataArray) -> bool:
    """Apply land mask and latitude clip to a single NetCDF file. Returns True if modified."""
    try:
        ds = xr.open_dataset(nc_path)
    except Exception as exc:
        print(f"  SKIP (cannot open): {nc_path.name} — {exc}")
        return False

    if "lat" not in ds.dims or "lon" not in ds.dims:
        print(f"  SKIP (no lat/lon dims): {nc_path.name}")
        ds.close()
        return False

    # Align land mask to this dataset's grid
    mask_aligned = land_mask.reindex(lat=ds.lat, lon=ds.lon, method="nearest")

    # Apply land mask: set ocean cells to NaN
    ds_masked = ds.where(mask_aligned == 1)

    # Clip to 60S-60N
    ds_clipped = ds_masked.sel(lat=slice(LAT_MIN, LAT_MAX))

    # Preserve encoding where possible
    encoding = {}
    for var in ds_clipped.data_vars:
        encoding[var] = {
            "_FillValue": np.float32(np.nan) if ds_clipped[var].dtype in (np.float32, np.float64) else None,
            "dtype": "float32",
            "zlib": True,
            "complevel": 4,
        }

    # Add processing note to attributes
    ds_clipped.attrs["land_mask_applied"] = "Natural Earth 110m via data/land_mask_0.5deg.nc"
    ds_clipped.attrs["latitude_clipped"] = f"{LAT_MIN} to {LAT_MAX}"

    # Write to temporary file then replace
    tmp_path = nc_path.with_suffix(".tmp.nc")
    ds_clipped.to_netcdf(tmp_path, encoding=encoding)
    ds.close()
    ds_clipped.close()

    # Replace original
    tmp_path.replace(nc_path)
    return True


def main():
    if not MASK_PATH.exists():
        print(f"ERROR: Land mask not found at {MASK_PATH}")
        print("Run create_land_mask.py first.")
        sys.exit(1)

    # Load land mask
    print(f"Loading land mask from {MASK_PATH}")
    ds_mask = xr.open_dataset(MASK_PATH)
    land_mask = ds_mask["land"]

    # Find all processed NetCDF files
    nc_files = sorted(OUTPUT_DIR.rglob("*.nc"))
    print(f"Found {len(nc_files)} NetCDF files in {OUTPUT_DIR}\n")

    success = 0
    skipped = 0
    failed = 0

    for nc_path in nc_files:
        rel = nc_path.relative_to(OUTPUT_DIR)
        print(f"Processing {rel}...")
        try:
            if apply_mask_and_clip(nc_path, land_mask):
                # Verify the result
                ds_check = xr.open_dataset(nc_path)
                lat_range = f"[{float(ds_check.lat.min()):.2f}, {float(ds_check.lat.max()):.2f}]"
                nlat = ds_check.sizes["lat"]
                ds_check.close()
                print(f"  OK — lat {lat_range}, {nlat} lat points")
                success += 1
            else:
                skipped += 1
        except Exception as exc:
            print(f"  FAILED: {exc}")
            failed += 1

    ds_mask.close()

    print(f"\nDone: {success} updated, {skipped} skipped, {failed} failed")


if __name__ == "__main__":
    main()
