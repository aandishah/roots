#!/usr/bin/env python3
"""
Append newly regridded data to existing processed datasets.

For each dataset with new data, this script:
1. Opens the existing processed file (e.g., era5_processed_1980-2025.nc)
2. Opens the newly regridded file(s)
3. Concatenates along the time dimension
4. Saves with an updated filename reflecting the new time range
"""

import xarray as xr
import numpy as np
import pandas as pd
from pathlib import Path
from glob import glob
import warnings
warnings.filterwarnings('ignore')


def get_time_range_str(ds):
    """Extract year range string from dataset time coordinate."""
    times = pd.DatetimeIndex(ds.time.values)
    return f"{times.min().year}-{times.max().year}"


def append_and_save(existing_path, new_paths, output_dir, prefix,
                    time_dim='time', deduplicate=True, var_rename=None):
    """Append new data to existing processed file.

    var_rename: dict mapping new file var names to existing var names,
                e.g. {'volumetric_soil_moisture': 'surface_soil_moisture'}
    """
    existing = Path(existing_path)
    if not existing.exists():
        print(f"  Existing file not found: {existing}")
        return False

    new_files = []
    for p in new_paths:
        p = Path(p)
        if p.is_file():
            new_files.append(p)
        elif p.is_dir():
            new_files.extend(sorted(p.glob("*.nc")))

    if not new_files:
        print(f"  No new files found for {prefix}")
        return False

    print(f"  Loading existing: {existing.name}")
    ds_existing = xr.open_dataset(existing)
    # Rename valid_time to time in existing file if needed
    if 'valid_time' in ds_existing.dims and 'time' not in ds_existing.dims:
        ds_existing = ds_existing.rename({'valid_time': 'time'})

    print(f"  Loading {len(new_files)} new file(s)...")
    new_datasets = []
    for f in new_files:
        try:
            ds = xr.open_dataset(f)
            # Rename valid_time to time if needed
            if 'valid_time' in ds.dims and 'time' not in ds.dims:
                ds = ds.rename({'valid_time': 'time'})
            # Rename variables if mapping provided
            if var_rename:
                rename_map = {k: v for k, v in var_rename.items() if k in ds.data_vars}
                if rename_map:
                    ds = ds.rename(rename_map)
            # Align lat/lon grids if they differ slightly
            if 'lat' in ds_existing.dims and 'lat' in ds.dims:
                if ds_existing.sizes['lat'] != ds.sizes['lat'] or ds_existing.sizes['lon'] != ds.sizes['lon']:
                    print(f"  Aligning grids: existing ({ds_existing.sizes['lat']}x{ds_existing.sizes['lon']}) vs new ({ds.sizes['lat']}x{ds.sizes['lon']})")
                    ds = ds.interp(lat=ds_existing.lat, lon=ds_existing.lon, method='nearest')
            new_datasets.append(ds)
        except Exception as e:
            print(f"  Warning: Could not open {f.name}: {e}")

    if not new_datasets:
        print(f"  No valid new data for {prefix}")
        ds_existing.close()
        return False

    # Ensure all datasets have the same variables (fill missing with NaN)
    all_vars = set(ds_existing.data_vars)
    for i, ds_new in enumerate(new_datasets):
        new_vars = set(ds_new.data_vars)
        # Drop extra vars not in existing
        extra = new_vars - all_vars
        if extra:
            ds_new = ds_new.drop_vars(list(extra))
        # Add missing vars as NaN
        missing = all_vars - new_vars
        if missing:
            print(f"  Note: New data missing vars {missing}, filling with NaN")
            for var in missing:
                template = ds_existing[var]
                dims = [d if d != time_dim else time_dim for d in template.dims]
                shape = tuple(ds_new.sizes[d] if d in ds_new.sizes else ds_existing.sizes[d] for d in dims)
                ds_new[var] = (dims, np.full(shape, np.nan, dtype='float32'))
        new_datasets[i] = ds_new

    # Drop non-dimension coordinates that may conflict across files
    drop_coords = ['expver', 'number']
    cleaned_datasets = []
    for ds in [ds_existing] + new_datasets:
        for coord in drop_coords:
            if coord in ds.coords and coord not in ds.dims:
                ds = ds.drop_vars(coord)
        cleaned_datasets.append(ds)

    # Concatenate
    print(f"  Concatenating...")
    all_datasets = cleaned_datasets
    try:
        ds_combined = xr.concat(all_datasets, dim=time_dim)
    except Exception as e:
        print(f"  Concat failed, trying with compat='override': {e}")
        ds_combined = xr.concat(all_datasets, dim=time_dim, compat='override',
                                coords='minimal')

    # Sort by time and deduplicate
    ds_combined = ds_combined.sortby(time_dim)
    if deduplicate:
        _, unique_idx = np.unique(ds_combined[time_dim].values, return_index=True)
        if len(unique_idx) < ds_combined.sizes[time_dim]:
            print(f"  Removing {ds_combined.sizes[time_dim] - len(unique_idx)} duplicate timesteps")
            ds_combined = ds_combined.isel({time_dim: unique_idx})

    # Determine output filename
    time_range = get_time_range_str(ds_combined)
    out_path = Path(output_dir) / f"{prefix}_{time_range}.nc"

    # Save with compression
    encoding = {}
    for var in ds_combined.data_vars:
        encoding[var] = {
            '_FillValue': np.nan if ds_combined[var].dtype.kind == 'f' else None,
            'dtype': 'float32' if ds_combined[var].dtype.kind == 'f' else ds_combined[var].dtype,
            'zlib': True,
            'complevel': 4,
        }

    print(f"  Saving: {out_path.name}")
    ds_combined.to_netcdf(out_path, encoding=encoding)

    # Close datasets
    ds_existing.close()
    for ds in new_datasets:
        ds.close()
    ds_combined.close()

    # Remove old file if different name
    if existing != out_path and existing.exists():
        existing.unlink()
        print(f"  Removed old file: {existing.name}")

    print(f"  Done: {out_path.name}")
    return True


def update_cpc():
    """CPC: The regridded file replaces the existing one entirely."""
    print("\n=== CPC ===")
    regridded = Path("output/CPC/cpc_soilw_regridded.nc")
    if not regridded.exists():
        print("  No regridded CPC file found")
        return

    ds = xr.open_dataset(regridded)
    # Determine time range
    if 'time' in ds.dims:
        time_range = get_time_range_str(ds)
    else:
        time_range = "1948-2026"

    out_path = Path(f"output/CPC/cpc_processed_{time_range}.nc")

    # Save with compression
    encoding = {}
    for var in ds.data_vars:
        encoding[var] = {
            '_FillValue': np.nan,
            'dtype': 'float32',
            'zlib': True,
            'complevel': 4,
        }
    ds.to_netcdf(out_path, encoding=encoding)
    ds.close()

    # Remove old files
    old = Path("output/CPC/cpc_processed_1948-2025.nc")
    if old.exists() and old != out_path:
        old.unlink()
    regridded.unlink()
    print(f"  Saved: {out_path.name}")


def update_era5():
    """ERA5: Merge per-year 2026 file with existing processed."""
    print("\n=== ERA5 ===")
    new_year_files = sorted(Path("output/ERA5").glob("era5_year_*.nc"))
    if not new_year_files:
        print("  No new ERA5 year files found")
        return

    existing = Path("output/ERA5/era5_processed_1980-2025.nc")
    if not existing.exists():
        # Try wildcard
        candidates = sorted(Path("output/ERA5").glob("era5_processed_*.nc"))
        if candidates:
            existing = candidates[0]

    append_and_save(existing, new_year_files, "output/ERA5", "era5_processed")
    # Clean up year files
    for f in new_year_files:
        if f.exists():
            f.unlink()


def update_era5_land():
    """ERA5-Land: Merge regridded 2026 files with existing processed."""
    print("\n=== ERA5-Land ===")
    new_files = sorted(Path("output/ERA5-Land").glob("era5-land_monthly_swvl_*.nc"))
    if not new_files:
        print("  No new ERA5-Land regridded files found")
        return

    existing = Path("output/ERA5-Land/era5-land_processed_1950-2025.nc")
    if not existing.exists():
        candidates = sorted(Path("output/ERA5-Land").glob("era5-land_processed_*.nc"))
        if candidates:
            existing = candidates[0]

    append_and_save(existing, new_files, "output/ERA5-Land", "era5-land_processed",
                    var_rename={'volumetric_soil_moisture': 'rootzone_soil_moisture'})
    for f in new_files:
        if f.exists():
            f.unlink()


def update_merra2():
    """MERRA-2: Merge regridded monthly files with existing."""
    print("\n=== MERRA-2 ===")
    # Check for regridded monthly files or yearly files
    new_files = sorted(Path("output/MERRA-2").glob("merra2_processed_2026*.nc"))
    if not new_files:
        # Check for monthly files in subdirs
        new_files = sorted(Path("output/MERRA-2").rglob("MERRA2_400.*.nc4"))
    if not new_files:
        print("  No new MERRA-2 files found")
        return

    existing = Path("output/MERRA-2/merra2_processed_1980-2025.nc")
    if not existing.exists():
        candidates = sorted(Path("output/MERRA-2").glob("merra2_processed_1980*.nc"))
        if candidates:
            existing = candidates[0]

    append_and_save(existing, new_files, "output/MERRA-2", "merra2_processed")


def update_smap_l3():
    """SMAP L3: Merge new monthly regridded files with existing."""
    print("\n=== SMAP L3 ===")
    new_files = sorted(Path("output/SMAP_L3").glob("smap_l3_processed_2026*.nc"))
    if not new_files:
        print("  No new SMAP L3 monthly files found")
        return

    existing = Path("output/SMAP_L3/smap_l3_processed_2015-2025.nc")
    if not existing.exists():
        candidates = sorted(Path("output/SMAP_L3").glob("smap_l3_processed_*.nc"))
        if candidates:
            existing = candidates[0]

    append_and_save(existing, new_files, "output/SMAP_L3", "smap_l3_processed")
    for f in new_files:
        if f.exists():
            f.unlink()


def update_fldas():
    """FLDAS: Merge regridded Jan 2026 with existing."""
    print("\n=== FLDAS ===")
    new_files = sorted(Path("output/FLDAS").glob("FLDAS_NOAH01*.nc"))
    if not new_files:
        print("  No new FLDAS regridded files found")
        return

    existing = Path("output/FLDAS/fldas_processed_1982_2025.nc")
    if not existing.exists():
        candidates = sorted(Path("output/FLDAS").glob("fldas_processed_*.nc"))
        if candidates:
            existing = candidates[0]

    append_and_save(existing, new_files, "output/FLDAS", "fldas_processed",
                    var_rename={'volumetric_soil_moisture': 'rootzone_soil_moisture'})
    for f in new_files:
        if f.exists():
            f.unlink()


def update_esa_cci():
    """ESA CCI: Merge 2023 monthly regridded files with existing."""
    print("\n=== ESA CCI ===")
    new_files = sorted(Path("output/ESA_CCI").glob("ESA_CCI_SM_2023_*_regridded.nc"))
    if not new_files:
        print("  No new ESA CCI monthly files found")
        return

    existing = Path("output/ESA_CCI/esa-cci_processed_1980-2022.nc")
    if not existing.exists():
        candidates = sorted(Path("output/ESA_CCI").glob("esa-cci_processed_*.nc"))
        if candidates:
            existing = candidates[0]

    append_and_save(existing, new_files, "output/ESA_CCI", "esa-cci_processed",
                    var_rename={'sm': 'surface_soil_moisture'})
    for f in new_files:
        if f.exists():
            f.unlink()


if __name__ == "__main__":
    print("=" * 60)
    print("Updating processed datasets with new data")
    print("=" * 60)

    update_cpc()
    update_era5()
    update_era5_land()
    update_merra2()
    update_smap_l3()
    update_fldas()
    update_esa_cci()

    print("\n" + "=" * 60)
    print("All updates complete!")
    print("=" * 60)
