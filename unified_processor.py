#!/usr/bin/env python3
"""
Unified Soil Moisture Processing Pipeline

This script provides a single entry point for processing soil moisture datasets,
automatically choosing between standard and chunked processing based on file size.
It combines the functionality of:
- soil_moisture_prep.py (standard processing)
- soil_moisture_chunked.py (memory-efficient large file processing)
- batch_regrid_and_cleanup.py (batch processing logic)

Usage:
    python unified_processor.py <input_file> <output_file> [options]
    python unified_processor.py --batch [dataset_type] [options]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

# Import from modular scripts (lazy imports to avoid dependency issues)
def _get_land_mask_and_clip():
    from modules.soil_moisture_prep import _apply_land_mask_and_clip
    return _apply_land_mask_and_clip

def _get_soil_moisture_prep():
    from modules.soil_moisture_prep import process_root_zone_soil_moisture, _open_dataset_with_fallback
    return process_root_zone_soil_moisture, _open_dataset_with_fallback

def _get_soil_moisture_chunked():
    from modules.soil_moisture_chunked import process_large_dataset_chunked
    return process_large_dataset_chunked

def _get_batch_regrid_and_cleanup():
    from modules.batch_regrid_and_cleanup import _is_large_file, LARGE_FILE_THRESHOLD_GB
    return _is_large_file, LARGE_FILE_THRESHOLD_GB


def regrid_gldas_custom(version: str, start_year: int, end_year: int) -> None:
    """Regrid GLDAS to create both surface and rootzone products.
    
    - version: "2.0" or "2.1"
    - Creates surface_soil_moisture (0-10cm) and rootzone_soil_moisture (full column)
    - Output: gldas-2v{version}_processed_{start_year}_{end_year}.nc
    """
    from modules.soil_moisture_prep import process_root_zone_soil_moisture, _open_dataset_with_fallback
    import xarray as xr
    import numpy as np
    
    def month_timestamp(year: int, month: int) -> np.datetime64:
        return np.datetime64(f"{year:04d}-{month:02d}-15")
    
    src_dir = Path(f"data/GLDAS_{version}")
    if not src_dir.exists():
        print(f"GLDAS {version} data directory not found: {src_dir}")
        return
    
    out_root = Path("output")
    out_root.mkdir(parents=True, exist_ok=True)
    
    # GLDAS layer variables and depths
    layer_vars = [
        "SoilMoi0_10cm_inst",
        "SoilMoi10_40cm_inst", 
        "SoilMoi40_100cm_inst",
        "SoilMoi100_200cm_inst"
    ]
    layer_depths = [0.10, 0.30, 0.60, 1.00]  # in meters
    
    # Collect all monthly files
    files = sorted([f for f in src_dir.iterdir() if f.is_file() and f.suffix.lower() in {".nc", ".nc4"}])
    if not files:
        print(f"No GLDAS {version} files found")
        return
    
    print(f"Processing {len(files)} GLDAS {version} files...")
    ver_tag = version.replace('.', '')  # '2.1' -> '21', '2.0' -> '20'
    out_monthly_dir = Path(f"output/GLDAS_{ver_tag}_monthly")
    out_monthly_dir.mkdir(parents=True, exist_ok=True)
    
    surface_list = []
    rootzone_list = []
    times = []
    
    for i, f in enumerate(files):
        if i % 50 == 0:
            print(f"  Processing file {i+1}/{len(files)}: {f.name}")
        
        # Parse year/month from filename: GLDAS_NOAH025_M.A200001.021.nc4
        try:
            name_parts = f.stem.split(".")
            date_part = name_parts[1]  # A200001
            year = int(date_part[1:5])  # 2000
            month = int(date_part[5:7])  # 01
            ts = month_timestamp(year, month)
        except Exception:
            print(f"  Skip (cannot parse date): {f.name}")
            continue
        
        try:
            ds = _open_dataset_with_fallback(str(f))
        except Exception as exc:
            print(f"  Skip (open failed): {f.name}: {exc}")
            continue
        
        # Check if all required layer variables are present
        missing_vars = [v for v in layer_vars if v not in ds.data_vars]
        if missing_vars:
            print(f"  Skip (missing vars {missing_vars}): {f.name}")
            try:
                ds.close()
            except Exception:
                pass
            continue
        
        # Create surface product (0-10cm, just first layer)
        surf_ds = process_root_zone_soil_moisture(
            ds_sm=ds,
            layer_names=[layer_vars[0]],  # SoilMoi0_10cm_inst
            layer_depths=[layer_depths[0]],  # 0.10m
            from_layers=False,
            convert_to_volumetric=True,  # GLDAS is in kg/m², convert to m³/m³
            soil_depth_for_conversion=layer_depths[0],  # 0.10m for surface layer
            regrid_resolution=0.5,
            prefer_coarsen=True,
        )
        
        # Create rootzone product (full column, all 4 layers)
        root_ds = process_root_zone_soil_moisture(
            ds_sm=ds,
            layer_names=layer_vars,
            layer_depths=layer_depths,
            from_layers=True,
            convert_to_volumetric=True,
            soil_depth_for_conversion=sum(layer_depths),  # 2.0m total
            regrid_resolution=0.5,
            prefer_coarsen=True,
        )
        
        try:
            ds.close()
        except Exception:
            pass
        
        # Extract DataArrays and add time coordinate
        surf_da = list(surf_ds.data_vars.values())[0]
        root_da = list(root_ds.data_vars.values())[0]
        
        # Add time coordinate
        if "time" in surf_da.dims:
            surf_da = surf_da.assign_coords(time=[ts])
        else:
            surf_da = surf_da.expand_dims({"time": [ts]})
        if "time" in root_da.dims:
            root_da = root_da.assign_coords(time=[ts])
        else:
            root_da = root_da.expand_dims({"time": [ts]})
        
        # Rename to standardized names
        surf_da.name = "surface_soil_moisture"
        root_da.name = "rootzone_soil_moisture"
        
        # Update attributes
        surf_da.attrs.update({
            "units": "m3 m-3",
            "long_name": "Surface Soil Moisture (0-10 cm)",
            "standard_name": "volume_fraction_of_water_in_soil_layer",
        })
        root_da.attrs.update({
            "units": "m3 m-3", 
            "long_name": "Root Zone Soil Moisture (0-200 cm)",
            "standard_name": "volume_fraction_of_water_in_soil_layer",
        })
        
        # Save monthly regridded output immediately to avoid large memory usage
        month_id = f"{year:04d}{month:02d}"
        out_month_path = out_monthly_dir / f"gldas-{ver_tag}_{month_id}.nc"
        try:
            if out_month_path.exists():
                # Overwrite to ensure updated processing
                out_month_path.unlink()
        except Exception:
            pass

        out_month_ds = xr.Dataset({
            "surface_soil_moisture": surf_da,
            "rootzone_soil_moisture": root_da,
        })

        import numpy as np  # ensure available for encoding
        # Write monthly uncompressed for speed; compress only final combined
        enc_fast = {
            "surface_soil_moisture": {"_FillValue": np.nan, "dtype": "float32"},
            "rootzone_soil_moisture": {"_FillValue": np.nan, "dtype": "float32"},
        }
        out_month_ds.to_netcdf(out_month_path, encoding=enc_fast)
        try:
            out_month_ds.close()
        except Exception:
            pass
        print(f"  Wrote monthly regridded: {out_month_path.name}")

        surface_list.append(surf_da)
        rootzone_list.append(root_da)
        times.append(ts)
    
    if not surface_list or not rootzone_list:
        print(f"No valid files processed for GLDAS {version}")
        return
    
    print(f"Concatenating {len(surface_list)} monthly datasets...")

    # Prefer concatenating from monthly outputs on disk for robustness
    month_files = sorted([p for p in out_monthly_dir.iterdir() if p.suffix in {'.nc', '.nc4'}])
    if month_files:
        try:
            ds_final = xr.open_mfdataset(
                [str(p) for p in month_files],
                combine='by_coords',
                engine='netcdf4',
                decode_times=False,
                parallel=False,
            )
        except Exception:
            # Fallback to in-memory concat if open_mfdataset fails
            surf_combined = xr.concat(surface_list, dim="time")
            root_combined = xr.concat(rootzone_list, dim="time")
            ds_final = xr.Dataset({
                "surface_soil_moisture": surf_combined,
                "rootzone_soil_moisture": root_combined,
            })
    else:
        surf_combined = xr.concat(surface_list, dim="time")
        root_combined = xr.concat(rootzone_list, dim="time")
        ds_final = xr.Dataset({
            "surface_soil_moisture": surf_combined,
            "rootzone_soil_moisture": root_combined,
        })
    
    # Add metadata
    ds_final.attrs.update({
        "title": f"GLDAS {version} Soil Moisture (regridded 0.5 degrees)",
        "temporal_coverage": f"{start_year}-{end_year}",
        "spatial_coverage": "Global", 
        "spatial_resolution": "0.5 degrees",
        "variables": "surface_soil_moisture (0-10cm), rootzone_soil_moisture (0-200cm)",
        "units": "m3 m-3 (volumetric fraction)",
        "source": f"GLDAS NOAH {version} monthly products"
    })
    
    # Save final combined file
    # Final naming as requested: gldas-2v0_processed_1948_2014.nc, gldas-2v1_processed_2000_2025.nc
    v_digit = version.split('.')[-1]
    out_final_dir = Path("output") / f"GLDAS-{version}"
    out_final_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_final_dir / f"gldas-2v{v_digit}_processed_{start_year}_{end_year}.nc"
    print(f"Writing final combined file: {final_path}")
    
    encoding = {
        "surface_soil_moisture": {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
        "rootzone_soil_moisture": {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
    }
    
    # Ensure time sorted before writing
    try:
        ds_final = ds_final.sortby('time')
    except Exception:
        pass
    # Apply land mask and latitude clipping
    ds_final = _get_land_mask_and_clip()(ds_final)
    ds_final.to_netcdf(final_path, encoding=encoding)
    try:
        ds_final.close()
    except Exception:
        pass

    print(f"✅ GLDAS {version} processing complete: {final_path}")
    file_size = final_path.stat().st_size / (1024**2)
    print(f"   File size: {file_size:.1f} MB")


def fast_regrid_gldas_yearwise(version: str, start_year: int, end_year: int) -> None:
    """Fast GLDAS pipeline: year-wise processing with 2x2 coarsen and uncompressed yearly outputs.

    - version: "2.1" or "2.0"
    - Creates two variables (surface_soil_moisture, rootzone_soil_moisture) per year
    - Coarsens 0.25° -> 0.5° via block mean (2x2)
    - Writes uncompressed yearly files, then concatenates compressed final file
    - Final filenames:
        gldas-2v1_processed_2000-2025.nc
        gldas-2v0_processed_1948-2014.nc
    """
    from modules.soil_moisture_prep import _open_dataset_with_fallback
    import xarray as xr
    import numpy as np
    from pathlib import Path

    src_dir = Path(f"data/GLDAS_{version}")
    if not src_dir.exists():
        print(f"GLDAS {version} data directory not found: {src_dir}")
        return

    ver_digit = version.split(".")[-1]  # '21' or '20'
    out_yearly_dir = Path(f"output/GLDAS_{version}_yearly")
    out_yearly_dir.mkdir(parents=True, exist_ok=True)

    # Helper: standardize coordinates and coarsen 2x2 (or computed factor)
    def _prepare_and_coarsen(da: xr.DataArray, target_res: float = 0.5) -> xr.DataArray:
        # Normalize dims
        dim_map = {}
        for d in da.dims:
            dl = d.lower()
            if dl in ("latitude", "y"):
                dim_map[d] = "lat"
            elif dl in ("longitude", "x"):
                dim_map[d] = "lon"
        if dim_map:
            da = da.rename(dim_map)

        # Normalize lon to [-180, 180]
        if "lon" in da.coords:
            lon = np.asarray(da["lon"].values, dtype="float64")
            if np.nanmax(lon) > 180.0:
                lon = ((lon + 180.0) % 360.0) - 180.0
            order_lon = np.argsort(lon)
            da = da.assign_coords(lon=lon).isel(lon=order_lon)
        # Ensure ascending lat
        if "lat" in da.coords:
            lat = np.asarray(da["lat"].values, dtype="float64")
            order_lat = np.argsort(lat)
            da = da.isel(lat=order_lat)

        # Compute coarsen factor
        lat_vals = np.asarray(da["lat"].values, dtype="float64")
        lon_vals = np.asarray(da["lon"].values, dtype="float64")
        dlat = float(np.nanmedian(np.abs(np.diff(lat_vals)))) if lat_vals.size > 1 else np.nan
        dlon = float(np.nanmedian(np.abs(np.diff(lon_vals)))) if lon_vals.size > 1 else np.nan
        fac_lat = int(round(target_res / dlat)) if np.isfinite(dlat) and dlat > 0 else 2
        fac_lon = int(round(target_res / dlon)) if np.isfinite(dlon) and dlon > 0 else 2
        if fac_lat < 1: fac_lat = 1
        if fac_lon < 1: fac_lon = 1

        # Coarsen by block mean with trim boundary
        da_coarse = da.coarsen(lat=fac_lat, lon=fac_lon, boundary="trim").mean(skipna=True)

        # Assign coarsened coordinates to exact window means for reproducibility
        nlat = (len(lat_vals) // fac_lat)
        nlon = (len(lon_vals) // fac_lon)
        lat_trim = lat_vals[: nlat * fac_lat].reshape(nlat, fac_lat).mean(axis=1)
        lon_trim = lon_vals[: nlon * fac_lon].reshape(nlon, fac_lon).mean(axis=1)
        da_coarse = da_coarse.assign_coords(lat=lat_trim, lon=lon_trim)
        return da_coarse

    yearly_paths: list[Path] = []

    for year in range(start_year, end_year + 1):
        # Collect monthly files for the year
        files = [p for p in sorted(src_dir.glob("*.nc4")) if f"A{year}" in p.name]
        if not files:
            continue
        print(f"Fast processing GLDAS {version} for {year} with {len(files)} files...")

        surf_list = []
        root_list = []
        times = []

        for f in files:
            # Parse YYYYMM from filename like GLDAS_NOAH025_M.A200001.021.nc4
            try:
                stem = f.stem
                parts = stem.split(".")
                date_token = [p for p in parts if p.startswith("A") and len(p) >= 7][0]
                y = int(date_token[1:5]); m = int(date_token[5:7])
                ts = np.datetime64(f"{y:04d}-{m:02d}-15")
            except Exception:
                print(f"  Skip (cannot parse date): {f.name}")
                continue

            try:
                ds = _open_dataset_with_fallback(str(f))
            except Exception as exc:
                print(f"  Skip (open failed): {f.name}: {exc}")
                continue

            # Required variables
            needed = [
                "SoilMoi0_10cm_inst",
                "SoilMoi10_40cm_inst",
                "SoilMoi40_100cm_inst",
                "SoilMoi100_200cm_inst",
            ]
            if any(v not in ds.data_vars for v in needed):
                try: ds.close()
                except Exception: pass
                print(f"  Skip (missing variables) in {f.name}")
                continue

            # Surface (0-10 cm) - convert from kg/m² to m³/m³
            # For GLDAS: volumetric = kg/m² / (layer_thickness_m * 1000 kg/m³)
            surf_raw = ds["SoilMoi0_10cm_inst"].astype("float32")
            surf_raw = surf_raw / (0.10 * 1000)  # Convert kg/m² to m³/m³ for 0.10m layer
            surf_c = _prepare_and_coarsen(surf_raw)
            
            # Rootzone (0-200 cm) - convert each layer then compute weighted average
            depths = np.array([0.10, 0.30, 0.60, 1.00], dtype="float32")
            # Convert each layer from kg/m² to m³/m³
            layer0_vol = ds["SoilMoi0_10cm_inst"] / (depths[0] * 1000)
            layer1_vol = ds["SoilMoi10_40cm_inst"] / (depths[1] * 1000)
            layer2_vol = ds["SoilMoi40_100cm_inst"] / (depths[2] * 1000)
            layer3_vol = ds["SoilMoi100_200cm_inst"] / (depths[3] * 1000)
            
            # Depth-weighted average
            rz_raw = (
                layer0_vol * depths[0]
                + layer1_vol * depths[1]
                + layer2_vol * depths[2]
                + layer3_vol * depths[3]
            ) / depths.sum()
            rz_c = _prepare_and_coarsen(rz_raw.astype("float32"))

            try: ds.close()
            except Exception: pass

            # Add standardized attributes
            surf_c.name = "surface_soil_moisture"
            rz_c.name = "rootzone_soil_moisture"
            surf_c.attrs.update({
                "units": "m3 m-3",
                "long_name": "Surface Soil Moisture (0-10 cm)",
                "standard_name": "volume_fraction_of_water_in_soil_layer",
            })
            rz_c.attrs.update({
                "units": "m3 m-3",
                "long_name": "Root Zone Soil Moisture (0-200 cm)",
                "standard_name": "volume_fraction_of_water_in_soil_layer",
            })

            # Ensure time dimension
            if "time" not in surf_c.dims:
                surf_c = surf_c.expand_dims({"time": [ts]})
            else:
                surf_c = surf_c.assign_coords(time=[ts])
            if "time" not in rz_c.dims:
                rz_c = rz_c.expand_dims({"time": [ts]})
            else:
                rz_c = rz_c.assign_coords(time=[ts])

            surf_list.append(surf_c)
            root_list.append(rz_c)
            times.append(ts)

        if not surf_list:
            print(f"  No valid months for {year}")
            continue

        # Concatenate per year and write uncompressed
        ds_year = xr.Dataset({
            "surface_soil_moisture": xr.concat(surf_list, dim="time"),
            "rootzone_soil_moisture": xr.concat(root_list, dim="time"),
        }).sortby("time")

        year_path = out_yearly_dir / f"gldas-2v{ver_digit}_year_{year}.nc"
        enc_fast = {
            "surface_soil_moisture": {"_FillValue": np.nan, "dtype": "float32"},
            "rootzone_soil_moisture": {"_FillValue": np.nan, "dtype": "float32"},
        }
        ds_year.to_netcdf(year_path, encoding=enc_fast)
        try: ds_year.close()
        except Exception: pass
        yearly_paths.append(year_path)
        print(f"  Wrote yearly (uncompressed): {year_path}")

    if not yearly_paths:
        print("No yearly outputs created; aborting final concat")
        return

    # Concatenate yearly into final compressed file
    final_name = f"gldas-2v{ver_digit}_processed_{start_year}_{end_year}.nc"
    final_dir = Path("output") / f"GLDAS-{version}"
    final_dir.mkdir(parents=True, exist_ok=True)
    final_path = final_dir / final_name
    print(f"Creating final combined file: {final_path}")
    ds_all = xr.open_mfdataset([str(p) for p in sorted(yearly_paths)], combine="by_coords", decode_times=False)
    ds_all = ds_all.sortby("time")
    # Apply land mask and latitude clipping
    ds_all = _get_land_mask_and_clip()(ds_all)
    encoding = {
        "surface_soil_moisture": {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
        "rootzone_soil_moisture": {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
    }
    ds_all.to_netcdf(final_path, encoding=encoding)
    try: ds_all.close()
    except Exception: pass
    print(f"✅ Final written: {final_path}")


def combine_gleam_v42a_to_single() -> None:
    """Combine GLEAM v4.2a monthly SMrz and SMs into a single NetCDF with both variables.

    - Inputs: data/GLEAM/v4.2a/monthly/SMrz/*.nc and data/GLEAM/v4.2a/monthly/SMs/*.nc
      Expected per-year files containing 12 monthly slices each; files may already be regridded.
    - Outputs: output/GLEAM/gleam_processed_<start>-<end>.nc with variables:
        surface_soil_moisture (from SMs), rootzone_soil_moisture (from SMrz)
      Units: m3 m-3
    """
    import xarray as xr
    import numpy as np
    from pathlib import Path
    from modules.soil_moisture_prep import _open_dataset_with_fallback

    base = Path("data/GLEAM/v4.2a/monthly")
    if not base.exists():
        print("GLEAM v4.2a monthly directory not found.")
        return

    src_rz = sorted((base / "SMrz").glob("*.nc"))
    src_s = sorted((base / "SMs").glob("*.nc"))
    if not src_rz or not src_s:
        print("Missing SMrz or SMs files under data/GLEAM/v4.2a/monthly")
        return

    def _extract_year(p: Path) -> int | None:
        try:
            name = p.stem
            parts = name.split("_")
            for token in parts:
                if token.isdigit() and len(token) == 4:
                    return int(token)
        except Exception:
            return None
        return None

    years = [y for y in (_extract_year(p) for p in src_rz) if y is not None]
    if not years:
        years = [1980]
    start_year, end_year = min(years), max(years)

    def _load_and_stack(files: list[Path], var_name: str) -> xr.DataArray:
        parts: list[xr.DataArray] = []
        for f in files:
            ds = _open_dataset_with_fallback(str(f))
            if var_name not in ds.data_vars:
                # Fall back to first data var if expected name missing
                if len(ds.data_vars) == 0:
                    try: ds.close()
                    except Exception: pass
                    continue
                var = list(ds.data_vars)[0]
            else:
                var = var_name
            da = ds[var]
            # Normalize dims to lat/lon
            rename_map = {}
            for d in da.dims:
                dl = d.lower()
                if dl == "latitude":
                    rename_map[d] = "lat"
                elif dl == "longitude":
                    rename_map[d] = "lon"
            if rename_map:
                da = da.rename(rename_map)
            # Create a proper monthly time coordinate if needed
            # Assume each file is one year and has 12 time slices
            y = _extract_year(f)
            if y is not None and "time" in da.dims and da.sizes.get("time", 0) in (12, 13):
                months = da.sizes["time"]
                times = [np.datetime64(f"{y:04d}-{m:02d}-15") for m in range(1, months + 1)]
                try:
                    da = da.assign_coords(time=times)
                except Exception:
                    pass
            parts.append(da)
            try: ds.close()
            except Exception: pass

        if not parts:
            raise RuntimeError(f"No data loaded for {var_name}")
        combined = xr.concat(parts, dim="time")
        combined = combined.sortby("time") if "time" in combined.dims else combined
        return combined

    print("Loading and combining GLEAM v4.2a SMs (surface) ...")
    surf_da = _load_and_stack(src_s, "SMs")
    print("Loading and combining GLEAM v4.2a SMrz (rootzone) ...")
    root_da = _load_and_stack(src_rz, "SMrz")

    surf_da.name = "surface_soil_moisture"
    root_da.name = "rootzone_soil_moisture"
    for da in (surf_da, root_da):
        da.attrs.setdefault("units", "m3 m-3")
        da.attrs.setdefault("standard_name", "volume_fraction_of_water_in_soil_layer")

    ds_out = xr.Dataset({
        "surface_soil_moisture": surf_da,
        "rootzone_soil_moisture": root_da,
    })

    out_dir = Path("output/GLEAM")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"gleam_processed_{start_year}-{end_year}.nc"
    import numpy as _np
    encoding = {
        "surface_soil_moisture": {"_FillValue": _np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
        "rootzone_soil_moisture": {"_FillValue": _np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
    }
    # Apply land mask and latitude clipping
    ds_out = _get_land_mask_and_clip()(ds_out)
    ds_out.to_netcdf(out_path, encoding=encoding)
    try: ds_out.close()
    except Exception: pass
    print(f"✅ Wrote {out_path}")


def combine_gleam_v42a_to_single_streaming() -> None:
    """Stream-combine GLEAM v4.2a monthly SMrz and SMs into one NetCDF to avoid high memory usage.

    Output: output/GLEAM/gleam_processed_<start>-<end>.nc
    Variables: surface_soil_moisture (SMs), rootzone_soil_moisture (SMrz)
    Grid: preserves input grid (assumed already regridded to 0.5° if inputs are *regridded.nc)
    """
    from pathlib import Path
    import numpy as np
    from netCDF4 import Dataset as NC
    from modules.soil_moisture_prep import _open_dataset_with_fallback

    base = Path("data/GLEAM/v4.2a/monthly")
    if not base.exists():
        print("GLEAM v4.2a monthly directory not found.")
        return

    src_rz = sorted((base / "SMrz").glob("*.nc"))
    src_s = sorted((base / "SMs").glob("*.nc"))
    if not src_rz or not src_s:
        print("Missing SMrz or SMs files under data/GLEAM/v4.2a/monthly")
        return

    def _extract_year(p: Path) -> int | None:
        try:
            name = p.stem
            parts = name.split("_")
            for token in parts:
                if token.isdigit() and len(token) == 4:
                    return int(token)
        except Exception:
            return None
        return None

    # Build year -> file maps and shared ordered years
    years_rz = { _extract_year(p): p for p in src_rz if _extract_year(p) is not None }
    years_s  = { _extract_year(p): p for p in src_s  if _extract_year(p) is not None }
    common_years = sorted(set(years_rz.keys()).intersection(years_s.keys()))
    if not common_years:
        print("No overlapping years between SMrz and SMs")
        return
    start_year, end_year = common_years[0], common_years[-1]

    # Inspect first year's files to get lat/lon/time shapes
    first_ds = _open_dataset_with_fallback(str(years_s[common_years[0]]))
    var_name_s = 'SMs' if 'SMs' in first_ds.data_vars else list(first_ds.data_vars)[0]
    da_s = first_ds[var_name_s]
    # Normalize dims to lat/lon
    rename_map = {}
    for d in da_s.dims:
        if d.lower() == 'latitude': rename_map[d] = 'lat'
        if d.lower() == 'longitude': rename_map[d] = 'lon'
    if rename_map:
        da_s = da_s.rename(rename_map)
    lat = np.asarray(da_s.coords.get('lat', da_s.coords.get('latitude')).values, dtype='float64')
    lon = np.asarray(da_s.coords.get('lon', da_s.coords.get('longitude')).values, dtype='float64')
    months_per_year = int(da_s.sizes.get('time', 12))
    first_ds.close()

    total_months = months_per_year * len(common_years)

    out_dir = Path("output/GLEAM")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"gleam_processed_{start_year}-{end_year}.nc"

    # Prepare time axis (mid-month timestamps) relative to an epoch
    epoch = np.datetime64(f"{start_year:04d}-01-01")
    time_vals = []
    for y in common_years:
        for m in range(1, months_per_year + 1):
            time_vals.append(np.datetime64(f"{y:04d}-{m:02d}-15"))
    time_vals = np.array(time_vals)
    time_days = (time_vals - epoch).astype('timedelta64[D]').astype('int64')

    # Create output NetCDF
    nc = NC(str(out_path), 'w')
    try:
        nc.createDimension('time', total_months)
        nc.createDimension('lat', lat.size)
        nc.createDimension('lon', lon.size)

        v_time = nc.createVariable('time', 'i8', ('time',))  # Use int64 to prevent overflow
        v_time.units = f"days since {start_year:04d}-01-01 00:00:00"
        v_time.calendar = "proleptic_gregorian"
        v_time[:] = time_days

        v_lat = nc.createVariable('lat', 'f8', ('lat',))
        v_lon = nc.createVariable('lon', 'f8', ('lon',))
        v_lat[:] = lat
        v_lon[:] = lon
        v_lat.units = 'degrees_north'
        v_lon.units = 'degrees_east'

        v_surf = nc.createVariable('surface_soil_moisture', 'f4', ('time','lat','lon'), zlib=True, complevel=4, fill_value=np.nan)
        v_root = nc.createVariable('rootzone_soil_moisture', 'f4', ('time','lat','lon'), zlib=True, complevel=4, fill_value=np.nan)
        v_surf.units = 'm3 m-3'
        v_root.units = 'm3 m-3'
        v_surf.standard_name = 'volume_fraction_of_water_in_soil_layer'
        v_root.standard_name = 'volume_fraction_of_water_in_soil_layer'

        # Stream write year by year
        t_idx = 0
        for y in common_years:
            ds_s = _open_dataset_with_fallback(str(years_s[y]))
            ds_rz = _open_dataset_with_fallback(str(years_rz[y]))
            name_s = 'SMs' if 'SMs' in ds_s.data_vars else list(ds_s.data_vars)[0]
            name_rz = 'SMrz' if 'SMrz' in ds_rz.data_vars else list(ds_rz.data_vars)[0]
            da_s = ds_s[name_s]
            da_rz = ds_rz[name_rz]
            # Normalize dims
            for d in list(da_s.dims):
                if d.lower() == 'latitude': da_s = da_s.rename({d:'lat'})
                if d.lower() == 'longitude': da_s = da_s.rename({d:'lon'})
            for d in list(da_rz.dims):
                if d.lower() == 'latitude': da_rz = da_rz.rename({d:'lat'})
                if d.lower() == 'longitude': da_rz = da_rz.rename({d:'lon'})
            arr_s = np.asarray(da_s.values, dtype='float32')
            arr_rz = np.asarray(da_rz.values, dtype='float32')
            # Write
            n = arr_s.shape[0]
            v_surf[t_idx:t_idx+n, :, :] = arr_s
            v_root[t_idx:t_idx+n, :, :] = arr_rz
            t_idx += n
            try:
                ds_s.close(); ds_rz.close()
            except Exception:
                pass
    finally:
        nc.close()

    print(f"✅ Wrote {out_path}")


def fast_regrid_casm() -> None:
    """Fast CASM pipeline using bilinear interpolation to eliminate streak artifacts.
    
    - Inputs: data/CASM/CASM_SM_YYYY.nc (2002-2020)
    - Single variable: CASM_soil_moisture (surface only)
    - Uses scipy bilinear interpolation to create uniform 0.5° grid
    - Eliminates white line/streak artifacts from irregular grid
    - Output: output/CASM/casm_processed_2002-2020.nc
    """
    from modules.soil_moisture_prep import process_casm_soil_moisture, _open_dataset_with_fallback
    import xarray as xr
    import numpy as np
    from pathlib import Path
    
    src_dir = Path("data/CASM")
    if not src_dir.exists():
        print("CASM data directory not found")
        return
    
    files = sorted(src_dir.glob("CASM_SM_*.nc"))
    if not files:
        print("No CASM files found")
        return
    
    print(f"Processing {len(files)} CASM files with bilinear interpolation...")
    
    # Extract year range
    years = []
    for f in files:
        try:
            year = int(f.stem.split("_")[-1])
            years.append(year)
        except Exception:
            continue
    
    start_year, end_year = min(years), max(years)
    
    yearly_outputs = []
    out_yearly_dir = Path("output/CASM_yearly")
    out_yearly_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each year individually (memory efficient)
    for f in files:
        try:
            year = int(f.stem.split("_")[-1])
        except Exception:
            print(f"Skip (cannot parse year): {f.name}")
            continue
        
        year_out = out_yearly_dir / f"casm_{year}.nc"
        if year_out.exists():
            print(f"Exists, skipping: {year_out}")
            yearly_outputs.append(year_out)
            continue
        
        print(f"Processing CASM {year} ({f.stat().st_size / 1e9:.1f} GB)...")
        
        try:
            # Load dataset
            ds = _open_dataset_with_fallback(str(f))
            
            # Add year info for proper time coordinate handling
            ds.attrs['title'] = f'CASM Soil Moisture {year}'
            
            # Process with bilinear interpolation (eliminates streaks!)
            ds_processed = process_casm_soil_moisture(ds, regrid_resolution=0.5)
            
            # Create surface and rootzone variables (CASM is surface only)
            surf_da = ds_processed['soil_moisture'].copy()
            surf_da.name = "surface_soil_moisture"
            surf_da.attrs.update({
                "units": "m3 m-3",
                "long_name": "Surface Soil Moisture",
                "standard_name": "volume_fraction_of_water_in_soil_layer",
            })
            
            # Duplicate for rootzone consistency
            root_da = surf_da.copy()
            root_da.name = "rootzone_soil_moisture"
            root_da.attrs.update({
                "units": "m3 m-3",
                "long_name": "Root Zone Soil Moisture (same as surface)",
                "standard_name": "volume_fraction_of_water_in_soil_layer",
                "note": "CASM provides surface layer only; duplicated for consistency"
            })
            
            # Create yearly dataset with both variables
            year_ds = xr.Dataset({
                "surface_soil_moisture": surf_da,
                "rootzone_soil_moisture": root_da,
            })
            
            # Add metadata
            year_ds.attrs.update({
                'title': f'CASM {year} - Bilinear Interpolated',
                'processing_method': 'scipy bilinear interpolation',
                'streak_artifacts': 'eliminated',
                'grid_type': 'uniform 0.5° × 0.5°'
            })
            
            # Write with compression
            encoding = {
                "surface_soil_moisture": {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
                "rootzone_soil_moisture": {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
            }
            year_ds.to_netcdf(year_out, encoding=encoding)
            yearly_outputs.append(year_out)
            print(f"  Wrote: {year_out}")
            
            # Clean up
            ds.close()
            ds_processed.close()
            year_ds.close()
            
            # Force garbage collection
            import gc
            gc.collect()
            
        except Exception as exc:
            print(f"Failed {f.name}: {exc}")
            continue
    
    if not yearly_outputs:
        print("No yearly outputs created")
        return
    
    # Concatenate to final file
    print(f"Combining {len(yearly_outputs)} yearly files...")
    final_dir = Path("output/CASM")
    final_dir.mkdir(parents=True, exist_ok=True)
    final_path = final_dir / f"casm_processed_{start_year}-{end_year}.nc"
    
    try:
        combined = xr.open_mfdataset(
            [str(p) for p in sorted(yearly_outputs)],
            combine='by_coords',
            decode_times=False,
            engine='netcdf4',
            parallel=False,
        )
        combined = combined.sortby('time')
        
        # Add comprehensive metadata
        combined.attrs.update({
            'title': f'CASM Soil Moisture Dataset {start_year}-{end_year} - Bilinear Interpolated',
            'description': 'Complete CASM soil moisture dataset with streak artifacts eliminated',
            'processing_method': 'scipy bilinear interpolation to 0.5° uniform grid',
            'time_coverage': f'{start_year}-{end_year}',
            'total_time_slices': len(combined.time),
            'processing_date': str(np.datetime64('today')),
            'streak_artifacts': 'eliminated',
            'grid_type': 'uniform 0.5° × 0.5°',
            'visualization_note': 'compatible with pcolormesh and all matplotlib methods'
        })
        
        # Write final compressed file
        encoding = {
            "surface_soil_moisture": {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
            "rootzone_soil_moisture": {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
        }
        # Apply land mask and latitude clipping
        combined = _get_land_mask_and_clip()(combined)
        combined.to_netcdf(final_path, encoding=encoding)
        combined.close()

        print(f"✅ Final CASM file: {final_path}")
        
        # Clean up yearly files to save space
        for p in yearly_outputs:
            try: p.unlink()
            except Exception: pass
        try: out_yearly_dir.rmdir()
        except Exception: pass
        
    except Exception as exc:
        print(f"Failed to create combined file: {exc}")
        return


def fast_regrid_somo_ml() -> None:
    """Fast SoMo_ML pipeline using chunked processing and 2x2 coarsen.
    
    - Inputs: data/SoMo_ML/SoMo.ml_v1_layer{1,2,3}_YYYY.nc (2000-2019)
    - Creates surface (layer1) and rootzone (depth-weighted average of all 3 layers)
    - Uses chunked processing for large files and 2x2 coarsen to 0.5°
    - Output: output/SoMo_ML/somo_ml_processed_2000-2019.nc
    """
    import xarray as xr
    import numpy as np
    from pathlib import Path
    
    src_dir = Path("data/SoMo_ML")
    if not src_dir.exists():
        print("SoMo_ML data directory not found")
        return
    
    # Check for layer files
    layer1_files = sorted(src_dir.glob("SoMo.ml_v1_layer1_*.nc"))
    layer2_files = sorted(src_dir.glob("SoMo.ml_v1_layer2_*.nc"))
    layer3_files = sorted(src_dir.glob("SoMo.ml_v1_layer3_*.nc"))
    
    if not layer1_files or not layer2_files or not layer3_files:
        print("Missing SoMo_ML layer files")
        return
    
    print(f"Fast processing SoMo_ML with {len(layer1_files)} years...")
    
    # Extract year range
    years = []
    for f in layer1_files:
        try:
            year = int(f.stem.split("_")[-1])
            years.append(year)
        except Exception:
            continue
    
    start_year, end_year = min(years), max(years)
    
    yearly_outputs = []
    out_yearly_dir = Path("output/SoMo_ML_yearly")
    out_yearly_dir.mkdir(parents=True, exist_ok=True)
    
    # SoMo_ML layer depths (approximate, based on typical ML soil moisture layers)
    # Assuming: layer1 = 0-10cm (surface), layer2 = 10-50cm, layer3 = 50-100cm
    layer_depths = np.array([0.10, 0.40, 0.50], dtype="float32")  # in meters
    
    for year in years:
        year_out = out_yearly_dir / f"somo_ml_{year}.nc"
        if year_out.exists():
            print(f"Exists, skipping: {year_out}")
            yearly_outputs.append(year_out)
            continue
        
        print(f"Processing SoMo_ML {year}...")
        
        # Find files for this year
        layer1_file = src_dir / f"SoMo.ml_v1_layer1_{year}.nc"
        layer2_file = src_dir / f"SoMo.ml_v1_layer2_{year}.nc"
        layer3_file = src_dir / f"SoMo.ml_v1_layer3_{year}.nc"
        
        if not all(f.exists() for f in [layer1_file, layer2_file, layer3_file]):
            print(f"  Missing files for {year}, skipping")
            continue
        
        try:
            # Open with chunking and optimized settings
            # Prefer h5netcdf with decode_times=False for speed; fall back to netcdf4
            try:
                ds1 = xr.open_dataset(
                    layer1_file,
                    chunks={"time": 90, "lat": 180, "lon": 360},
                    decode_times=False,
                    engine="h5netcdf",
                    cache=False,
                )
            except Exception:
                ds1 = xr.open_dataset(
                    layer1_file,
                    chunks={"time": 90, "lat": 180, "lon": 360},
                    decode_times=False,
                    engine="netcdf4",
                    cache=False,
                )
            try:
                ds2 = xr.open_dataset(
                    layer2_file,
                    chunks={"time": 90, "lat": 180, "lon": 360},
                    decode_times=False,
                    engine="h5netcdf",
                    cache=False,
                )
            except Exception:
                ds2 = xr.open_dataset(
                    layer2_file,
                    chunks={"time": 90, "lat": 180, "lon": 360},
                    decode_times=False,
                    engine="netcdf4",
                    cache=False,
                )
            try:
                ds3 = xr.open_dataset(
                    layer3_file,
                    chunks={"time": 90, "lat": 180, "lon": 360},
                    decode_times=False,
                    engine="h5netcdf",
                    cache=False,
                )
            except Exception:
                ds3 = xr.open_dataset(
                    layer3_file,
                    chunks={"time": 90, "lat": 180, "lon": 360},
                    decode_times=False,
                    engine="netcdf4",
                    cache=False,
                )
            
            def _coarsen_var(da, name):
                # Normalize dims
                rename_map = {}
                for d in da.dims:
                    if d.lower() in ('latitude', 'y'): rename_map[d] = 'lat'
                    elif d.lower() in ('longitude', 'x'): rename_map[d] = 'lon'
                if rename_map:
                    da = da.rename(rename_map)
                
                # Use float32 for efficiency
                try:
                    da = da.astype('float32', copy=False)
                except Exception:
                    pass
                
                # Sort coordinates
                if 'lat' in da.coords:
                    da = da.isel(lat=np.argsort(da['lat'].values))
                if 'lon' in da.coords:
                    lon_vals = da['lon'].values
                    if np.max(lon_vals) > 180:
                        lon_vals = ((lon_vals + 180) % 360) - 180
                    order_lon = np.argsort(lon_vals)
                    da = da.assign_coords(lon=lon_vals).isel(lon=order_lon)
                
                # Coarsen 2x2 (0.25° -> 0.5°)
                if 'lat' in da.dims and 'lon' in da.dims:
                    lat_size = da.sizes['lat']
                    lon_size = da.sizes['lon']
                    if lat_size % 2 == 0 and lon_size % 2 == 0:
                        da_coarse = da.coarsen(lat=2, lon=2, boundary='trim').mean(skipna=True)
                        # Assign proper coordinates
                        lat_orig = da['lat'].values
                        lon_orig = da['lon'].values
                        lat_new = lat_orig[:lat_size//2*2].reshape(-1, 2).mean(axis=1)
                        lon_new = lon_orig[:lon_size//2*2].reshape(-1, 2).mean(axis=1)
                        da_coarse = da_coarse.assign_coords(lat=lat_new, lon=lon_new)
                        return da_coarse
                return da
            
            # Process surface (layer1 = 0-10cm) - coarsen once and reuse
            layer1_c = _coarsen_var(ds1['layer1'], "layer1")
            surf_da = layer1_c
            surf_da.name = "surface_soil_moisture"
            surf_da.attrs.update({
                "units": "m3 m-3",
                "long_name": "Surface Soil Moisture (0-10 cm)",
                "standard_name": "volume_fraction_of_water_in_soil_layer",
            })
            
            # Process rootzone: compute weighted average at native res, then coarsen once
            total_depth = layer_depths.sum()  # 1.0m
            root_native = (
                layer_depths[0] * ds1['layer1'] +
                layer_depths[1] * ds2['layer2'] +
                layer_depths[2] * ds3['layer3']
            ) / total_depth
            root_da = _coarsen_var(root_native, "rootzone")
            
            root_da.name = "rootzone_soil_moisture"
            root_da.attrs.update({
                "units": "m3 m-3",
                "long_name": "Root Zone Soil Moisture (0-100 cm)",
                "standard_name": "volume_fraction_of_water_in_soil_layer",
            })
            
            # Create yearly dataset
            year_ds = xr.Dataset({
                "surface_soil_moisture": surf_da,
                "rootzone_soil_moisture": root_da,
            })
            
            # Write uncompressed for speed
            encoding = {v: {"_FillValue": np.nan, "dtype": "float32"} for v in year_ds.data_vars}
            try:
                year_ds.to_netcdf(year_out, encoding=encoding, engine="netcdf4")
            except Exception:
                year_ds.to_netcdf(year_out, encoding=encoding)
            yearly_outputs.append(year_out)
            print(f"  Wrote: {year_out}")
            
            # Cleanup
            for ds in [ds1, ds2, ds3]:
                try: ds.close()
                except Exception: pass
            try: year_ds.close()
            except Exception: pass
            
        except Exception as exc:
            print(f"Failed {year}: {exc}")
            continue
    
    if not yearly_outputs:
        print("No yearly outputs created")
        return
    
    # Concatenate to final file
    print(f"Combining {len(yearly_outputs)} yearly files...")
    final_dir = Path("output/SoMo_ML")
    final_dir.mkdir(parents=True, exist_ok=True)
    final_path = final_dir / f"somo_ml_processed_{start_year}-{end_year}.nc"
    
    try:
        combined = xr.open_mfdataset(
            [str(p) for p in sorted(yearly_outputs)],
            combine='by_coords',
            decode_times=False,
            engine='netcdf4',
            parallel=False,
        )
        combined = combined.sortby('time')
        
        # Fix longitude monotonicity issues if needed
        if 'lon' in combined.coords:
            lon_vals = combined['lon'].values
            if not np.all(np.diff(lon_vals) > 0):
                print("  Fixing non-monotonic longitude coordinates...")
                lon_order = np.argsort(lon_vals)
                combined = combined.isel(lon=lon_order)
        
        # Write final compressed file
        # Apply land mask and latitude clipping
        combined = _get_land_mask_and_clip()(combined)
        encoding = {
            v: {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4}
            for v in combined.data_vars
        }
        try:
            combined.to_netcdf(final_path, encoding=encoding, engine='netcdf4')
        except Exception:
            combined.to_netcdf(final_path, encoding=encoding)
        try: combined.close()
        except Exception: pass

        print(f"✅ Final SoMo_ML file: {final_path}")
        
        # Cleanup yearly files
        for p in yearly_outputs:
            try: p.unlink()
            except Exception: pass
        try: out_yearly_dir.rmdir()
        except Exception: pass
        
    except Exception as exc:
        print(f"Failed to create combined file: {exc}")
        # Try alternative approach: load each file individually and concat
        try:
            print("  Attempting alternative concatenation approach...")
            yearly_datasets = []
            for p in sorted(yearly_outputs):
                ds = xr.open_dataset(p, decode_times=True)
                # Fix coordinates in each dataset
                if 'lon' in ds.coords:
                    lon_vals = ds['lon'].values
                    if not np.all(np.diff(lon_vals) > 0):
                        lon_order = np.argsort(lon_vals)
                        ds = ds.isel(lon=lon_order)
                yearly_datasets.append(ds)
            
            combined_alt = xr.concat(yearly_datasets, dim='time').sortby('time')
            combined_alt = _get_land_mask_and_clip()(combined_alt)
            combined_alt.to_netcdf(final_path, encoding=encoding)
            
            for ds in yearly_datasets:
                try: ds.close()
                except Exception: pass
            try: combined_alt.close()
            except Exception: pass
            
            print(f"✅ Final SoMo_ML file (alternative method): {final_path}")
            
            # Cleanup yearly files
            for p in yearly_outputs:
                try: p.unlink()
                except Exception: pass
            try: out_yearly_dir.rmdir()
            except Exception: pass
            
        except Exception as exc2:
            print(f"Alternative concatenation also failed: {exc2}")


def fast_regrid_esa_cci() -> None:
    """Fast ESA-CCI pipeline to create a single combined file.
    
    - Inputs: data/ESA_CCI/ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED-*.nc (1978-2022)
    - Creates surface_soil_moisture and rootzone_soil_moisture (both from surface data)
    - Aggregates daily files to monthly means, regrids to 0.5°
    - Output: output/ESA_CCI/esa-cci_processed_1978-2022.nc
    """
    import xarray as xr
    import numpy as np
    from pathlib import Path
    from collections import defaultdict
    import calendar
    from modules.soil_moisture_prep import process_root_zone_soil_moisture, _open_dataset_with_fallback
    
    src_dir = Path("data/ESA_CCI")
    if not src_dir.exists():
        print("ESA-CCI data directory not found")
        return
    
    # Get all daily files and group by year-month
    daily_files = sorted([f for f in src_dir.glob("ESACCI-SOILMOISTURE-*.nc") if f.is_file()])
    if not daily_files:
        print("No ESA-CCI files found")
        return
    
    print(f"Processing {len(daily_files)} ESA-CCI daily files...")
    
    # Group files by year-month
    monthly_groups = defaultdict(list)
    for f in daily_files:
        try:
            # Extract date from filename: ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED-YYYYMMDDHHMMSS-fv08.1.nc
            parts = f.stem.split('-')
            date_part = parts[5]  # YYYYMMDDHHMMSS
            year_month = date_part[:6]  # YYYYMM
            monthly_groups[year_month].append(f)
        except (IndexError, ValueError):
            continue
    
    print(f"Processing {len(monthly_groups)} months of data...")
    
    # Process each month to create monthly means
    monthly_datasets = []
    
    for year_month, files in sorted(monthly_groups.items()):
        year = int(year_month[:4])
        month = int(year_month[4:6])
        
        if year < 1980 or year > 2022:  # Skip partial 1978-1979 and limit to 2022
            continue
            
        print(f"Processing {year}-{month:02d}: {len(files)} daily files")
        
        try:
            # Load and combine daily files for this month
            daily_datasets = []
            for f in files:
                try:
                    ds = _open_dataset_with_fallback(str(f))
                    if 'sm' in ds.data_vars:
                        daily_datasets.append(ds)
                    else:
                        ds.close()
                except Exception:
                    continue
            
            if not daily_datasets:
                print(f"  No valid files for {year}-{month:02d}")
                continue
            
            # Combine daily files and compute monthly mean
            month_ds = xr.concat(daily_datasets, dim='time').mean(dim='time', keep_attrs=True)
            
            # Close daily datasets
            for ds in daily_datasets:
                try: ds.close()
                except Exception: pass
            
            # Process with regridding (ESA-CCI sm is already surface soil moisture)
            out_ds = process_root_zone_soil_moisture(
                ds_sm=month_ds.to_dataset() if hasattr(month_ds, 'to_dataset') else month_ds,
                layer_names=['sm'],
                from_layers=False,
                convert_to_volumetric=False,  # ESA-CCI is already volumetric
                regrid_resolution=0.5,
                prefer_coarsen=True,
            )
            
            # Extract the regridded surface moisture
            surf_da = list(out_ds.data_vars.values())[0]
            surf_da.name = "surface_soil_moisture"
            surf_da.attrs.update({
                "units": "m3 m-3",
                "long_name": "Surface Soil Moisture (0-5 cm)",
                "standard_name": "volume_fraction_of_water_in_soil_layer",
            })
            
            # Create rootzone as copy of surface (ESA-CCI is surface-only)
            root_da = surf_da.copy()
            root_da.name = "rootzone_soil_moisture"
            root_da.attrs.update({
                "units": "m3 m-3",
                "long_name": "Surface Soil Moisture (0-5 cm, used as rootzone proxy)",
                "standard_name": "volume_fraction_of_water_in_soil_layer",
                "note": "ESA-CCI provides surface-only data; rootzone is duplicate of surface",
            })
            
            # Add time coordinate (mid-month timestamp)
            time_stamp = np.datetime64(f"{year:04d}-{month:02d}-15")
            if "time" not in surf_da.dims:
                surf_da = surf_da.expand_dims({"time": [time_stamp]})
                root_da = root_da.expand_dims({"time": [time_stamp]})
            else:
                surf_da = surf_da.assign_coords(time=[time_stamp])
                root_da = root_da.assign_coords(time=[time_stamp])
            
            # Create monthly dataset
            month_final = xr.Dataset({
                "surface_soil_moisture": surf_da,
                "rootzone_soil_moisture": root_da,
            })
            
            monthly_datasets.append(month_final)
            
            try: month_ds.close()
            except Exception: pass
            try: out_ds.close()
            except Exception: pass
            
        except Exception as exc:
            print(f"  Failed {year}-{month:02d}: {exc}")
            continue
    
    if not monthly_datasets:
        print("No monthly datasets created")
        return
    
    print(f"Combining {len(monthly_datasets)} monthly datasets...")
    
    # Concatenate all monthly datasets
    combined = xr.concat(monthly_datasets, dim='time').sortby('time')
    
    # Close monthly datasets
    for ds in monthly_datasets:
        try: ds.close()
        except Exception: pass
    
    # Add global metadata
    combined.attrs.update({
        "title": "ESA-CCI Soil Moisture (regridded 0.5 degrees)",
        "temporal_coverage": "1980-2022",
        "spatial_coverage": "Global",
        "spatial_resolution": "0.5 degrees", 
        "variables": "surface_soil_moisture (0-5cm), rootzone_soil_moisture (0-5cm, same as surface)",
        "units": "m3 m-3 (volumetric fraction)",
        "source": "ESA-CCI Soil Moisture v08.1 COMBINED product",
        "note": "Daily files aggregated to monthly means, regridded from 0.25° to 0.5°",
    })
    
    # Save final combined file
    final_dir = Path("output/ESA_CCI")
    final_dir.mkdir(parents=True, exist_ok=True)
    final_path = final_dir / "esa-cci_processed_1980-2022.nc"
    
    print(f"Writing final combined file: {final_path}")
    encoding = {
        "surface_soil_moisture": {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
        "rootzone_soil_moisture": {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
    }
    
    # Apply land mask and latitude clipping
    combined = _get_land_mask_and_clip()(combined)
    combined.to_netcdf(final_path, encoding=encoding)
    try: combined.close()
    except Exception: pass

    print(f"✅ Final ESA-CCI file: {final_path}")
    file_size = final_path.stat().st_size / (1024**2)
    print(f"   File size: {file_size:.1f} MB")


def fast_regrid_fldas() -> None:
    """Fast FLDAS pipeline: year-wise processing with 5x5 coarsen from 0.1° to 0.5°.

    - Creates surface_soil_moisture (0-10cm) and rootzone_soil_moisture (0-200cm) 
    - Coarsens 0.1° -> 0.5° via 5x5 block mean (no unit conversion needed - already m³/m³)
    - Handles X/Y coordinate naming (converts to lon/lat)
    - Final filename: fldas_processed_1982_2025.nc
    """
    from modules.soil_moisture_prep import _open_dataset_with_fallback
    import xarray as xr
    import numpy as np
    from pathlib import Path

    src_dir = Path("data/FLDAS")
    if not src_dir.exists():
        print("FLDAS data directory not found: data/FLDAS")
        return

    out_yearly_dir = Path("output/FLDAS_yearly")
    out_yearly_dir.mkdir(parents=True, exist_ok=True)

    # Helper: standardize coordinates and coarsen 5x5 for FLDAS
    def _prepare_and_coarsen_fldas(da: xr.DataArray) -> xr.DataArray:
        # Normalize dims: X -> lon, Y -> lat
        dim_map = {}
        for d in da.dims:
            if d == "X":
                dim_map[d] = "lon"
            elif d == "Y":
                dim_map[d] = "lat"
        if dim_map:
            da = da.rename(dim_map)

        # Normalize lon to [-180, 180] and ensure ascending order
        if "lon" in da.coords:
            lon = np.asarray(da["lon"].values, dtype="float64")
            if np.nanmax(lon) > 180.0:
                lon = ((lon + 180.0) % 360.0) - 180.0
            order_lon = np.argsort(lon)
            da = da.assign_coords(lon=lon).isel(lon=order_lon)
        
        # Ensure ascending lat
        if "lat" in da.coords:
            lat = np.asarray(da["lat"].values, dtype="float64")
            order_lat = np.argsort(lat)
            da = da.isel(lat=order_lat)

        # Coarsen 5x5 (0.1° -> 0.5°) with trim boundary
        if "lat" in da.dims and "lon" in da.dims:
            da_coarse = da.coarsen(lat=5, lon=5, boundary="trim").mean(skipna=True)
            
            # Assign proper coordinates for reproducibility
            lat_vals = da["lat"].values
            lon_vals = da["lon"].values
            nlat = len(lat_vals) // 5
            nlon = len(lon_vals) // 5
            lat_new = lat_vals[:nlat*5].reshape(nlat, 5).mean(axis=1)
            lon_new = lon_vals[:nlon*5].reshape(nlon, 5).mean(axis=1)
            da_coarse = da_coarse.assign_coords(lat=lat_new, lon=lon_new)
            return da_coarse
        
        return da

    yearly_paths = []

    # Extract year range from files
    files = sorted([f for f in src_dir.iterdir() if f.is_file() and f.suffix.lower() == ".nc"])
    if not files:
        print("No FLDAS files found")
        return
    
    # Parse years from filenames
    years = set()
    for f in files:
        try:
            # FLDAS_NOAH01_C_GL_M.A198201.001.nc -> A198201
            parts = f.stem.split(".")
            date_part = parts[1]  # A198201
            year = int(date_part[1:5])  # 1982
            years.add(year)
        except Exception:
            continue
    
    start_year, end_year = min(years), max(years)
    print(f"Processing FLDAS for {len(years)} years: {start_year}-{end_year}")

    for year in sorted(years):
        # Collect monthly files for the year
        year_files = [f for f in files if f"A{year}" in f.name]
        if not year_files:
            continue
        
        print(f"Fast processing FLDAS {year} with {len(year_files)} files...")

        surf_list = []
        root_list = []
        times = []

        for f in year_files:
            # Parse YYYYMM from filename
            try:
                stem = f.stem
                parts = stem.split(".")
                date_token = [p for p in parts if p.startswith("A") and len(p) >= 7][0]
                y = int(date_token[1:5]); m = int(date_token[5:7])
                ts = np.datetime64(f"{y:04d}-{m:02d}-15")
            except Exception:
                print(f"  Skip (cannot parse date): {f.name}")
                continue

            try:
                ds = _open_dataset_with_fallback(str(f))
            except Exception as exc:
                print(f"  Skip (open failed): {f.name}: {exc}")
                continue

            # Required FLDAS variables (similar to GLDAS but with different names)
            needed = [
                "SoilMoi00_10cm_tavg",    # 0-10cm
                "SoilMoi10_40cm_tavg",    # 10-40cm  
                "SoilMoi40_100cm_tavg",   # 40-100cm
                "SoilMoi100_200cm_tavg",  # 100-200cm
            ]
            if any(v not in ds.data_vars for v in needed):
                try: ds.close()
                except Exception: pass
                print(f"  Skip (missing variables) in {f.name}")
                continue

            # Surface (0-10 cm) - already in m³/m³, no unit conversion needed
            surf_raw = ds["SoilMoi00_10cm_tavg"].astype("float32")
            surf_c = _prepare_and_coarsen_fldas(surf_raw)
            
            # Rootzone (0-200 cm) - depth-weighted average (already in m³/m³)
            depths = np.array([0.10, 0.30, 0.60, 1.00], dtype="float32")
            rz_raw = (
                ds["SoilMoi00_10cm_tavg"] * depths[0]
                + ds["SoilMoi10_40cm_tavg"] * depths[1]
                + ds["SoilMoi40_100cm_tavg"] * depths[2]
                + ds["SoilMoi100_200cm_tavg"] * depths[3]
            ) / depths.sum()
            rz_c = _prepare_and_coarsen_fldas(rz_raw.astype("float32"))

            try: ds.close()
            except Exception: pass

            # Add standardized attributes
            surf_c.name = "surface_soil_moisture"
            rz_c.name = "rootzone_soil_moisture"
            surf_c.attrs.update({
                "units": "m3 m-3",
                "long_name": "Surface Soil Moisture (0-10 cm)",
                "standard_name": "volume_fraction_of_water_in_soil_layer",
            })
            rz_c.attrs.update({
                "units": "m3 m-3",
                "long_name": "Root Zone Soil Moisture (0-200 cm)",
                "standard_name": "volume_fraction_of_water_in_soil_layer",
            })

            # Ensure time dimension
            if "time" not in surf_c.dims:
                surf_c = surf_c.expand_dims({"time": [ts]})
            else:
                surf_c = surf_c.assign_coords(time=[ts])
            if "time" not in rz_c.dims:
                rz_c = rz_c.expand_dims({"time": [ts]})
            else:
                rz_c = rz_c.assign_coords(time=[ts])

            surf_list.append(surf_c)
            root_list.append(rz_c)
            times.append(ts)

        if not surf_list:
            print(f"  No valid months for {year}")
            continue

        # Concatenate per year and write uncompressed
        ds_year = xr.Dataset({
            "surface_soil_moisture": xr.concat(surf_list, dim="time"),
            "rootzone_soil_moisture": xr.concat(root_list, dim="time"),
        }).sortby("time")

        year_path = out_yearly_dir / f"fldas_year_{year}.nc"
        enc_fast = {
            "surface_soil_moisture": {"_FillValue": np.nan, "dtype": "float32"},
            "rootzone_soil_moisture": {"_FillValue": np.nan, "dtype": "float32"},
        }
        ds_year.to_netcdf(year_path, encoding=enc_fast)
        try: ds_year.close()
        except Exception: pass
        yearly_paths.append(year_path)
        print(f"  Wrote yearly (uncompressed): {year_path}")

    if not yearly_paths:
        print("No yearly outputs created; aborting final concat")
        return

    # Concatenate yearly into final compressed file
    final_name = f"fldas_processed_{start_year}_{end_year}.nc"
    final_dir = Path("output") / "FLDAS"
    final_dir.mkdir(parents=True, exist_ok=True)
    final_path = final_dir / final_name
    print(f"Creating final combined file: {final_path}")
    ds_all = xr.open_mfdataset([str(p) for p in sorted(yearly_paths)], combine="by_coords", decode_times=False)
    ds_all = ds_all.sortby("time")
    
    # Add metadata
    ds_all.attrs.update({
        "title": "FLDAS Regridded Soil Moisture",
        "source": "FLDAS monthly data",
        "processing": "Regridded from 0.1° to 0.5° using 5x5 block mean",
        "units": "m3 m-3 (volumetric soil moisture)",
        "temporal_coverage": f"{start_year}-{end_year}",
        "spatial_resolution": "0.5 degrees",
        "variables": "surface_soil_moisture (0-10cm), rootzone_soil_moisture (0-200cm)",
    })
    
    encoding = {
        "surface_soil_moisture": {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
        "rootzone_soil_moisture": {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
    }
    # Apply land mask and latitude clipping
    ds_all = _get_land_mask_and_clip()(ds_all)
    ds_all.to_netcdf(final_path, encoding=encoding)
    try: ds_all.close()
    except Exception: pass
    print(f"✅ Final written: {final_path}")


def fast_regrid_smap_l3_yearwise(year: int) -> None:
    """Process SMAP L3 data for a single year using fast memory-efficient approach.
    
    - Daily files → monthly composites
    - EASE grid (406×964) → 0.5° regular grid (360×720)
    - Quality filtering with retrieval_qual_flag
    - Surface only (duplicate for rootzone)
    - Units already in m³/m³
    """
    import xarray as xr
    import numpy as np
    import pandas as pd
    import h5py
    from pathlib import Path
    
    data_dir = Path(f"data/SMAP_L3")
    output_dir = Path("output/SMAP_L3_yearly")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all files for this year
    pattern = f"SMAP_L3_SM_P_{year}*.h5"
    files = sorted(data_dir.glob(pattern))
    
    if not files:
        print(f"No SMAP L3 files found for {year}")
        return
    
    print(f"Processing SMAP L3 for {year} with {len(files)} files...")
    
    # Create target 0.5° grid
    target_lon = np.arange(-179.75, 180, 0.5)
    target_lat = np.arange(-89.75, 90, 0.5)
    
    # Process monthly to avoid memory issues
    monthly_results = []
    
    for month in range(1, 13):
        month_files = [f for f in files if f.stem.split('_')[4][4:6] == f"{month:02d}"]
        
        if not month_files:
            continue
        
        print(f"  Processing {len(month_files)} files for {year}-{month:02d}...")
        
        # Accumulator arrays for the month
        sum_grid = np.zeros((len(target_lat), len(target_lon)), dtype=np.float64)
        count_grid = np.zeros((len(target_lat), len(target_lon)), dtype=np.int32)
        
        # Process each daily file
        for file_path in month_files:
            try:
                with h5py.File(file_path, 'r') as f:
                    # Get AM group (primary retrieval)
                    am_group = f['Soil_Moisture_Retrieval_Data_AM']
                    
                    # Extract data
                    sm_data = am_group['soil_moisture'][:]
                    lat_data = am_group['latitude'][:]
                    lon_data = am_group['longitude'][:]
                    qual_flag = am_group['retrieval_qual_flag'][:]
                    
                    # Quality filtering: keep only good retrievals (flag = 0)
                    # Also filter fill values and invalid data
                    valid_mask = (qual_flag == 0) & (sm_data != -9999.0) & \
                                 (sm_data >= 0.02) & (sm_data <= 0.5) & \
                                 (~np.isnan(sm_data))
                    
                    # Get valid points
                    valid_indices = np.where(valid_mask)
                    
                    if len(valid_indices[0]) == 0:
                        continue
                    
                    # Map each valid EASE grid point to nearest 0.5° grid cell
                    for i in range(len(valid_indices[0])):
                        idx_y = valid_indices[0][i]
                        idx_x = valid_indices[1][i]
                        
                        lat_val = lat_data[idx_y, idx_x]
                        lon_val = lon_data[idx_y, idx_x]
                        sm_val = sm_data[idx_y, idx_x]
                        
                        # Skip invalid coordinates
                        if np.isnan(lat_val) or np.isnan(lon_val):
                            continue
                        
                        # Find nearest grid cell
                        lat_idx = np.argmin(np.abs(target_lat - lat_val))
                        lon_idx = np.argmin(np.abs(target_lon - lon_val))
                        
                        # Accumulate
                        sum_grid[lat_idx, lon_idx] += sm_val
                        count_grid[lat_idx, lon_idx] += 1
                        
            except Exception as e:
                print(f"    Error processing {file_path.name}: {e}")
                continue
        
        # Create monthly mean where we have observations
        month_mean = np.full((len(target_lat), len(target_lon)), np.nan, dtype=np.float32)
        valid_cells = count_grid > 0
        month_mean[valid_cells] = sum_grid[valid_cells] / count_grid[valid_cells]
        
        # Create dataset for this month
        time_val = pd.Timestamp(f"{year}-{month:02d}-15")
        
        ds_month = xr.Dataset({
            "surface_soil_moisture": (["time", "lat", "lon"], month_mean[np.newaxis, :, :]),
            "rootzone_soil_moisture": (["time", "lat", "lon"], month_mean[np.newaxis, :, :]),  # Duplicate
            "observation_count": (["time", "lat", "lon"], count_grid[np.newaxis, :, :])
        }, coords={
            "time": [time_val],
            "lat": target_lat,
            "lon": target_lon
        })
        
        # Add attributes
        ds_month["surface_soil_moisture"].attrs = {
            "units": "m^3/m^3",
            "long_name": "Surface soil moisture (0-5 cm)",
            "source": "SMAP L3 AM retrievals"
        }
        ds_month["rootzone_soil_moisture"].attrs = {
            "units": "m^3/m^3", 
            "long_name": "Root zone soil moisture (duplicate of surface)",
            "source": "SMAP L3 AM retrievals (surface only)"
        }
        ds_month["observation_count"].attrs = {
            "long_name": "Number of valid observations per grid cell",
            "description": "Count of quality-filtered SMAP observations"
        }
        
        # Global attributes
        ds_month.attrs = {
            "source": "SMAP L3 daily files",
            "processing": "Quality-filtered monthly composites",
            "grid": "0.5 degree regular lat/lon",
            "quality_criteria": "retrieval_qual_flag==0, 0.02<=SM<=0.5"
        }
        
        monthly_results.append(ds_month)
        
        print(f"    Processed {year}-{month:02d}: {np.sum(valid_cells)} grid cells with data")
    
    # Combine all months
    if monthly_results:
        ds_year = xr.concat(monthly_results, dim="time")
        
        # Save yearly file
        yearly_file = output_dir / f"smap_l3_year_{year}.nc"
        encoding = {
            "surface_soil_moisture": {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
            "rootzone_soil_moisture": {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
            "observation_count": {"dtype": "int16", "zlib": True, "complevel": 4}
        }
        ds_year.to_netcdf(yearly_file, encoding=encoding)
        print(f"  Wrote yearly file: {yearly_file}")
        
        # Clean up
        ds_year.close()
        for ds in monthly_results:
            ds.close()


def process_smap_l3_all() -> None:
    """Process all available SMAP L3 data and combine into a single file."""
    import xarray as xr
    from pathlib import Path
    import numpy as np
    
    data_dir = Path("data/SMAP_L3")
    output_dir = Path("output/SMAP_L3_yearly")
    final_dir = Path("output/SMAP_L3")
    final_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all unique years in the data
    years = set()
    for f in data_dir.glob("SMAP_L3_SM_P_*.h5"):
        year = int(f.stem.split('_')[4][:4])
        years.add(year)
    
    if not years:
        print("No SMAP L3 data found")
        return
    
    start_year = min(years)
    end_year = max(years)
    
    print(f"Processing SMAP L3 for years {start_year}-{end_year}...")
    
    # Process each year
    yearly_files = []
    for year in sorted(years):
        fast_regrid_smap_l3_yearwise(year)
        yearly_file = output_dir / f"smap_l3_year_{year}.nc"
        if yearly_file.exists():
            yearly_files.append(yearly_file)
    
    if not yearly_files:
        print("No yearly files created")
        return
    
    # Combine all years
    print(f"\nCombining {len(yearly_files)} yearly files...")
    
    # Use open_mfdataset for efficient concatenation
    ds_all = xr.open_mfdataset(
        yearly_files, 
        concat_dim="time", 
        combine="nested",
        decode_times=True
    )
    
    # Sort by time to ensure proper temporal order
    ds_all = ds_all.sortby('time')
    
    # Final output path
    final_path = final_dir / f"smap_l3_processed_{start_year}-{end_year}.nc"
    
    # Save with compression
    encoding = {
        "surface_soil_moisture": {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
        "rootzone_soil_moisture": {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
        "observation_count": {"dtype": "int16", "zlib": True, "complevel": 4}
    }
    
    # Apply land mask and latitude clipping
    ds_all = _get_land_mask_and_clip()(ds_all)
    ds_all.to_netcdf(final_path, encoding=encoding)
    ds_all.close()

    print(f"✅ Final written: {final_path}")

    # Optionally clean up yearly files
    # for f in yearly_files:
    #     f.unlink()


def stream_regrid_gleam_lowmem() -> None:
    """Low-memory GLEAM pipeline that combines SMrz and SMs into a single file.

    Strategy:
    - Process year-by-year GLEAM v4.2a monthly files (already monthly resolution)
    - Combine SMrz (rootzone) and SMs (surface) variables
    - Regrid from native to 0.5° using 2x2 coarsen or interpolation
    - Stream results directly to final file

    Output: output/GLEAM/gleam_processed_1980-2024.nc
    Variables: surface_soil_moisture (SMs), rootzone_soil_moisture (SMrz) (monthly, m3 m-3)
    Grid: 0.5° global grid
    """
    import xarray as xr
    import numpy as np
    from pathlib import Path
    from netCDF4 import Dataset as NC

    # Check for GLEAM data
    smrz_dir = Path("data/GLEAM/v4.2a/monthly/SMrz")
    sms_dir = Path("data/GLEAM/v4.2a/monthly/SMs")
    
    if not smrz_dir.exists() or not sms_dir.exists():
        print("GLEAM v4.2a monthly data directories not found")
        return
    
    smrz_files = sorted(smrz_dir.glob("*.nc"))
    sms_files = sorted(sms_dir.glob("*.nc"))
    
    if not smrz_files or not sms_files:
        print("No GLEAM files found")
        return
    
    print(f"Found {len(smrz_files)} SMrz and {len(sms_files)} SMs files")
    
    # Extract years from filenames
    def extract_year(filepath):
        try:
            # SMrz_1980_GLEAM_v4.2a_MO.nc -> 1980
            parts = filepath.stem.split('_')
            return int(parts[1])
        except:
            return None
    
    smrz_years = {extract_year(f): f for f in smrz_files if extract_year(f)}
    sms_years = {extract_year(f): f for f in sms_files if extract_year(f)}
    common_years = sorted(set(smrz_years.keys()).intersection(sms_years.keys()))
    
    if not common_years:
        print("No overlapping years between SMrz and SMs")
        return
    
    start_year, end_year = min(common_years), max(common_years)
    print(f"Processing {len(common_years)} years: {start_year}-{end_year}")
    
    # Get target grid from first file
    sample_file = smrz_years[common_years[0]]
    ds_sample = xr.open_dataset(sample_file, decode_times=False)
    try:
        # Determine variable name
        var_names = [v for v in ds_sample.data_vars if v not in ['time', 'lat', 'lon', 'latitude', 'longitude']]
        var_name = var_names[0] if var_names else 'SMrz'
        
        da_sample = ds_sample[var_name]
        
        # Normalize dimensions
        rename_map = {}
        for d in da_sample.dims:
            if d.lower() in ("latitude", "y"): rename_map[d] = "lat"
            elif d.lower() in ("longitude", "x"): rename_map[d] = "lon"
        if rename_map:
            da_sample = da_sample.rename(rename_map)
        
        # Sort coordinates
        if "lat" in da_sample.coords:
            da_sample = da_sample.isel(lat=np.argsort(da_sample["lat"].values))
        if "lon" in da_sample.coords:
            lon_vals = da_sample["lon"].values
            if np.max(lon_vals) > 180:
                lon_vals = ((lon_vals + 180) % 360) - 180
            da_sample = da_sample.assign_coords(lon=np.sort(lon_vals))
        
        # Check if we need to coarsen (if resolution is finer than 0.5°)
        lat_res = np.median(np.abs(np.diff(da_sample["lat"].values)))
        lon_res = np.median(np.abs(np.diff(da_sample["lon"].values)))
        
        if lat_res < 0.4 and lon_res < 0.4:  # Need to coarsen
            # Calculate correct coarsening factors to reach 0.5° resolution
            lat_coarsen_factor = max(1, int(round(0.5 / lat_res)))
            lon_coarsen_factor = max(1, int(round(0.5 / lon_res)))
            
            da_coarse = da_sample.isel(time=0).coarsen(
                lat=lat_coarsen_factor, lon=lon_coarsen_factor, boundary="trim"
            ).mean()
            lat_target = da_coarse["lat"].values
            lon_target = da_coarse["lon"].values
            needs_coarsen = True
            coarsen_factor = max(lat_coarsen_factor, lon_coarsen_factor)
            print(f"Using {lat_coarsen_factor}×{lon_coarsen_factor} coarsening to reach 0.5° resolution")
        else:
            lat_target = da_sample["lat"].values
            lon_target = da_sample["lon"].values  
            needs_coarsen = False
            coarsen_factor = 1
            
        print(f"Target grid: {len(lat_target)} x {len(lon_target)}, coarsen={needs_coarsen}")
        
    finally:
        ds_sample.close()

    # Prepare output file
    out_dir = Path("output/GLEAM")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"gleam_processed_{start_year}-{end_year}.nc"
    if out_path.exists():
        out_path.unlink()

    print(f"Creating streaming output: {out_path}")
    nc = NC(str(out_path), "w")
    try:
        # Create dimensions
        total_months = len(common_years) * 12
        nc.createDimension("time", total_months)
        nc.createDimension("lat", len(lat_target))
        nc.createDimension("lon", len(lon_target))

        # Create variables
        v_time = nc.createVariable("time", "i8", ("time",))  # Use int64 to prevent overflow
        v_time.units = f"days since {start_year}-01-01 00:00:00"
        v_time.calendar = "proleptic_gregorian"
        
        v_lat = nc.createVariable("lat", "f8", ("lat",))
        v_lon = nc.createVariable("lon", "f8", ("lon",))
        v_lat[:] = lat_target
        v_lon[:] = lon_target
        v_lat.units = "degrees_north"
        v_lon.units = "degrees_east"

        v_surf = nc.createVariable(
            "surface_soil_moisture", "f4", ("time", "lat", "lon"), 
            zlib=True, complevel=4, fill_value=np.nan
        )
        v_root = nc.createVariable(
            "rootzone_soil_moisture", "f4", ("time", "lat", "lon"),
            zlib=True, complevel=4, fill_value=np.nan
        )
        
        v_surf.units = "m3 m-3"
        v_root.units = "m3 m-3"
        v_surf.long_name = "Surface Soil Moisture"
        v_root.long_name = "Root Zone Soil Moisture"
        v_surf.standard_name = "volume_fraction_of_water_in_soil_layer"
        v_root.standard_name = "volume_fraction_of_water_in_soil_layer"

        # Global attributes
        nc.title = "GLEAM v4.2a Soil Moisture (regridded 0.5 degrees)"
        nc.temporal_coverage = f"{start_year}-{end_year}"
        nc.spatial_coverage = "Global"
        nc.spatial_resolution = "0.5 degrees"
        nc.source = "GLEAM v4.2a monthly products"

        # Process year by year
        t_idx = 0
        epoch = np.datetime64(f"{start_year}-01-01")
        
        def process_file(filepath, needs_coarsen, coarsen_factor):
            """Process a GLEAM file and return regridded monthly data"""
            ds = xr.open_dataset(filepath, decode_times=False)
            try:
                var_names = [v for v in ds.data_vars if v not in ['time', 'lat', 'lon', 'latitude', 'longitude']]
                var_name = var_names[0] if var_names else list(ds.data_vars)[0]
                da = ds[var_name]
                
                # Normalize dims
                rename_map = {}
                for d in da.dims:
                    if d.lower() in ("latitude", "y"): rename_map[d] = "lat"
                    elif d.lower() in ("longitude", "x"): rename_map[d] = "lon"
                if rename_map:
                    da = da.rename(rename_map)
                
                # Sort coords
                if "lat" in da.coords:
                    da = da.isel(lat=np.argsort(da["lat"].values))
                if "lon" in da.coords:
                    lon_vals = da["lon"].values
                    if np.max(lon_vals) > 180:
                        lon_vals = ((lon_vals + 180) % 360) - 180
                    order = np.argsort(lon_vals)
                    da = da.assign_coords(lon=lon_vals).isel(lon=order)
                
                # Coarsen if needed using correct factor
                if needs_coarsen and {"lat", "lon"} <= set(da.dims):
                    da = da.coarsen(lat=coarsen_factor, lon=coarsen_factor, boundary="trim").mean(skipna=True)
                
                return da.astype("float32").values
            finally:
                ds.close()
        
        for year in sorted(common_years):
            print(f"Processing year {year}...")
            
            if year not in smrz_years or year not in sms_years:
                print(f"  Missing files for {year}, skipping")
                continue
            
            try:
                # Process both files for this year
                smrz_data = process_file(smrz_years[year], needs_coarsen, coarsen_factor)  # (12, lat, lon)
                sms_data = process_file(sms_years[year], needs_coarsen, coarsen_factor)    # (12, lat, lon)
                
                # Write 12 months for this year
                for month in range(12):
                    time_val = np.datetime64(f"{year:04d}-{month+1:02d}-15")
                    days_since = int((time_val - epoch).astype("timedelta64[D]").astype("int64"))
                    v_time[t_idx] = days_since
                    v_surf[t_idx, :, :] = sms_data[month, :, :]
                    v_root[t_idx, :, :] = smrz_data[month, :, :]
                    t_idx += 1
                
                if t_idx % 24 == 0:
                    nc.sync()
                    print(f"  Wrote {t_idx} months through {year}")
                    
            except Exception as e:
                print(f"  Error processing {year}: {e}")
                continue
        
        nc.sync()
        print(f"✅ Streaming GLEAM complete: {out_path}")
        print(f"   Total months written: {t_idx}")
        
    finally:
        nc.close()


def stream_regrid_somo_ml_lowmem() -> None:
    """Low-memory SoMo_ML pipeline that aggregates daily to monthly and streams results.

    Strategy:
    - Process each year's 3 layer files (daily resolution)
    - Aggregate daily to monthly means after coarsening to 0.5°
    - Stream monthly results directly to final file
    - Create surface (layer1) and rootzone (weighted avg of 3 layers)

    Output: output/SoMo_ML/somo_ml_processed_2000-2019.nc
    Variables: surface_soil_moisture, rootzone_soil_moisture (monthly, m3 m-3)
    Grid: 0.5° global grid via 2x2 coarsen from native 0.25°
    """
    import xarray as xr
    import numpy as np
    from pathlib import Path
    from netCDF4 import Dataset as NC
    import calendar

    src_dir = Path("data/SoMo_ML")
    if not src_dir.exists():
        print("SoMo_ML data directory not found")
        return

    # Discover years available
    layer1_files = sorted(src_dir.glob("SoMo.ml_v1_layer1_*.nc"))
    if not layer1_files:
        print("No SoMo_ML layer1 files found")
        return
    
    years = []
    for f in layer1_files:
        try:
            year = int(f.stem.split("_")[-1])
            if 2000 <= year <= 2019:
                years.append(year)
        except Exception:
            continue
    
    if not years:
        print("No valid years found in 2000-2019 range")
        return
    
    start_year, end_year = min(years), max(years)
    layer_depths = np.array([0.10, 0.40, 0.50], dtype="float32")  # meters

    # Get target grid from first file with 2x2 coarsening
    sample_file = src_dir / f"SoMo.ml_v1_layer1_{years[0]}.nc"
    ds_sample = xr.open_dataset(sample_file, decode_times=False)
    try:
        da_sample = ds_sample["layer1"]
        # Normalize dimensions
        rename_map = {}
        for d in da_sample.dims:
            if d.lower() in ("latitude", "y"): rename_map[d] = "lat"
            elif d.lower() in ("longitude", "x"): rename_map[d] = "lon"
        if rename_map:
            da_sample = da_sample.rename(rename_map)
        
        # Sort coordinates
        if "lat" in da_sample.coords:
            da_sample = da_sample.isel(lat=np.argsort(da_sample["lat"].values))
        if "lon" in da_sample.coords:
            lon_vals = da_sample["lon"].values
            if np.max(lon_vals) > 180:
                lon_vals = ((lon_vals + 180) % 360) - 180
            da_sample = da_sample.assign_coords(lon=np.sort(lon_vals))
        
        # Apply 2x2 coarsen to get target grid
        da_coarse = da_sample.isel(time=0).coarsen(lat=2, lon=2, boundary="trim").mean(skipna=True)
        lat_target = da_coarse["lat"].values
        lon_target = da_coarse["lon"].values
    finally:
        ds_sample.close()

    # Prepare output file
    out_dir = Path("output/SoMo_ML")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"somo_ml_processed_{start_year}-{end_year}.nc"
    if out_path.exists():
        out_path.unlink()

    print(f"Creating streaming output: {out_path}")
    nc = NC(str(out_path), "w")
    try:
        # Create dimensions
        nc.createDimension("time", None)  # unlimited
        nc.createDimension("lat", len(lat_target))
        nc.createDimension("lon", len(lon_target))

        # Create variables
        v_time = nc.createVariable("time", "i8", ("time",))  # Use int64 to prevent overflow
        v_time.units = f"days since {start_year}-01-01 00:00:00"
        v_time.calendar = "proleptic_gregorian"
        
        v_lat = nc.createVariable("lat", "f8", ("lat",))
        v_lon = nc.createVariable("lon", "f8", ("lon",))
        v_lat[:] = lat_target
        v_lon[:] = lon_target
        v_lat.units = "degrees_north"
        v_lon.units = "degrees_east"

        v_surf = nc.createVariable(
            "surface_soil_moisture", "f4", ("time", "lat", "lon"), 
            zlib=True, complevel=4, fill_value=np.nan
        )
        v_root = nc.createVariable(
            "rootzone_soil_moisture", "f4", ("time", "lat", "lon"),
            zlib=True, complevel=4, fill_value=np.nan
        )
        
        v_surf.units = "m3 m-3"
        v_root.units = "m3 m-3"
        v_surf.long_name = "Surface Soil Moisture (0-10 cm)"
        v_root.long_name = "Root Zone Soil Moisture (0-100 cm)"
        v_surf.standard_name = "volume_fraction_of_water_in_soil_layer"
        v_root.standard_name = "volume_fraction_of_water_in_soil_layer"

        # Global attributes
        nc.title = "SoMo.ml Soil Moisture (regridded 0.5 degrees)"
        nc.temporal_coverage = f"{start_year}-{end_year}"
        nc.spatial_coverage = "Global"
        nc.spatial_resolution = "0.5 degrees"
        nc.source = "SoMo.ml v1 daily products aggregated to monthly"

        # Process year by year, month by month
        t_idx = 0
        epoch = np.datetime64(f"{start_year}-01-01")
        
        for year in sorted(years):
            print(f"Processing year {year}...")
            
            # Check if all layer files exist for this year
            f1 = src_dir / f"SoMo.ml_v1_layer1_{year}.nc"
            f2 = src_dir / f"SoMo.ml_v1_layer2_{year}.nc"
            f3 = src_dir / f"SoMo.ml_v1_layer3_{year}.nc"
            
            if not all(f.exists() for f in [f1, f2, f3]):
                print(f"  Missing layer files for {year}, skipping")
                continue
            
            # Open all layers for this year
            try:
                ds1 = xr.open_dataset(f1, decode_times=False)
                ds2 = xr.open_dataset(f2, decode_times=False)
                ds3 = xr.open_dataset(f3, decode_times=False)
                
                # Process month by month
                for month in range(1, 13):
                    # Get day indices for this month
                    if calendar.isleap(year) and month == 2:
                        days_in_month = 29
                    else:
                        days_in_month = calendar.monthrange(year, month)[1]
                    
                    # Calculate day-of-year range for this month
                    day_start = sum(calendar.monthrange(year, m)[1] for m in range(1, month))
                    day_end = day_start + days_in_month
                    
                    try:
                        # Extract month data and aggregate to monthly mean
                        def process_layer(ds, var_name, day_start, day_end):
                            da = ds[var_name].isel(time=slice(day_start, day_end)).mean(dim="time")
                            # Normalize dims
                            rename_map = {}
                            for d in da.dims:
                                if d.lower() in ("latitude", "y"): rename_map[d] = "lat"
                                elif d.lower() in ("longitude", "x"): rename_map[d] = "lon"
                            if rename_map:
                                da = da.rename(rename_map)
                            # Sort coords
                            if "lat" in da.coords:
                                da = da.isel(lat=np.argsort(da["lat"].values))
                            if "lon" in da.coords:
                                lon_vals = da["lon"].values
                                if np.max(lon_vals) > 180:
                                    lon_vals = ((lon_vals + 180) % 360) - 180
                                order = np.argsort(lon_vals)
                                da = da.assign_coords(lon=lon_vals).isel(lon=order)
                            # Coarsen 2x2
                            da_coarse = da.coarsen(lat=2, lon=2, boundary="trim").mean(skipna=True)
                            return da_coarse.astype("float32")
                        
                        # Process each layer
                        l1_month = process_layer(ds1, "layer1", day_start, day_end)
                        l2_month = process_layer(ds2, "layer2", day_start, day_end)
                        l3_month = process_layer(ds3, "layer3", day_start, day_end)
                        
                        # Surface = layer1
                        surf_month = l1_month.values
                        
                        # Rootzone = weighted average
                        root_month = (
                            layer_depths[0] * l1_month.values +
                            layer_depths[1] * l2_month.values +
                            layer_depths[2] * l3_month.values
                        ) / layer_depths.sum()
                        
                        # Write to output
                        time_val = np.datetime64(f"{year:04d}-{month:02d}-15")
                        days_since = int((time_val - epoch).astype("timedelta64[D]").astype("int64"))
                        v_time[t_idx] = days_since
                        v_surf[t_idx, :, :] = surf_month
                        v_root[t_idx, :, :] = root_month
                        t_idx += 1
                        
                        if t_idx % 24 == 0:
                            nc.sync()
                            print(f"  Wrote {t_idx} months through {year}-{month:02d}")
                    
                    except Exception as e:
                        print(f"  Error processing {year}-{month:02d}: {e}")
                        continue
                
                # Close year files
                ds1.close()
                ds2.close()
                ds3.close()
                
            except Exception as e:
                print(f"  Error processing year {year}: {e}")
                continue
        
        nc.sync()
        print(f"✅ Streaming SoMo_ML complete: {out_path}")
        print(f"   Total months written: {t_idx}")
        
    finally:
        nc.close()


def stream_regrid_esa_cci_lowmem() -> None:
    """Low-memory ESA-CCI pipeline that streams monthly results into the final file.

    Strategy:
    - Iterate daily files in chronological order and aggregate per-month using running sum/count
      after first coarsening from 0.25° to 0.5° (2x2 block-mean) to reduce memory.
    - Write each month's coarsened mean directly to the final NetCDF file at the correct time index.
    - Duplicate surface data for rootzone (ESA-CCI is surface-only).

    Output: output/ESA_CCI/esa-cci_processed_1980-2022.nc
    Variables: surface_soil_moisture, rootzone_soil_moisture (m3 m-3)
    Grid: 0.5° global grid derived via 2x2 coarsen from the native grid
    """
    import xarray as xr
    import numpy as np
    from pathlib import Path
    from netCDF4 import Dataset as NC

    src_dir = Path("data/ESA_CCI")
    if not src_dir.exists():
        print("ESA-CCI data directory not found")
        return

    # Discover daily files
    daily_files = sorted([f for f in src_dir.glob("ESACCI-SOILMOISTURE-*.nc") if f.is_file()])
    if not daily_files:
        print("No ESA-CCI files found")
        return

    def parse_year_month(fp: Path) -> tuple[int, int] | None:
        try:
            # ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED-YYYYMMDDHHMMSS-fv08.1.nc
            parts = fp.stem.split("-")
            date_token = parts[5]
            y = int(date_token[:4]); m = int(date_token[4:6])
            return y, m
        except Exception:
            return None

    # Find a sample file from the target range to derive target grid
    sample_path = None
    for f in daily_files:
        ym = parse_year_month(f)
        if ym is None:
            continue
        y, m = ym
        if 1980 <= y <= 2022:
            sample_path = f
            break
    if sample_path is None:
        print("No ESA-CCI files in the 1980-2022 range")
        return

    def _normalize_dims(da: xr.DataArray) -> xr.DataArray:
        rename_map = {}
        for d in da.dims:
            dl = d.lower()
            if dl in ("latitude", "y"):
                rename_map[d] = "lat"
            elif dl in ("longitude", "x"):
                rename_map[d] = "lon"
        if rename_map:
            da = da.rename(rename_map)
        return da

    def _coarsen_2x2(da: xr.DataArray) -> xr.DataArray:
        # Ensure lat ascending and lon in [-180, 180] ascending
        if "lat" in da.coords:
            lat_vals = np.asarray(da["lat"].values, dtype="float64")
            order_lat = np.argsort(lat_vals)
            da = da.isel(lat=order_lat)
        if "lon" in da.coords:
            lon_vals = np.asarray(da["lon"].values, dtype="float64")
            if np.nanmax(lon_vals) > 180.0:
                lon_vals = ((lon_vals + 180.0) % 360.0) - 180.0
            order_lon = np.argsort(lon_vals)
            da = da.assign_coords(lon=lon_vals).isel(lon=order_lon)

        # Drop time if present and length 1
        if "time" in da.dims and da.sizes.get("time", 0) == 1:
            try:
                da = da.isel(time=0)
            except Exception:
                da = da.squeeze()

        # 2x2 block-mean with trimmed boundary
        if {"lat", "lon"} <= set(da.dims):
            lat_size = da.sizes["lat"]; lon_size = da.sizes["lon"]
            da_c = da.coarsen(lat=2, lon=2, boundary="trim").mean(skipna=True)
            # Assign coarsened coordinates to exact window means for reproducibility
            lat_orig = np.asarray(da["lat"].values)
            lon_orig = np.asarray(da["lon"].values)
            nlat = (lat_size // 2)
            nlon = (lon_size // 2)
            lat_new = lat_orig[: nlat * 2].reshape(nlat, 2).mean(axis=1)
            lon_new = lon_orig[: nlon * 2].reshape(nlon, 2).mean(axis=1)
            da_c = da_c.assign_coords(lat=lat_new, lon=lon_new)
            return da_c
        return da

    # Build target grid by reading one sample file
    ds_samp = xr.open_dataset(sample_path, decode_times=False)
    try:
        var = "sm" if "sm" in ds_samp.data_vars else (list(ds_samp.data_vars)[0] if ds_samp.data_vars else None)
        if var is None:
            print(f"Sample file has no data vars: {sample_path.name}")
            return
        da_samp = _normalize_dims(ds_samp[var].astype("float32"))
        da_c = _coarsen_2x2(da_samp)
        lat_target = np.asarray(da_c["lat"].values, dtype="float64")
        lon_target = np.asarray(da_c["lon"].values, dtype="float64")
    finally:
        try:
            ds_samp.close()
        except Exception:
            pass

    # Prepare output NetCDF
    out_dir = Path("output/ESA_CCI"); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "esa-cci_processed_1980-2022.nc"
    if out_path.exists():
        try:
            out_path.unlink()
        except Exception:
            pass

    print(f"Creating final file: {out_path}")
    nc = NC(str(out_path), "w")
    try:
        # Dimensions
        nc.createDimension("time", None)
        nc.createDimension("lat", lat_target.size)
        nc.createDimension("lon", lon_target.size)

        # Coordinates
        v_time = nc.createVariable("time", "i8", ("time",))  # Use int64 to prevent overflow
        v_time.units = "days since 1980-01-01 00:00:00"
        v_time.calendar = "proleptic_gregorian"
        v_lat = nc.createVariable("lat", "f8", ("lat",))
        v_lon = nc.createVariable("lon", "f8", ("lon",))
        v_lat[:] = lat_target; v_lon[:] = lon_target
        v_lat.units = "degrees_north"; v_lon.units = "degrees_east"

        # Data variables
        v_surf = nc.createVariable(
            "surface_soil_moisture", "f4", ("time", "lat", "lon"), zlib=True, complevel=4, fill_value=np.nan
        )
        v_root = nc.createVariable(
            "rootzone_soil_moisture", "f4", ("time", "lat", "lon"), zlib=True, complevel=4, fill_value=np.nan
        )
        v_surf.units = "m3 m-3"; v_root.units = "m3 m-3"
        v_surf.long_name = "Surface Soil Moisture (0-5 cm)"
        v_root.long_name = "Surface Soil Moisture (0-5 cm, used as rootzone proxy)"
        v_surf.standard_name = "volume_fraction_of_water_in_soil_layer"
        v_root.standard_name = "volume_fraction_of_water_in_soil_layer"

        # Global attributes
        nc.title = "ESA-CCI Soil Moisture (regridded 0.5 degrees)"
        nc.temporal_coverage = "1980-2022"
        nc.spatial_coverage = "Global"
        nc.spatial_resolution = "0.5 degrees"
        nc.variables_description = (
            "surface_soil_moisture (0-5cm), rootzone_soil_moisture (0-5cm, duplicate of surface)"
        )
        nc.units = "m3 m-3 (volumetric fraction)"
        nc.source = "ESA-CCI Soil Moisture v08.1 COMBINED product"
        nc.note = "Daily files aggregated to monthly means; 0.25° -> 0.5° by 2x2 block-mean"

        # Streaming aggregation
        epoch = np.datetime64("1980-01-01")
        t_idx = 0
        current_key: tuple[int, int] | None = None
        sum_arr: np.ndarray | None = None
        cnt_arr: np.ndarray | None = None

        processed_months = 0
        total_files = 0

        def flush_month(key: tuple[int, int] | None) -> None:
            nonlocal t_idx, sum_arr, cnt_arr, processed_months
            if key is None or sum_arr is None or cnt_arr is None:
                return
            valid = cnt_arr > 0
            if not np.any(valid):
                # No valid data for this month
                sum_arr = None; cnt_arr = None
                return
            avg = np.full_like(sum_arr, np.nan, dtype="float32")
            avg[valid] = (sum_arr[valid] / cnt_arr[valid]).astype("float32")
            y, m = key
            time_val = np.datetime64(f"{y:04d}-{m:02d}-15")
            days_since = int(((time_val - epoch).astype("timedelta64[D]")).astype("int64"))
            v_time[t_idx] = days_since
            v_surf[t_idx, :, :] = avg
            v_root[t_idx, :, :] = avg
            t_idx += 1
            processed_months += 1
            if processed_months % 24 == 0:
                nc.sync()
                print(f"  Wrote {processed_months} months up to {y}-{m:02d}")
            sum_arr = None; cnt_arr = None

        for f in daily_files:
            ym = parse_year_month(f)
            if ym is None:
                continue
            y, m = ym
            if y < 1980 or y > 2022:
                continue
            if current_key is None:
                current_key = (y, m)
            elif (y, m) != current_key:
                # finalize previous month
                flush_month(current_key)
                current_key = (y, m)

            try:
                ds = xr.open_dataset(f, decode_times=False)
            except Exception:
                continue

            try:
                var = "sm" if "sm" in ds.data_vars else (list(ds.data_vars)[0] if ds.data_vars else None)
                if var is None:
                    try: ds.close()
                    except Exception: pass
                    continue
                da = _normalize_dims(ds[var].astype("float32"))
                da_c = _coarsen_2x2(da)
                arr = np.asarray(da_c.values, dtype="float32")
                # Initialize accumulators when first daily arrives
                if sum_arr is None:
                    sum_arr = np.zeros_like(arr, dtype="float64")
                    cnt_arr = np.zeros_like(arr, dtype="int32")
                # Accumulate with NaN handling
                mask = np.isfinite(arr)
                sum_arr[mask] += arr[mask].astype("float64")
                cnt_arr[mask] += 1
                total_files += 1
            finally:
                try:
                    ds.close()
                except Exception:
                    pass

        # Flush the final month
        flush_month(current_key)
        nc.sync()
        print(f"✅ Streaming ESA-CCI complete: {out_path}")
        print(f"   Months written: {processed_months}; Daily files read: {total_files}")
    finally:
        try:
            nc.close()
        except Exception:
            pass

def regrid_merra2_monthly() -> None:
    """Regrid MERRA-2 monthly products to 0.5° using year-by-year processing.

    - Inputs: data/MERRA-2/monthly/YYYY/MERRA2_*.nc4 (M2TMNXLND)
    - Outputs:
        - output/MERRA-2_yearly/merra2_processed_YYYY.nc (per-year intermediate)
        - output/MERRA-2/merra2_processed_<start>-<end>.nc (final combined)
    - Variables:
        - surface_soil_moisture  (from GWETTOP)
        - rootzone_soil_moisture (from GWETROOT)
      Units: m3 m-3 (volumetric fraction)
    """
    from modules.soil_moisture_prep import process_root_zone_soil_moisture, _open_dataset_with_fallback
    import xarray as xr
    import numpy as np

    def month_timestamp(year: int, month: int) -> np.datetime64:
        # Use mid-month timestamp for monthly data consistency
        return np.datetime64(f"{year:04d}-{month:02d}-15")

    base_dir = Path("data/MERRA-2/monthly")
    if not base_dir.exists():
        print("MERRA-2 monthly directory not found: data/MERRA-2/monthly")
        return

    out_root = Path("output/MERRA-2")
    out_yearly_dir = Path("output/MERRA-2_yearly")
    out_root.mkdir(parents=True, exist_ok=True)
    out_yearly_dir.mkdir(parents=True, exist_ok=True)

    # Discover years
    year_dirs = sorted([p for p in base_dir.iterdir() if p.is_dir() and p.name.isdigit()])
    if not year_dirs:
        print("No MERRA-2 monthly year directories found")
        return

    all_years = [int(p.name) for p in year_dirs]
    start_year, end_year = min(all_years), max(all_years)

    yearly_outputs = []

    # Process each year individually
    for ydir in year_dirs:
        year = int(ydir.name)
        # Collect monthly files for this year
        files = sorted([f for f in ydir.iterdir() if f.is_file() and f.suffix.lower() in {".nc", ".nc4"}])
        if not files:
            continue

        year_out = out_yearly_dir / f"merra2_processed_{year}.nc"
        if year_out.exists():
            print(f"Year {year} already processed: {year_out}")
            yearly_outputs.append(year_out)
            continue

        print(f"Regridding MERRA-2 monthly for {year} ...")
        
        surf_list = []
        root_list = []
        times = []

        for f in files:
            # Parse year/month from filename
            name = f.name
            ym = None
            for token in name.replace(".", "_").split("_"):
                if token.isdigit() and len(token) == 6 and token[:4] == ydir.name:
                    ym = token
                    break
            if ym is None:
                # Fallback: detect trailing YYYYMM from name
                import re
                m = re.search(r"(19|20)\d{2}(\d{2})", name)
                if m:
                    ym = name[m.start():m.start()+6]
            if ym is None:
                print(f"  Skip (cannot parse month): {name}")
                continue
            y = int(ym[:4]); mth = int(ym[4:6])
            ts = month_timestamp(y, mth)

            try:
                ds = _open_dataset_with_fallback(str(f))
            except Exception as exc:
                print(f"  Skip (open failed): {name}: {exc}")
                continue

            # Prefer GWETTOP/GWETROOT; fall back to SFMC/RZMC if missing
            var_surface = "GWETTOP" if "GWETTOP" in ds.data_vars else ("SFMC" if "SFMC" in ds.data_vars else None)
            var_root = "GWETROOT" if "GWETROOT" in ds.data_vars else ("RZMC" if "RZMC" in ds.data_vars else None)
            if var_surface is None or var_root is None:
                print(f"  Skip (required vars missing): {name}")
                try:
                    ds.close()
                except Exception:
                    pass
                continue

            # Regrid each variable to 0.5°
            out_surf_ds = process_root_zone_soil_moisture(
                ds_sm=ds,
                layer_names=[var_surface],
                from_layers=False,
                convert_to_volumetric=False,
                regrid_resolution=0.5,
            )
            out_root_ds = process_root_zone_soil_moisture(
                ds_sm=ds,
                layer_names=[var_root],
                from_layers=False,
                convert_to_volumetric=False,
                regrid_resolution=0.5,
            )
            try:
                ds.close()
            except Exception:
                pass

            # Extract DataArrays
            surf_da = list(out_surf_ds.data_vars.values())[0]
            root_da = list(out_root_ds.data_vars.values())[0]

            # Remove any existing time dimension and add proper time coordinate
            if "time" in surf_da.dims:
                surf_da = surf_da.isel(time=0)  # Take first (and only) time slice
            if "time" in root_da.dims:
                root_da = root_da.isel(time=0)  # Take first (and only) time slice

            # Add time dimension with proper coordinate
            surf_da = surf_da.expand_dims({"time": [ts]})
            root_da = root_da.expand_dims({"time": [ts]})

            # Rename to standardized variable names
            surf_da.name = "surface_soil_moisture"
            root_da.name = "rootzone_soil_moisture"

            # Standardize attributes
            for da, lname in (
                (surf_da, "Surface Soil Moisture (0-5 cm)"),
                (root_da, "Root Zone Soil Moisture (0-100 cm)"),
            ):
                da.attrs.update({
                    "units": "m3 m-3",
                    "long_name": lname,
                    "standard_name": "volume_fraction_of_water_in_soil_layer",
                })

            surf_list.append(surf_da)
            root_list.append(root_da)
            times.append(ts)

        if not surf_list or not root_list:
            print(f"  No valid monthly files for {year}")
            continue

        # Concatenate months for this year
        surf_year = xr.concat(surf_list, dim="time")
        root_year = xr.concat(root_list, dim="time")
        ds_year = xr.Dataset({
            "surface_soil_moisture": surf_year,
            "rootzone_soil_moisture": root_year,
        })

        # Sort by time to ensure proper temporal order
        ds_year = ds_year.sortby("time")

        # Save per-year file with compression
        enc = {
            "surface_soil_moisture": {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
            "rootzone_soil_moisture": {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
        }
        ds_year.to_netcdf(year_out, encoding=enc)
        yearly_outputs.append(year_out)
        print(f"  Wrote yearly file: {year_out}")
        
        # Clean up memory
        try:
            ds_year.close()
        except Exception:
            pass

    if not yearly_outputs:
        print("No yearly outputs created; skipping combined file")
        return

    # Create combined single file covering full range
    print(f"Combining {len(yearly_outputs)} yearly files...")
    out_all = out_root / f"merra2_processed_{start_year}-{end_year}.nc"
    try:
        if out_all.exists():
            out_all.unlink()
    except Exception:
        pass

    print(f"Creating combined file: {out_all.name}")
    try:
        # Load and concatenate yearly files
        yearly_datasets = []
        for p in sorted(yearly_outputs):
            ds = xr.open_dataset(p)
            yearly_datasets.append(ds)
        
        # Concatenate along time dimension and sort by time
        ds_all = xr.concat(yearly_datasets, dim="time")
        ds_all = ds_all.sortby("time")
        
        # Close individual datasets
        for ds in yearly_datasets:
            try:
                ds.close()
            except Exception:
                pass
        
        enc = {
            "surface_soil_moisture": {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
            "rootzone_soil_moisture": {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
        }
        # Apply land mask and latitude clipping
        ds_all = _get_land_mask_and_clip()(ds_all)
        ds_all.to_netcdf(out_all, encoding=enc)
        print(f"Combined file written: {out_all}")
        print(f"Temporal coverage: {ds_all.time.min().values} to {ds_all.time.max().values}")
        print(f"Total time steps: {len(ds_all.time)}")
        
        # Clean up yearly files to save space
        for p in yearly_outputs:
            try: p.unlink()
            except Exception: pass
        try: out_yearly_dir.rmdir()
        except Exception: pass
        
    except Exception as exc:
        print(f"Failed to create combined file: {exc}")
    finally:
        try:
            ds_all.close()
        except Exception:
            pass


def process_single_file(
    input_path: str,
    output_path: str,
    layer_names: List[str],
    layer_depths: Optional[List[float]] = None,
    from_layers: bool = True,
    convert_to_volumetric: bool = False,
    soil_depth_for_conversion: Optional[float] = None,
    mask_file_path: Optional[str] = None,
    regrid_resolution: float = 0.5,
    progress_desc: str = "Processing"
) -> bool:
    """
    Process a single soil moisture file using the most appropriate method.
    
    Automatically chooses between standard and chunked processing based on file size.
    
    Returns:
        bool: True if successful, False otherwise
    """
    input_file = Path(input_path)
    if not input_file.exists():
        print(f"Error: Input file {input_path} does not exist")
        return False
    
    # Ensure output directory exists
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Processing: {input_file.name}")
    print(f"File size: {input_file.stat().st_size / (1024**3):.2f} GB")
    
    try:
        # Get the processing functions
        _is_large_file, LARGE_FILE_THRESHOLD_GB = _get_batch_regrid_and_cleanup()
        
        if _is_large_file(input_file):
            print(f"Large file detected (>{LARGE_FILE_THRESHOLD_GB} GB) - using chunked processing")
            
            # Use chunked processing for large files
            process_large_dataset_chunked = _get_soil_moisture_chunked()
            
            # Only pass layer_depths when from_layers=True
            kwargs = {
                'input_path': input_path,
                'output_path': output_path,
                'layer_names': layer_names,
                'from_layers': from_layers,
                'convert_to_volumetric': convert_to_volumetric,
                'soil_depth_for_conversion': soil_depth_for_conversion,
                'mask_file_path': mask_file_path,
                'regrid_resolution': regrid_resolution,
                'progress_desc': progress_desc
            }
            
            if from_layers and layer_depths is not None:
                kwargs['layer_depths'] = layer_depths
            
            process_large_dataset_chunked(**kwargs)
        else:
            print("Small file - using standard processing")
            
            # Use standard processing for small files
            process_root_zone_soil_moisture, _open_dataset_with_fallback = _get_soil_moisture_prep()
            ds = _open_dataset_with_fallback(input_path)
            
            # Call with positional arguments first, then keyword arguments
            # Always pass layer_depths (can be None) as the third positional argument
            out = process_root_zone_soil_moisture(
                ds, layer_names, layer_depths,
                from_layers=from_layers,
                mask_file_path=mask_file_path,
                convert_to_volumetric=convert_to_volumetric,
                soil_depth_for_conversion=soil_depth_for_conversion,
                regrid_resolution=regrid_resolution
            )
            
            # Save with compression
            var_name = list(out.data_vars)[0]
            encoding = {
                var_name: {
                    "_FillValue": float('nan'),
                    "dtype": "float32",
                    "zlib": True,
                    "complevel": 4,
                }
            }
            out.to_netcdf(output_path, encoding=encoding)
            ds.close()
        
        print(f"Successfully processed: {output_path}")
        return True
        
    except Exception as exc:
        print(f"Error processing {input_file.name}: {exc}")
        return False


def process_batch(
    dataset_type: str,
    input_dir: str,
    output_dir: str,
    cleanup_source: bool = False
) -> None:
    """
    Process multiple files in batch mode.
    
    Args:
        dataset_type: Type of dataset (e.g., 'gldas21', 'era5-land', 'esa-cci')
        input_dir: Directory containing input files
        output_dir: Directory for output files
        cleanup_source: Whether to delete source files after successful processing
    """
    # Special-case MERRA-2 to avoid importing heavy optional deps when unnecessary
    if dataset_type == 'merra2':
        print("Processing merra2 dataset...")
        try:
            regrid_merra2_monthly()
            print("Successfully processed merra2")
        except Exception as exc:
            print(f"Error processing merra2: {exc}")
        return

    from modules.batch_regrid_and_cleanup import (
        regrid_gldas21, regrid_gldas20, regrid_fldas, regrid_era5_land,
        regrid_era5, regrid_cpc, regrid_merra2, regrid_casm,
        regrid_smap_l3_monthly, regrid_smap_l4_monthly, regrid_gleam,
        regrid_esa_cci
    )
    
    # Map dataset types to processing functions
    dataset_processors = {
        'gldas21': regrid_gldas21,
        'gldas20': regrid_gldas20,
        'fldas': regrid_fldas,
        'era5-land': regrid_era5_land,
        'era5': regrid_era5,
        'cpc': regrid_cpc,
        'merra2': regrid_merra2,
        'casm': regrid_casm,
        'smap-l3': process_smap_l3_all,
        'smap-l4': regrid_smap_l4_monthly,
        'gleam': regrid_gleam,
        'esa-cci': regrid_esa_cci,
    }
    
    if dataset_type not in dataset_processors:
        print(f"Error: Unknown dataset type '{dataset_type}'")
        print(f"Available types: {', '.join(dataset_processors.keys())}")
        return
    
    print(f"Processing {dataset_type} dataset...")
    processor = dataset_processors[dataset_type]
    
    try:
        processor()
        print(f"Successfully processed {dataset_type}")
    except Exception as exc:
        print(f"Error processing {dataset_type}: {exc}")


def main():
    parser = argparse.ArgumentParser(
        description="Unified Soil Moisture Processing Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Processing mode')
    
    # Single file processing
    single_parser = subparsers.add_parser('single', help='Process a single file')
    single_parser.add_argument('input', help='Input NetCDF file path')
    single_parser.add_argument('output', help='Output NetCDF file path')
    single_parser.add_argument('--layer-names', required=True, 
                              help='Comma-separated variable names')
    single_parser.add_argument('--layer-depths', 
                              help='Comma-separated layer depths in meters')
    single_parser.add_argument('--from-layers', action='store_true', default=True,
                              help='Derive from multiple layers (default)')
    single_parser.add_argument('--precomputed', action='store_true',
                              help='Use precomputed product instead of deriving from layers')
    single_parser.add_argument('--convert-to-volumetric', action='store_true',
                              help='Convert storage to volumetric fraction')
    single_parser.add_argument('--soil-depth', type=float,
                              help='Depth in meters for volumetric conversion')
    single_parser.add_argument('--mask', help='Optional land mask file path')
    single_parser.add_argument('--resolution', type=float, default=0.5,
                              help='Target regrid resolution in degrees')
    
    # Batch processing
    batch_parser = subparsers.add_parser('batch', help='Process datasets in batch mode')
    batch_parser.add_argument('dataset_type', 
                             help='Type of dataset to process')
    batch_parser.add_argument('--input-dir', default='data',
                             help='Input directory (default: data)')
    batch_parser.add_argument('--output-dir', default='output',
                             help='Output directory (default: output)')
    batch_parser.add_argument('--cleanup', action='store_true',
                             help='Delete source files after successful processing')
    
    # List available datasets
    list_parser = subparsers.add_parser('list', help='List available dataset types')
    
    args = parser.parse_args()
    
    if args.command == 'single':
        # Parse layer names and depths
        layer_names = [s.strip() for s in args.layer_names.split(',') if s.strip()]
        
        layer_depths = None
        if args.layer_depths:
            layer_depths = [float(s.strip()) for s in args.layer_depths.split(',') if s.strip()]
        
        # Determine processing mode
        from_layers = args.from_layers and not args.precomputed
        
        if not from_layers and len(layer_names) != 1:
            print("Error: When using precomputed mode, specify only one layer name")
            sys.exit(1)
        
        if from_layers and not layer_depths:
            print("Error: Layer depths required when deriving from layers")
            sys.exit(1)
        
        # Process the file
        success = process_single_file(
            input_path=args.input,
            output_path=args.output,
            layer_names=layer_names,
            layer_depths=layer_depths,
            from_layers=from_layers,
            convert_to_volumetric=args.convert_to_volumetric,
            soil_depth_for_conversion=args.soil_depth,
            mask_file_path=args.mask,
            regrid_resolution=args.resolution
        )
        
        sys.exit(0 if success else 1)
        
    elif args.command == 'batch':
        process_batch(
            dataset_type=args.dataset_type,
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            cleanup_source=args.cleanup
        )
        
    elif args.command == 'list':
        print("Available dataset types for batch processing:")
        print("  gldas21     - GLDAS 2.1 monthly data")
        print("  gldas20     - GLDAS 2.0 monthly data")
        print("  fldas       - FLDAS monthly data")
        print("  era5-land   - ERA5-Land reanalysis")
        print("  era5        - ERA5 reanalysis")
        print("  cpc         - CPC soil moisture")
        print("  merra2      - MERRA-2 reanalysis")
        print("  casm        - CASM agricultural model")
        print("  smap-l3     - SMAP L3 surface data")
        print("  smap-l4     - SMAP L4 assimilated data")
        print("  gleam       - GLEAM evaporation model")
        print("  esa-cci     - ESA CCI satellite data")
        
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
