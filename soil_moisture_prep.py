"""
Soil moisture regridding and conversion utilities, extracted from the
`SOIL_MOISTURE_PREP.ipynb` notebook.

This module focuses on the core processing routine and a minimal CLI.

Redundant, exploratory, plotting, and interactive authentication code from the
notebook has been removed for clarity and portability.
"""

from __future__ import annotations

import argparse
import datetime
import json
from typing import Dict, Iterable, List, Optional

import numpy as np
import xarray as xr
try:
    import xesmf as xe  # type: ignore
    _HAS_XESMF = True
except Exception:  # pragma: no cover - fallback when xesmf/ESMF unavailable
    xe = None  # type: ignore
    _HAS_XESMF = False

# Optional SciPy for xarray.interp linear method and CASM bilinear interpolation
try:  # pragma: no cover - optional dependency
    import scipy as _scipy  # type: ignore
    from scipy.interpolate import griddata
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False
    griddata = None


def _open_dataset_with_fallback(path: str) -> xr.Dataset:
    """Open NetCDF/HDF5 dataset with robust engine/time-decoding fallback."""
    # Try engines with decode_times disabled first (handles monthly time units)
    for engine in ("scipy", "netcdf4", "h5netcdf", None):
        try:
            if engine is None:
                return xr.open_dataset(path, decode_times=False)
            return xr.open_dataset(path, engine=engine, decode_times=False)
        except Exception:
            continue
    # Fallback to default behavior (decode_times=True)
    for engine in ("scipy", "netcdf4", "h5netcdf", None):
        try:
            if engine is None:
                return xr.open_dataset(path)
            return xr.open_dataset(path, engine=engine)
        except Exception:
            continue
    # Last resort: raise using default open to surface a meaningful error
    return xr.open_dataset(path)


def _fix_era5_longitude_coordinates(ds: xr.Dataset) -> xr.Dataset:
    """
    Fix ERA5 longitude coordinates by converting from 0-360° to -180-180° format.
    
    This function properly handles the coordinate transformation and data reordering
    to ensure no data is lost during the conversion.
    """
    # Rename coordinates if needed
    coord_map = {}
    if 'latitude' in ds.coords:
        coord_map['latitude'] = 'lat'
    if 'longitude' in ds.coords:
        coord_map['longitude'] = 'lon'
    
    if coord_map:
        ds = ds.rename(coord_map)
    
    # Check if longitude is in 0-360 format and needs conversion
    if 'lon' in ds.coords and ds.lon.values.min() >= 0 and ds.lon.values.max() > 180:
        print("  Converting longitude from 0-360° to -180-180°...")
        
        # Step 1: Transform longitude coordinates
        lon_vals = ds.lon.values.copy()
        lon_vals = np.where(lon_vals > 180, lon_vals - 360, lon_vals)
        
        # Step 2: Find the sorting order (we want -180 to 180)
        sort_idx = np.argsort(lon_vals)
        new_lon = lon_vals[sort_idx]
        
        # Step 3: Create new longitude coordinate
        ds = ds.assign_coords(lon=new_lon)
        
        # Step 4: Reorder all data variables along longitude dimension
        ds = ds.isel(lon=sort_idx)
        
        print(f"  New longitude range: {new_lon.min():.1f}° to {new_lon.max():.1f}°")
    
    return ds


def process_root_zone_soil_moisture(
    ds_sm: xr.Dataset,
    layer_names: Iterable[str],
    layer_depths: Optional[Iterable[float]] = None,
    *,
    from_layers: bool = True,
    mask_file_path: Optional[str] = None,
    convert_to_volumetric: bool = False,
    soil_depth_for_conversion: Optional[float] = None,
    regrid_resolution: float = 0.5,
    chunking: Optional[Dict[str, int]] = None,
    prefer_coarsen: bool = False,
) -> xr.Dataset:
    """
    Compute and regrid root zone soil moisture with optional volumetric conversion.

    When from_layers is True, the function computes storage by summing
    (volumetric_fraction * layer_depth_meters). When from_layers is False,
    the function assumes the provided variable is the desired product.

    Parameters
    - ds_sm: Input dataset containing soil moisture variables
    - layer_names: Variable names used in the calculation (or a single name if from_layers=False)
    - layer_depths: Layer depths in meters (required if from_layers=True)
    - from_layers: If True, derive root zone storage from multiple layers; otherwise use precomputed variable
    - mask_file_path: Optional path to a land mask dataset with variable `land` (1=land, 0=ocean)
    - convert_to_volumetric: If True, convert storage to volumetric fraction using soil_depth_for_conversion
    - soil_depth_for_conversion: Depth in meters used for volumetric conversion; if None and from_layers=True, sum(layer_depths)
    - regrid_resolution: Target resolution in degrees for both lat and lon axes
    - chunking: Dask chunk mapping, e.g., {"time": 12, "lat": 180, "lon": 360}

    Returns
    - xr.Dataset with a single variable representing the processed product
    """

    def log_step(message: str) -> None:
        print(f"> {message}")

    def log_done() -> None:
        print("  - Completed.")

    print("Starting root zone soil moisture processing")

    # Optional chunking for efficiency
    if chunking:
        log_step(f"Applying chunking: {chunking}")
        ds_sm = ds_sm.chunk(chunking)
        log_done()

    if from_layers:
        layer_names = list(layer_names)
        if layer_depths is None:
            raise ValueError("When from_layers=True, layer_depths must be provided.")
        layer_depths_list: List[float] = list(layer_depths)
        if len(layer_names) != len(layer_depths_list):
            raise ValueError("When from_layers=True, layer_names and layer_depths must be the same length.")

        # Load soil moisture layers
        log_step("Loading soil moisture layers")
        sm_layers = [ds_sm[name] for name in layer_names]
        log_done()

        # Optional land mask
        if mask_file_path:
            log_step("Applying land mask")
            ds_mask = xr.open_dataset(mask_file_path)
            land_mask = ds_mask["land"].squeeze("time", drop=True)
            land_mask_aligned, _ = xr.align(land_mask, sm_layers[0], join="override", copy=False)
            # Assume 1=land, 0=ocean
            sm_layers = [sm.where(land_mask_aligned == 1) for sm in sm_layers]
            log_done()
        else:
            log_step("No land mask applied")
            log_done()

        # Compute root zone storage (m3/m2 == meters of water)
        log_step("Computing root zone soil moisture from layers (m³/m²)")
        root_zone_sm = sum([sm * depth for sm, depth in zip(sm_layers, layer_depths_list)])
        root_zone_sm.name = "root_zone_sm"
        log_done()

    else:
        # Use precomputed root zone or surface product
        layer_names = list(layer_names)
        log_step("Using precomputed root zone product")
        if len(layer_names) != 1:
            raise ValueError("When from_layers=False, layer_names must contain only one variable name.")
        root_zone_sm = ds_sm[layer_names[0]]
        root_zone_sm.name = layer_names[0]
        log_done()

        # Optional land mask
        if mask_file_path:
            log_step("Applying land mask")
            ds_mask = xr.open_dataset(mask_file_path)
            land_mask = ds_mask["land"].squeeze("time", drop=True)
            land_mask_aligned, _ = xr.align(land_mask, root_zone_sm, join="override", copy=False)
            root_zone_sm = root_zone_sm.where(land_mask_aligned == 1)
            log_done()
        else:
            log_step("No land mask applied")
            log_done()

    # Regrid to target grid
    log_step("Regridding to 0.5° x 0.5° target grid")
    # Normalize coordinate names to lat/lon
    dim_map = {}
    for d in root_zone_sm.dims:
        dl = d.lower()
        if dl in ("latitude", "y"):
            dim_map[d] = "lat"
        elif dl in ("longitude", "x"):
            dim_map[d] = "lon"
    if dim_map:
        root_zone_sm = root_zone_sm.rename(dim_map)

    # Ensure monotonic ascending lat/lon and convert lon to [-180, 180]
    var = root_zone_sm
    if "lon" in var.coords:
        lon = np.asarray(var["lon"].values, dtype="float64")
        if np.nanmax(lon) > 180.0:
            lon = ((lon + 180.0) % 360.0) - 180.0
        order_lon = np.argsort(lon)
        var = var.assign_coords(lon=lon).isel(lon=order_lon)
    if "lat" in var.coords:
        lat = np.asarray(var["lat"].values, dtype="float64")
        order_lat = np.argsort(lat)
        var = var.isel(lat=order_lat)

    ds_proc = var.to_dataset()
    target_lat = np.arange(-90 + regrid_resolution / 2, 90, regrid_resolution)
    target_lon = np.arange(-180 + regrid_resolution / 2, 180, regrid_resolution)
    ds_target_grid = xr.Dataset({
        "lat": ("lat", target_lat.astype("float64")),
        "lon": ("lon", target_lon.astype("float64")),
    })

    # Fast path: block-mean coarsen when preferred and grid is an integer multiple
    soilw_regridded = None
    if prefer_coarsen:
        try:
            if ("lat" in ds_proc.dims) and ("lon" in ds_proc.dims):
                lat_vals = np.asarray(ds_proc["lat"].values, dtype="float64")
                lon_vals = np.asarray(ds_proc["lon"].values, dtype="float64")
                dlat = float(np.nanmedian(np.abs(np.diff(lat_vals)))) if lat_vals.size > 1 else np.nan
                dlon = float(np.nanmedian(np.abs(np.diff(lon_vals)))) if lon_vals.size > 1 else np.nan
                if np.isfinite(dlat) and np.isfinite(dlon) and dlat > 0 and dlon > 0:
                    fac_lat = regrid_resolution / dlat
                    fac_lon = regrid_resolution / dlon
                    fac_lat_i = max(1, int(round(fac_lat)))
                    fac_lon_i = max(1, int(round(fac_lon)))
                    if (
                        abs(fac_lat - fac_lat_i) < 1e-3
                        and abs(fac_lon - fac_lon_i) < 1e-3
                        and fac_lat_i >= 1
                        and fac_lon_i >= 1
                        and (ds_proc.dims["lat"] % fac_lat_i == 0)
                        and (ds_proc.dims["lon"] % fac_lon_i == 0)
                    ):
                        soilw_regridded = ds_proc[var.name].coarsen(
                            lat=fac_lat_i, lon=fac_lon_i, boundary="trim"
                        ).mean()
                        # Calculate target grid coordinates for exact alignment
                        nlat_target = len(ds_target_grid.lat)
                        nlon_target = len(ds_target_grid.lon)
                        if soilw_regridded.sizes["lat"] == nlat_target and soilw_regridded.sizes["lon"] == nlon_target:
                            soilw_regridded = soilw_regridded.assign_coords(
                                lat=ds_target_grid.lat, lon=ds_target_grid.lon
                            )
                        regrid_method = f"block-mean coarsen (lat x{fac_lat_i}, lon x{fac_lon_i})"
                        regridder_info = "Used xarray.coarsen(...).mean() due to integer multiple grid ratio (preferred)"
        except Exception:
            soilw_regridded = None

    if soilw_regridded is None and _HAS_XESMF:
        regridder = xe.Regridder(
            ds_proc, ds_target_grid, method="bilinear", periodic=True, unmapped_to_nan=True
        )
        soilw_regridded = regridder(ds_proc[var.name], keep_attrs=True)
        regrid_method = "bilinear (xesmf)"
        regridder_info = str(regridder)
    elif soilw_regridded is None:
        # Prefer block-averaging (coarsen) when source grid is an integer multiple of target
        can_coarsen = False
        try:
            if ("lat" in ds_proc.dims) and ("lon" in ds_proc.dims):
                lat_vals = np.asarray(ds_proc["lat"].values, dtype="float64")
                lon_vals = np.asarray(ds_proc["lon"].values, dtype="float64")
                # Estimate source resolution (absolute median step)
                dlat = float(np.nanmedian(np.abs(np.diff(lat_vals)))) if lat_vals.size > 1 else np.nan
                dlon = float(np.nanmedian(np.abs(np.diff(lon_vals)))) if lon_vals.size > 1 else np.nan
                if np.isfinite(dlat) and np.isfinite(dlon) and dlat > 0 and dlon > 0:
                    fac_lat = regrid_resolution / dlat
                    fac_lon = regrid_resolution / dlon
                    # Check near-integer factors within small tolerance
                    fac_lat_i = max(1, int(round(fac_lat)))
                    fac_lon_i = max(1, int(round(fac_lon)))
                    if (
                        abs(fac_lat - fac_lat_i) < 1e-3
                        and abs(fac_lon - fac_lon_i) < 1e-3
                        and fac_lat_i >= 1
                        and fac_lon_i >= 1
                        and (ds_proc.dims["lat"] % fac_lat_i == 0)
                        and (ds_proc.dims["lon"] % fac_lon_i == 0)
                    ):
                        can_coarsen = True
                        soilw_regridded = ds_proc[var.name].coarsen(
                            lat=fac_lat_i, lon=fac_lon_i, boundary="trim"
                        ).mean()
                        # Assign target grid coordinates to ensure standard centers
                        nlat_target = len(ds_target_grid.lat)
                        nlon_target = len(ds_target_grid.lon)
                        if soilw_regridded.sizes["lat"] == nlat_target and soilw_regridded.sizes["lon"] == nlon_target:
                            soilw_regridded = soilw_regridded.assign_coords(
                                lat=ds_target_grid.lat, lon=ds_target_grid.lon
                            )
                        regrid_method = f"block-mean coarsen (lat x{fac_lat_i}, lon x{fac_lon_i})"
                        regridder_info = "Used xarray.coarsen(...).mean() due to integer multiple grid ratio"
        except Exception:
            can_coarsen = False

        if not can_coarsen:
            # Fallback using xarray interpolation (linear in both dims)
            interp_method = "linear" if _HAS_SCIPY else "nearest"
            soilw_regridded = ds_proc[var.name].interp(
                lat=ds_target_grid.lat, lon=ds_target_grid.lon, method=interp_method
            )
            regrid_method = f"{interp_method} (xarray.interp)"
            if _HAS_SCIPY:
                regridder_info = "xesmf not available; used xarray.interp linear (SciPy present)"
            else:
                regridder_info = "xesmf/SciPy not available; used xarray.interp nearest"
    log_done()

    # Optional volumetric conversion
    if convert_to_volumetric:
        log_step("Converting to volumetric soil moisture (m³/m³)")

        preserve_metadata = soil_depth_for_conversion is None
        if soil_depth_for_conversion is None:
            # Default to total modeled depth if deriving from layers, else 1m
            soil_depth_for_conversion = (
                float(sum(layer_depths_list)) if from_layers else 1.0
            )

        # NOTE: If soilw_regridded represents storage (meters of water),
        # divide by depth in meters to obtain volumetric fraction.
        # If it represents mass/area (mm), a dataset-specific conversion may be needed.
        volumetric_sm = soilw_regridded / soil_depth_for_conversion
        volumetric_sm.name = "volumetric_soil_moisture"
        volumetric_sm.attrs = soilw_regridded.attrs.copy()

        if not preserve_metadata:
            volumetric_sm.attrs.update(
                {
                    "units": "m3 m-3",
                    "long_name": f"Volumetric Soil Moisture (0.5x0.5 deg, {soil_depth_for_conversion}m soil depth)",
                    "standard_name": "volume_fraction_of_water_in_soil_layer",
                }
            )

        volumetric_sm.attrs.update({
            "regridding_method": regrid_method,
            "land_mask_applied": f"Based on {mask_file_path}" if mask_file_path else "None (skipped)",
        })

        root_zone_final = volumetric_sm
        log_done()

    else:
        log_step("Skipping volumetric conversion")
        root_zone_final = soilw_regridded
        root_zone_final.name = root_zone_sm.name
        root_zone_final.attrs.update({
            "regridding_method": regrid_method,
            "land_mask_applied": f"Based on {mask_file_path}" if mask_file_path else "None (skipped)",
            "source_variables": ", ".join(layer_names),
        })
        if from_layers and layer_depths is not None:
            root_zone_final.attrs["layer_depths_meters"] = str(list(layer_depths))
        log_done()

    # Finalize dataset
    log_step("Updating global attributes")
    ds_final = xr.Dataset({root_zone_final.name: root_zone_final})
    ds_final.attrs = ds_sm.attrs.copy()

    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    history_entry = (
        f"{now}: Regridded to 0.5x0.5 deg using xesmf bilinear. "
        f"{'Applied land mask. ' if mask_file_path else 'No land mask applied. '}"
        f"{'Converted to m3/m3 using ' + str(soil_depth_for_conversion) + 'm depth. ' if convert_to_volumetric else ''}"
        f"{'Derived from layers. ' if from_layers else 'Used precomputed product. '}"
        f"Input source: in-memory dataset."
    )
    existing_history = ds_final.attrs.get("history", "")
    ds_final.attrs["history"] = history_entry + ("\n" + existing_history if existing_history else "")
    ds_final.attrs["title"] = (
        "Regridded Root Zone Soil Moisture (with volumetric conversion)"
        if convert_to_volumetric
        else "Regridded Root Zone Soil Moisture"
    )
    ds_final.attrs["xesmf_regridder_info"] = regridder_info
    log_done()

    print("Finished processing. Returning dataset.")
    return ds_final


def process_casm_soil_moisture(
    ds_sm: xr.Dataset,
    *,
    regrid_resolution: float = 0.5,
) -> xr.Dataset:
    """
    Process CASM soil moisture data using bilinear interpolation to eliminate streak artifacts.
    
    CASM data has irregular grid spacing that causes visualization artifacts with pcolormesh.
    This function uses scipy bilinear interpolation to create a uniform grid.
    
    Args:
        ds_sm: CASM dataset with soil moisture variable
        regrid_resolution: Target grid resolution in degrees
        
    Returns:
        Regridded dataset with uniform grid and no streak artifacts
    """
    def log_step(message: str) -> None:
        print(f"> {message}")
    
    def log_done() -> None:
        print("  - Completed.")
    
    print("Starting CASM soil moisture processing with bilinear interpolation")
    
    if not _HAS_SCIPY or griddata is None:
        raise RuntimeError("SciPy is required for CASM bilinear interpolation")
    
    # Find the soil moisture variable
    soil_var = None
    for var_name in ['CASM_soil_moisture', 'soil_moisture', 'SM', 'sm']:
        if var_name in ds_sm.data_vars:
            soil_var = var_name
            break
    
    if soil_var is None:
        raise ValueError("No recognized soil moisture variable found in CASM dataset")
    
    log_step("Creating target regular grid")
    
    # Create target regular grid
    target_lon = np.arange(-179.75, 180, regrid_resolution)
    target_lat = np.arange(-89.75, 90, regrid_resolution)
    target_lon_grid, target_lat_grid = np.meshgrid(target_lon, target_lat)
    
    log_done()
    
    log_step("Bilinear interpolation of time slices")
    
    # Get the soil moisture data
    sm_data = ds_sm[soil_var]
    
    # Handle different time dimension names
    time_dim = None
    for dim_name in ['time', 'date', 'valid_time']:
        if dim_name in sm_data.dims:
            time_dim = dim_name
            break
    
    if time_dim is None:
        # No time dimension - process as single slice
        time_slices = [sm_data]
        time_coords = [np.datetime64('2002-06-15')]  # Default date
    else:
        # Multiple time slices
        time_slices = [sm_data.isel({time_dim: i}) for i in range(sm_data.sizes[time_dim])]
        
        # Create time coordinates - extract year from dataset if possible
        year = 2002  # Default
        try:
            # Try to extract year from filename or attributes
            if 'title' in ds_sm.attrs and any(str(y) in ds_sm.attrs['title'] for y in range(2000, 2025)):
                for y in range(2000, 2025):
                    if str(y) in ds_sm.attrs['title']:
                        year = y
                        break
        except:
            pass
        
        # Create time coordinates based on actual time slices (not assuming monthly)
        time_coords = []
        for i in range(len(time_slices)):
            # For CASM data, create dates spanning the year
            if len(time_slices) <= 12:
                # Monthly or less frequent
                month = min(i + 1, 12)
                time_coords.append(np.datetime64(f'{year}-{month:02d}-15'))
            else:
                # More frequent than monthly - spread across year
                day_of_year = int((i + 0.5) * 365 / len(time_slices))
                day_of_year = max(1, min(day_of_year, 365))
                time_coords.append(np.datetime64(f'{year}-01-01') + np.timedelta64(day_of_year - 1, 'D'))
    
    # Process each time slice
    interpolated_slices = []
    successful_slices = 0
    
    for i, slice_data in enumerate(time_slices):
        if (i + 1) % 10 == 0:  # Progress indicator
            print(f"    Processing time slice {i+1}/{len(time_slices)}")
        
        # Find valid points
        valid_mask = np.isfinite(slice_data.values)
        valid_count = valid_mask.sum()
        
        if valid_count < 4:  # Need at least 4 points for interpolation
            interpolated_slices.append(np.full((len(target_lat), len(target_lon)), np.nan))
            continue
        
        # Extract valid coordinates and values
        valid_indices = np.where(valid_mask)
        
        # Handle 2D coordinate arrays
        source_lats = ds_sm.lat.values[valid_indices[0]]
        source_lons = ds_sm.lon.values[valid_indices[1]]
        source_values = slice_data.values[valid_indices[0], valid_indices[1]]
        
        # Perform bilinear interpolation
        try:
            interpolated = griddata(
                (source_lons, source_lats),
                source_values,
                (target_lon_grid, target_lat_grid),
                method='linear',
                fill_value=np.nan
            )
            interpolated_slices.append(interpolated)
            successful_slices += 1
            
        except Exception:
            interpolated_slices.append(np.full((len(target_lat), len(target_lon)), np.nan))
    
    log_done()
    
    log_step("Creating final regridded dataset")
    
    # Create final dataset
    interpolated_array = np.array(interpolated_slices)
    
    # Handle single vs multiple time slices
    if len(time_slices) == 1:
        final_data = interpolated_array[0]  # Remove time dimension for single slice
        final_dims = ['lat', 'lon']
        final_coords = {'lat': target_lat, 'lon': target_lon}
    else:
        final_data = interpolated_array
        final_dims = ['time', 'lat', 'lon']
        final_coords = {'time': time_coords, 'lat': target_lat, 'lon': target_lon}
    
    regridded_ds = xr.Dataset({
        'soil_moisture': xr.DataArray(
            final_data,
            dims=final_dims,
            coords=final_coords,
            attrs={
                'long_name': 'CASM Soil Moisture (bilinear interpolated)',
                'units': 'm3/m3',
                'interpolation_method': 'scipy bilinear interpolation',
                'target_resolution': f'{regrid_resolution}° x {regrid_resolution}°',
                'streak_artifacts': 'eliminated by bilinear interpolation',
                'original_variable': soil_var,
                'successful_interpolations': successful_slices,
                'total_time_slices': len(time_slices)
            }
        )
    })
    
    regridded_ds.attrs.update({
        'title': 'CASM Soil Moisture (regridded with bilinear interpolation)',
        'processing_method': 'scipy bilinear interpolation to eliminate streak artifacts',
        'target_resolution': f'{regrid_resolution}° x {regrid_resolution}°',
        'processing_date': datetime.datetime.now().isoformat(),
        'success_rate': f'{successful_slices}/{len(time_slices)} ({successful_slices/len(time_slices)*100:.1f}%)'
    })
    
    log_done()
    
    print(f"Finished CASM processing. Processed {successful_slices}/{len(time_slices)} time slices successfully.")
    return regridded_ds


def _parse_chunking(chunking_str: Optional[str]) -> Optional[Dict[str, int]]:
    if not chunking_str:
        return None
    try:
        # Accept JSON mapping or shorthand like time:12,lat:180,lon:360
        if chunking_str.strip().startswith("{"):
            parsed = json.loads(chunking_str)
            return {str(k): int(v) for k, v in parsed.items()}
        parts = [p.strip() for p in chunking_str.split(",") if p.strip()]
        mapping: Dict[str, int] = {}
        for part in parts:
            key, val = part.split(":", 1)
            mapping[key.strip()] = int(val.strip())
        return mapping
    except Exception as exc:  # pragma: no cover - defensive
        raise ValueError(
            "Invalid chunking specification. Use JSON or 'time:12,lat:180,lon:360'."
        ) from exc


def process_era5_land_soil_moisture(
    ds_sm: xr.Dataset,
    *,
    mask_file_path: Optional[str] = None,
    regrid_resolution: float = 0.5,
    chunking: Optional[Dict[str, int]] = None,
) -> xr.Dataset:
    """
    Process ERA5-Land soil moisture to create both surface and rootzone products.
    
    Creates two variables:
    - surface_soil_moisture: 0-10cm depth (weighted average of swvl1 + part of swvl2)
    - rootzone_soil_moisture: 0-100cm depth (depth-weighted average of swvl1, swvl2, swvl3)
    
    Parameters:
    - ds_sm: ERA5-Land dataset with swvl1, swvl2, swvl3, swvl4 variables
    - mask_file_path: Optional land mask file
    - regrid_resolution: Target resolution in degrees
    - chunking: Optional dask chunking for memory efficiency
    
    Returns:
    - xr.Dataset with surface_soil_moisture and rootzone_soil_moisture variables
    """
    
    def log_step(message: str) -> None:
        print(f"> {message}")
    
    def log_done() -> None:
        print("  - Completed.")
    
    print("Starting ERA5-Land soil moisture processing")
    
    # Optional chunking for efficiency
    if chunking:
        log_step(f"Applying chunking: {chunking}")
        ds_sm = ds_sm.chunk(chunking)
        log_done()
    
    # ERA5-Land layer depths (in meters)
    # swvl1: 0-7cm, swvl2: 7-28cm, swvl3: 28-100cm, swvl4: 100-189cm
    layer_depths = [0.07, 0.21, 0.72]  # swvl1, swvl2, swvl3 for rootzone
    
    # Check required variables
    required_vars = ['swvl1', 'swvl2', 'swvl3']
    missing_vars = [var for var in required_vars if var not in ds_sm.data_vars]
    if missing_vars:
        raise ValueError(f"Missing required variables: {missing_vars}")
    
    # Load soil moisture layers
    log_step("Loading ERA5-Land soil moisture layers")
    swvl1 = ds_sm['swvl1']  # 0-7cm
    swvl2 = ds_sm['swvl2']  # 7-28cm  
    swvl3 = ds_sm['swvl3']  # 28-100cm
    log_done()
    
    # Optional land mask
    if mask_file_path:
        log_step("Applying land mask")
        ds_mask = xr.open_dataset(mask_file_path)
        land_mask = ds_mask["land"].squeeze("time", drop=True)
        land_mask_aligned, _ = xr.align(land_mask, swvl1, join="override", copy=False)
        # Assume 1=land, 0=ocean
        swvl1 = swvl1.where(land_mask_aligned == 1)
        swvl2 = swvl2.where(land_mask_aligned == 1)
        swvl3 = swvl3.where(land_mask_aligned == 1)
        log_done()
    else:
        log_step("No land mask applied")
        log_done()
    
    # Calculate surface soil moisture (0-10cm)
    # This requires weighted average: swvl1 (0-7cm) + part of swvl2 (7-10cm)
    log_step("Calculating surface soil moisture (0-10cm)")
    
    # swvl1 covers 0-7cm, so we need 3cm from swvl2 to get to 10cm
    # Weighted average: (7cm * swvl1 + 3cm * swvl2) / 10cm
    surface_sm = (0.7 * swvl1 + 0.3 * swvl2)
    surface_sm.name = "surface_soil_moisture"
    surface_sm.attrs.update({
        "units": "m3 m-3",
        "long_name": "Surface Soil Moisture (0-10cm depth)",
        "standard_name": "volume_fraction_of_water_in_soil_layer",
        "depth_range": "0-10cm",
        "calculation": "Weighted average: 0.7*swvl1(0-7cm) + 0.3*swvl2(7-10cm)"
    })
    log_done()
    
    # Calculate rootzone soil moisture (0-100cm)
    # Depth-weighted average of swvl1, swvl2, swvl3
    log_step("Calculating rootzone soil moisture (0-100cm)")
    
    # Depth-weighted average: (depth1*swvl1 + depth2*swvl2 + depth3*swvl3) / total_depth
    total_depth = sum(layer_depths)  # 0.07 + 0.21 + 0.72 = 1.0m
    rootzone_sm = (layer_depths[0] * swvl1 + layer_depths[1] * swvl2 + layer_depths[2] * swvl3) / total_depth
    rootzone_sm.name = "rootzone_soil_moisture"
    rootzone_sm.attrs.update({
        "units": "m3 m-3", 
        "long_name": "Root Zone Soil Moisture (0-100cm depth)",
        "standard_name": "volume_fraction_of_water_in_soil_layer",
        "depth_range": "0-100cm",
        "calculation": f"Depth-weighted average: {layer_depths[0]}m*swvl1 + {layer_depths[1]}m*swvl2 + {layer_depths[2]}m*swvl3 / {total_depth}m"
    })
    log_done()
    
    # Regrid both variables to target grid
    log_step(f"Regridding to {regrid_resolution}° x {regrid_resolution}° target grid")
    
    # Ensure coordinate names are lat/lon before building regridder
    dim_map = {}
    for d in surface_sm.dims:
        dl = d.lower()
        if dl in ("latitude", "y"):
            dim_map[d] = "lat"
        elif dl in ("longitude", "x"):
            dim_map[d] = "lon"
    
    if dim_map:
        surface_sm = surface_sm.rename(dim_map)
        rootzone_sm = rootzone_sm.rename(dim_map)
    
    # Normalize coordinates similar to ERA5-Land: lon -> [-180, 180), lat ascending
    try:
        lon_vals = surface_sm["lon"].values
        if lon_vals.min() < -180 or lon_vals.max() > 180 or lon_vals.min() >= 0:
            new_lon = ((lon_vals + 180) % 360) - 180
            surface_sm = surface_sm.assign_coords(lon=new_lon)
            rootzone_sm = rootzone_sm.assign_coords(lon=new_lon)
        surface_sm = surface_sm.sortby("lon")
        rootzone_sm = rootzone_sm.sortby("lon")
    except Exception:
        pass
    try:
        if np.any(np.diff(surface_sm["lat"].values) < 0):
            surface_sm = surface_sm.sortby("lat")
            rootzone_sm = rootzone_sm.sortby("lat")
    except Exception:
        pass

    # Normalize coordinates to match target grid
    # - Longitudes to [-180, 180)
    # - Latitudes ascending
    try:
        lon_vals = surface_sm["lon"].values
        if lon_vals.min() < -180 or lon_vals.max() > 180 or lon_vals.min() >= 0:
            new_lon = ((lon_vals + 180) % 360) - 180
            surface_sm = surface_sm.assign_coords(lon=new_lon)
            rootzone_sm = rootzone_sm.assign_coords(lon=new_lon)
        # Sort by lon
        surface_sm = surface_sm.sortby("lon")
        rootzone_sm = rootzone_sm.sortby("lon")
    except Exception:
        pass
    try:
        if np.any(np.diff(surface_sm["lat"].values) < 0):
            surface_sm = surface_sm.sortby("lat")
            rootzone_sm = rootzone_sm.sortby("lat")
    except Exception:
        pass
    
    # Create target grid
    target_lat = np.arange(-90 + regrid_resolution / 2, 90, regrid_resolution)
    target_lon = np.arange(-180 + regrid_resolution / 2, 180, regrid_resolution)
    ds_target_grid = xr.Dataset({
        "lat": ("lat", target_lat),
        "lon": ("lon", target_lon),
    })
    
    # Regrid using xESMF if available, otherwise fallback
    if _HAS_XESMF:
        # Regrid surface
        ds_surface = surface_sm.to_dataset()
        regridder_surface = xe.Regridder(
            ds_surface,
            ds_target_grid,
            method="bilinear",
            periodic=True,
            unmapped_to_nan=False,
            ignore_degenerate=True,
            extrap_method="nearest_s2d",
            extrap_num_src_pnts=8,
        )
        surface_regridded = regridder_surface(surface_sm, keep_attrs=True)
        
        # Regrid rootzone
        ds_rootzone = rootzone_sm.to_dataset()
        regridder_rootzone = xe.Regridder(
            ds_rootzone,
            ds_target_grid,
            method="bilinear",
            periodic=True,
            unmapped_to_nan=False,
            ignore_degenerate=True,
            extrap_method="nearest_s2d",
            extrap_num_src_pnts=8,
        )
        rootzone_regridded = regridder_rootzone(rootzone_sm, keep_attrs=True)
        
        regrid_method = "bilinear (xesmf)"
        regridder_info = "xesmf bilinear regridding"
    else:
        # Fallback using xarray interpolation
        var_surface = surface_sm
        var_rootzone = rootzone_sm
        
        # Ensure coordinates named lat/lon for interp
        rename_map = {}
        for k in var_surface.dims:
            kl = k.lower()
            if kl in ("latitude", "y"):
                rename_map[k] = "lat"
            elif kl in ("longitude", "x"):
                rename_map[k] = "lon"
        
        if rename_map:
            var_surface = var_surface.rename(rename_map)
            var_rootzone = var_rootzone.rename(rename_map)
        
        interp_method = "linear" if _HAS_SCIPY else "nearest"
        surface_regridded = var_surface.interp(lat=target_lat, lon=target_lon, method=interp_method)
        rootzone_regridded = var_rootzone.interp(lat=target_lat, lon=target_lon, method=interp_method)
        
        regrid_method = f"{interp_method} (xarray.interp)"
        if _HAS_SCIPY:
            regridder_info = "xesmf not available; used xarray.interp linear (SciPy present)"
        else:
            regridder_info = "xesmf/SciPy not available; used xarray.interp nearest"
    
    log_done()
    
    # Update attributes with regridding info
    surface_regridded.attrs.update({
        "regridding_method": regrid_method,
        "land_mask_applied": f"Based on {mask_file_path}" if mask_file_path else "None (skipped)",
        "source_variables": "swvl1, swvl2 (weighted average for 0-10cm)",
    })
    
    rootzone_regridded.attrs.update({
        "regridding_method": regrid_method,
        "land_mask_applied": f"Based on {mask_file_path}" if mask_file_path else "None (skipped)",
        "source_variables": "swvl1, swvl2, swvl3 (depth-weighted average for 0-100cm)",
        "layer_depths_meters": str(layer_depths),
    })
    
    # Create final dataset
    log_step("Creating final dataset")
    ds_final = xr.Dataset({
        "surface_soil_moisture": surface_regridded,
        "rootzone_soil_moisture": rootzone_regridded
    })
    
    # Update global attributes
    ds_final.attrs = ds_sm.attrs.copy()
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    history_entry = (
        f"{now}: ERA5-Land soil moisture processed and regridded to {regrid_resolution}°x{regrid_resolution}°. "
        f"Created surface (0-10cm) and rootzone (0-100cm) products. "
        f"Regridding: {regrid_method}. "
        f"{'Applied land mask. ' if mask_file_path else 'No land mask applied. '}"
        f"Input source: ERA5-Land monthly means."
    )
    
    existing_history = ds_final.attrs.get("history", "")
    ds_final.attrs["history"] = history_entry + ("\n" + existing_history if existing_history else "")
    ds_final.attrs["title"] = "ERA5-Land Soil Moisture - Surface and Rootzone Products"
    ds_final.attrs["xesmf_regridder_info"] = regridder_info
    ds_final.attrs["processing_method"] = "ERA5-Land specific processing with depth-weighted averaging"
    
    log_done()
    
    print("Finished ERA5-Land processing. Returning dataset with surface and rootzone variables.")
    return ds_final


def process_era5_soil_moisture(
    ds_sm: xr.Dataset,
    *,
    mask_file_path: Optional[str] = None,
    regrid_resolution: float = 0.5,
    chunking: Optional[Dict[str, int]] = None,
) -> xr.Dataset:
    """
    Process ERA5 soil moisture to create both surface and rootzone products.
    
    Creates two variables:
    - surface_soil_moisture: 0-10cm depth (weighted average of swvl1 + part of swvl2)
    - rootzone_soil_moisture: 0-100cm depth (depth-weighted average of swvl1, swvl2, swvl3)
    
    Parameters:
    - ds_sm: ERA5 dataset with swvl1, swvl2, swvl3, swvl4 variables
    - mask_file_path: Optional land mask file
    - regrid_resolution: Target resolution in degrees
    - chunking: Optional dask chunking for memory efficiency
    
    Returns:
    - xr.Dataset with surface_soil_moisture and rootzone_soil_moisture variables
    """
    
    def log_step(message: str) -> None:
        print(f"> {message}")
    
    def log_done() -> None:
        print("  - Completed.")
    
    print("Starting ERA5 soil moisture processing")
    
    # Fix longitude coordinates if in 0-360 format
    log_step("Checking and fixing longitude coordinates")
    ds_sm = _fix_era5_longitude_coordinates(ds_sm)
    log_done()
    
    # Optional chunking for efficiency
    if chunking:
        log_step(f"Applying chunking: {chunking}")
        ds_sm = ds_sm.chunk(chunking)
        log_done()
    
    # ERA5 layer depths (in meters) - similar to ERA5-Land but coarser resolution
    # swvl1: 0-7cm, swvl2: 7-28cm, swvl3: 28-100cm, swvl4: 100-189cm
    layer_depths = [0.07, 0.21, 0.72]  # swvl1, swvl2, swvl3 for rootzone
    
    # Check required variables
    required_vars = ['swvl1', 'swvl2', 'swvl3']
    missing_vars = [var for var in required_vars if var not in ds_sm.data_vars]
    if missing_vars:
        raise ValueError(f"Missing required variables: {missing_vars}")
    
    # Load soil moisture layers
    log_step("Loading ERA5 soil moisture layers")
    swvl1 = ds_sm['swvl1']  # 0-7cm
    swvl2 = ds_sm['swvl2']  # 7-28cm  
    swvl3 = ds_sm['swvl3']  # 28-100cm
    log_done()
    
    # Optional land mask
    if mask_file_path:
        log_step("Applying land mask")
        ds_mask = xr.open_dataset(mask_file_path)
        land_mask = ds_mask["land"].squeeze("time", drop=True)
        land_mask_aligned, _ = xr.align(land_mask, swvl1, join="override", copy=False)
        # Assume 1=land, 0=ocean
        swvl1 = swvl1.where(land_mask_aligned == 1)
        swvl2 = swvl2.where(land_mask_aligned == 1)
        swvl3 = swvl3.where(land_mask_aligned == 1)
        log_done()
    else:
        log_step("No land mask applied")
        log_done()
    
    # Calculate surface soil moisture (0-10cm)
    # This requires weighted average: swvl1 (0-7cm) + part of swvl2 (7-10cm)
    log_step("Calculating surface soil moisture (0-10cm)")
    
    # swvl1 covers 0-7cm, so we need 3cm from swvl2 to get to 10cm
    # Weighted average: (7cm * swvl1 + 3cm * swvl2) / 10cm
    surface_sm = (0.7 * swvl1 + 0.3 * swvl2)
    surface_sm.name = "surface_soil_moisture"
    surface_sm.attrs.update({
        "units": "m3 m-3",
        "long_name": "Surface Soil Moisture (0-10cm depth)",
        "standard_name": "volume_fraction_of_water_in_soil_layer",
        "depth_range": "0-10cm",
        "calculation": "Weighted average: 0.7*swvl1(0-7cm) + 0.3*swvl2(7-10cm)"
    })
    log_done()
    
    # Calculate rootzone soil moisture (0-100cm)
    # Depth-weighted average of swvl1, swvl2, swvl3
    log_step("Calculating rootzone soil moisture (0-100cm)")
    
    # Depth-weighted average: (depth1*swvl1 + depth2*swvl2 + depth3*swvl3) / total_depth
    total_depth = sum(layer_depths)  # 0.07 + 0.21 + 0.72 = 1.0m
    rootzone_sm = (layer_depths[0] * swvl1 + layer_depths[1] * swvl2 + layer_depths[2] * swvl3) / total_depth
    rootzone_sm.name = "rootzone_soil_moisture"
    rootzone_sm.attrs.update({
        "units": "m3 m-3", 
        "long_name": "Root Zone Soil Moisture (0-100cm depth)",
        "standard_name": "volume_fraction_of_water_in_soil_layer",
        "depth_range": "0-100cm",
        "calculation": f"Depth-weighted average: {layer_depths[0]}m*swvl1 + {layer_depths[1]}m*swvl2 + {layer_depths[2]}m*swvl3 / {total_depth}m"
    })
    log_done()
    
    # Regrid both variables to target grid
    log_step(f"Regridding to {regrid_resolution}° x {regrid_resolution}° target grid")
    
    # Ensure coordinate names are lat/lon before building regridder
    dim_map = {}
    for d in surface_sm.dims:
        dl = d.lower()
        if dl in ("latitude", "y"):
            dim_map[d] = "lat"
        elif dl in ("longitude", "x"):
            dim_map[d] = "lon"
    
    if dim_map:
        surface_sm = surface_sm.rename(dim_map)
        rootzone_sm = rootzone_sm.rename(dim_map)
    
    # Create target grid
    target_lat = np.arange(-90 + regrid_resolution / 2, 90, regrid_resolution)
    target_lon = np.arange(-180 + regrid_resolution / 2, 180, regrid_resolution)
    ds_target_grid = xr.Dataset({
        "lat": ("lat", target_lat),
        "lon": ("lon", target_lon),
    })
    
    # Try fast path: block-mean coarsen if integer multiple (e.g., 0.25° -> 0.5°)
    surface_regridded = None
    rootzone_regridded = None
    try:
        if (surface_sm.sizes.get("lat", 0) > 1) and (surface_sm.sizes.get("lon", 0) > 1):
            dlat = float(np.nanmedian(np.abs(np.diff(surface_sm["lat"].values))))
            dlon = float(np.nanmedian(np.abs(np.diff(surface_sm["lon"].values))))
            if np.isfinite(dlat) and np.isfinite(dlon) and dlat > 0 and dlon > 0:
                fac_lat = regrid_resolution / dlat
                fac_lon = regrid_resolution / dlon
                fac_lat_i = max(1, int(round(fac_lat)))
                fac_lon_i = max(1, int(round(fac_lon)))
                if (
                    abs(fac_lat - fac_lat_i) < 1e-3
                    and abs(fac_lon - fac_lon_i) < 1e-3
                    and (surface_sm.sizes["lat"] % fac_lat_i == 0)
                    and (surface_sm.sizes["lon"] % fac_lon_i == 0)
                ):
                    surface_regridded = surface_sm.coarsen(lat=fac_lat_i, lon=fac_lon_i, boundary="trim").mean()
                    rootzone_regridded = rootzone_sm.coarsen(lat=fac_lat_i, lon=fac_lon_i, boundary="trim").mean()
                    # Align to exact target centers when shapes match
                    if surface_regridded.sizes["lat"] == target_lat.size and surface_regridded.sizes["lon"] == target_lon.size:
                        surface_regridded = surface_regridded.assign_coords(lat=target_lat, lon=target_lon)
                    if rootzone_regridded.sizes["lat"] == target_lat.size and rootzone_regridded.sizes["lon"] == target_lon.size:
                        rootzone_regridded = rootzone_regridded.assign_coords(lat=target_lat, lon=target_lon)
                    regrid_method = f"block-mean coarsen (lat x{fac_lat_i}, lon x{fac_lon_i})"
                    regridder_info = "xarray.coarsen mean"
    except Exception:
        surface_regridded = None
        rootzone_regridded = None

    # Regrid using xESMF if available, otherwise fallback
    if surface_regridded is None and _HAS_XESMF:
        # Regrid surface
        ds_surface = surface_sm.to_dataset()
        regridder_surface = xe.Regridder(
            ds_surface, ds_target_grid, method="bilinear", periodic=True, unmapped_to_nan=True, ignore_degenerate=True
        )
        surface_regridded = regridder_surface(surface_sm, keep_attrs=True)
        
        # Regrid rootzone
        ds_rootzone = rootzone_sm.to_dataset()
        regridder_rootzone = xe.Regridder(
            ds_rootzone, ds_target_grid, method="bilinear", periodic=True, unmapped_to_nan=True, ignore_degenerate=True
        )
        rootzone_regridded = regridder_rootzone(rootzone_sm, keep_attrs=True)
        
        regrid_method = "bilinear (xesmf)"
        regridder_info = "xesmf bilinear regridding"
    elif surface_regridded is None:
        # Fallback using xarray interpolation
        var_surface = surface_sm
        var_rootzone = rootzone_sm
        
        # Ensure coordinates named lat/lon for interp
        rename_map = {}
        for k in var_surface.dims:
            kl = k.lower()
            if kl in ("latitude", "y"):
                rename_map[k] = "lat"
            elif kl in ("longitude", "x"):
                rename_map[k] = "lon"
        
        if rename_map:
            var_surface = var_surface.rename(rename_map)
            var_rootzone = var_rootzone.rename(rename_map)
        
        interp_method = "linear" if _HAS_SCIPY else "nearest"
        surface_regridded = var_surface.interp(lat=target_lat, lon=target_lon, method=interp_method)
        rootzone_regridded = var_rootzone.interp(lat=target_lat, lon=target_lon, method=interp_method)
        
        regrid_method = f"{interp_method} (xarray.interp)"
        if _HAS_SCIPY:
            regridder_info = "xesmf not available; used xarray.interp linear (SciPy present)"
        else:
            regridder_info = "xesmf/SciPy not available; used xarray.interp nearest"
    
    log_done()
    
    # Update attributes with regridding info
    surface_regridded.attrs.update({
        "regridding_method": regrid_method,
        "land_mask_applied": f"Based on {mask_file_path}" if mask_file_path else "None (skipped)",
        "source_variables": "swvl1, swvl2 (weighted average for 0-10cm)",
    })
    
    rootzone_regridded.attrs.update({
        "regridding_method": regrid_method,
        "land_mask_applied": f"Based on {mask_file_path}" if mask_file_path else "None (skipped)",
        "source_variables": "swvl1, swvl2, swvl3 (depth-weighted average for 0-100cm)",
        "layer_depths_meters": str(layer_depths),
    })
    
    # Create final dataset
    log_step("Creating final dataset")
    ds_final = xr.Dataset({
        "surface_soil_moisture": surface_regridded,
        "rootzone_soil_moisture": rootzone_regridded
    })
    
    # Update global attributes
    ds_final.attrs = ds_sm.attrs.copy()
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    history_entry = (
        f"{now}: ERA5 soil moisture processed and regridded to {regrid_resolution}°x{regrid_resolution}°. "
        f"Created surface (0-10cm) and rootzone (0-100cm) products. "
        f"Regridding: {regrid_method}. "
        f"{'Applied land mask. ' if mask_file_path else 'No land mask applied. '}"
        f"Input source: ERA5 monthly means."
    )
    
    existing_history = ds_final.attrs.get("history", "")
    ds_final.attrs["history"] = history_entry + ("\n" + existing_history if existing_history else "")
    ds_final.attrs["title"] = "ERA5 Soil Moisture - Surface and Rootzone Products"
    ds_final.attrs["xesmf_regridder_info"] = regridder_info
    ds_final.attrs["processing_method"] = "ERA5 specific processing with depth-weighted averaging"
    
    log_done()
    
    print("Finished ERA5 processing. Returning dataset with surface and rootzone variables.")
    return ds_final


def process_era5_multiyear(
    input_files: List[Path],
    *,
    mask_file_path: Optional[str] = None,
    regrid_resolution: float = 0.5,
    chunking: Optional[Dict[str, int]] = None,
) -> xr.Dataset:
    """
    Process multiple ERA5 year files to create combined surface and rootzone products.
    
    This function combines multiple year files before processing, allowing for long-term analysis.
    
    Parameters:
    - input_files: List of paths to ERA5 year files
    - mask_file_path: Optional land mask file
    - regrid_resolution: Target resolution in degrees
    - chunking: Optional dask chunking for memory efficiency
    
    Returns:
    - xr.Dataset with surface_soil_moisture and rootzone_soil_moisture variables
    """
    
    def log_step(message: str) -> None:
        print(f"> {message}")
    
    def log_done() -> None:
        print("  - Completed.")
    
    print(f"Starting ERA5 multi-year processing for {len(input_files)} files")
    
    # Combine all year files
    log_step("Combining multiple year files")
    datasets = []
    for file_path in input_files:
        print(f"  Loading: {file_path.name}")
        ds = xr.open_dataset(file_path)
        datasets.append(ds)
    
    # Concatenate along time dimension
    combined_ds = xr.concat(datasets, dim='valid_time')
    print(f"  Combined dataset: {combined_ds.dims}")
    log_done()
    
    # Close individual datasets to free memory
    for ds in datasets:
        ds.close()
    
    # Now process the combined dataset using the existing function
    log_step("Processing combined dataset")
    result = process_era5_soil_moisture(
        ds_sm=combined_ds,
        mask_file_path=mask_file_path,
        regrid_resolution=regrid_resolution,
        chunking=chunking
    )
    
    # Update metadata to reflect multi-year processing
    result.attrs["processing_method"] = "ERA5 multi-year processing with depth-weighted averaging"
    result.attrs["input_files"] = str([f.name for f in input_files])
    result.attrs["total_years"] = len(input_files)
    
    print("Finished multi-year ERA5 processing.")
    return result


def process_era5_land_multiyear(
    input_files: List[Path],
    *,
    mask_file_path: Optional[str] = None,
    regrid_resolution: float = 0.5,
    chunking: Optional[Dict[str, int]] = None,
) -> xr.Dataset:
    """
    Process multiple ERA5-Land year files to create combined surface and rootzone products.
    
    This function combines multiple year files before processing, allowing for long-term analysis.
    
    Parameters:
    - input_files: List of paths to ERA5-Land year files
    - mask_file_path: Optional land mask file
    - regrid_resolution: Target resolution in degrees
    - chunking: Optional dask chunking for memory efficiency
    
    Returns:
    - xr.Dataset with surface_soil_moisture and rootzone_soil_moisture variables
    """
    
    def log_step(message: str) -> None:
        print(f"> {message}")
    
    def log_done() -> None:
        print("  - Completed.")
    
    print(f"Starting ERA5-Land multi-year processing for {len(input_files)} files")
    
    # Combine all year files
    log_step("Combining multiple year files")
    datasets = []
    for file_path in input_files:
        print(f"  Loading: {file_path.name}")
        ds = xr.open_dataset(file_path)
        datasets.append(ds)
    
    # Concatenate along time dimension
    combined_ds = xr.concat(datasets, dim='valid_time')
    print(f"  Combined dataset: {combined_ds.dims}")
    log_done()
    
    # Close individual datasets to free memory
    for ds in datasets:
        ds.close()
    
    # Now process the combined dataset using the existing function
    log_step("Processing combined dataset")
    result = process_era5_land_soil_moisture(
        ds_sm=combined_ds,
        mask_file_path=mask_file_path,
        regrid_resolution=regrid_resolution,
        chunking=chunking
    )
    
    # Update metadata to reflect multi-year processing
    result.attrs["processing_method"] = "ERA5-Land multi-year processing with depth-weighted averaging"
    result.attrs["input_files"] = str([f.name for f in input_files])
    result.attrs["total_years"] = len(input_files)
    
    print("Finished multi-year ERA5-Land processing.")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute and regrid root zone soil moisture with optional volumetric conversion.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", help="Path to input NetCDF file")
    parser.add_argument("output", help="Path to output NetCDF file")
    parser.add_argument(
        "--layer-names",
        required=True,
        help="Comma-separated variable names (use a single name when --precomputed is set)",
    )
    parser.add_argument(
        "--layer-depths",
        default=None,
        help="Comma-separated layer depths in meters (required when deriving from layers)",
    )
    parser.add_argument(
        "--precomputed",
        action="store_true",
        help="Use a single precomputed product instead of deriving from layers",
    )
    parser.add_argument("--mask", default=None, help="Optional path to land mask NetCDF with variable 'land'")
    parser.add_argument(
        "--convert-to-volumetric",
        action="store_true",
        help="Convert storage to volumetric fraction using --soil-depth",
    )
    parser.add_argument(
        "--soil-depth",
        type=float,
        default=None,
        help="Depth in meters for volumetric conversion (defaults to sum of layer depths when deriving from layers)",
    )
    parser.add_argument("--res", type=float, default=0.5, help="Target regrid resolution in degrees")
    parser.add_argument(
        "--chunking",
        default=None,
        help="Chunk mapping as JSON or shorthand (e.g., '{\"time\":12}' or 'time:12,lat:180,lon:360')",
    )

    args = parser.parse_args()

    layer_names = [s.strip() for s in args.layer_names.split(",") if s.strip()]
    layer_depths: Optional[List[float]]
    if args.layer_depths is not None:
        layer_depths = [float(s) for s in args.layer_depths.split(",") if s.strip()]
    else:
        layer_depths = None

    ds = _open_dataset_with_fallback(args.input)
    ds_out = process_root_zone_soil_moisture(
        ds_sm=ds,
        layer_names=layer_names,
        layer_depths=layer_depths,
        from_layers=not args.precomputed,
        mask_file_path=args.mask,
        convert_to_volumetric=args.convert_to_volumetric,
        soil_depth_for_conversion=args.soil_depth,
        regrid_resolution=args.res,
        chunking=_parse_chunking(args.chunking),
    )

    # Compression-friendly encoding for typical floats
    var_name = list(ds_out.data_vars)[0]
    encoding = {
        var_name: {
            "_FillValue": np.nan,
            "dtype": "float32",
            "zlib": True,
            "complevel": 4,
        }
    }
    ds_out.to_netcdf(args.output, encoding=encoding)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()


