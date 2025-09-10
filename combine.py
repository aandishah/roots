#!/usr/bin/env python3
"""
Combine all 12 processed soil moisture datasets into a single unified file.

This script:
1. Loads all processed datasets from the output directory
2. Finds the temporal union (earliest start to latest end)
3. Creates a unified dataset with both surface and rootzone soil moisture
4. Fills with NaN where data is unavailable (temporal or variable gaps)
5. Saves to output/COMBINED/combined_soil_moisture.nc
"""

import xarray as xr
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')


def load_processed_datasets() -> Dict[str, xr.Dataset]:
    """Load all processed datasets from the output directory."""
    
    # Define expected files based on what we've processed
    dataset_files = {
        "ERA5": "output/ERA5/era5_processed_1940-2025.nc",
        "ERA5-Land": "output/ERA5-Land/era5-land_processed_1950-2025.nc", 
        "MERRA-2": "output/MERRA-2/merra2_processed_1980-2025.nc",
        "CPC": "output/CPC/cpc_processed_1948-2025.nc",
        "GLEAM": "output/GLEAM/gleam_processed_1980-2024.nc",
        "GLDAS_2.0": "output/GLDAS-2.0/gldas-2v0_processed_1948_2014.nc",
        "GLDAS_2.1": "output/GLDAS-2.1/gldas-2v1_processed_2000_2025.nc",
        "FLDAS": "output/FLDAS/fldas_processed_1982_2025.nc",
        "SMAP_L3": "output/SMAP_L3/smap_l3_processed_2015-2025.nc",
        "CASM": "output/CASM/casm_processed_2002-2020.nc",
        "ESA_CCI": "output/ESA_CCI/esa-cci_processed_1980-2022.nc",
        "SoMo_ML": "output/SoMo_ML/somo_ml_processed_2000-2019.nc"
    }
    
    loaded_datasets = {}
    
    for name, filepath in dataset_files.items():
        file_path = Path(filepath)
        if file_path.exists():
            print(f"Loading {name} from {filepath}...", flush=True)
            try:
                # Prefer decoding times natively
                try:
                    ds = xr.open_dataset(file_path, decode_times=True)
                except Exception as e:
                    print(f"  decode_times=True failed for {name}: {e}. Falling back to manual decode...", flush=True)
                    ds = xr.open_dataset(file_path, decode_times=False)

                # Check for time dimension (might be named differently)
                time_dim = None
                for dim in ['time', 'valid_time']:
                    if dim in ds.dims:
                        time_dim = dim
                        break

                if time_dim is None:
                    print(f"  WARNING: No time dimension found in {name}", flush=True)
                    continue

                # Rename to standard 'time' if needed
                if time_dim != 'time':
                    ds = ds.rename({time_dim: 'time'})

                # If still not datetime64, try light-weight manual decode for common units
                if not np.issubdtype(ds['time'].dtype, np.datetime64):
                    units = ds.time.attrs.get('units', '')
                    try:
                        if 'days since' in units:
                            reference_date = units.split('days since ')[-1]
                            decoded = pd.to_datetime(ds['time'].values, unit='D', origin=pd.Timestamp(reference_date))
                            ds = ds.assign_coords(time=decoded)
                        elif 'hours since' in units:
                            reference_date = units.split('hours since ')[-1]
                            decoded = pd.to_datetime(ds['time'].values, unit='h', origin=pd.Timestamp(reference_date))
                            ds = ds.assign_coords(time=decoded)
                        else:
                            # Last resort: try xarray's CF decoder
                            ds = xr.decode_cf(ds)
                    except Exception as e:
                        print(f"  WARNING: Could not decode time for {name}: {e}", flush=True)
                        continue

                # Ensure we have the expected variables
                has_surface = any(var in ds.data_vars for var in ['surface_soil_moisture', 'volumetric_soil_moisture', 'sm'])
                has_rootzone = any(var in ds.data_vars for var in ['rootzone_soil_moisture'])

                print(f"  Loaded: {len(ds.time)} time steps, surface={has_surface}, rootzone={has_rootzone}", flush=True)
                try:
                    print(f"  Time range: {pd.Timestamp(ds.time.values[0])} to {pd.Timestamp(ds.time.values[-1])}", flush=True)
                except Exception:
                    pass

                loaded_datasets[name] = ds

            except Exception as e:
                print(f"  ERROR loading {name}: {e}", flush=True)
        else:
            print(f"WARNING: File not found for {name}: {filepath}", flush=True)
    
    return loaded_datasets


def standardize_variable_names(ds: xr.Dataset, dataset_name: str) -> xr.Dataset:
    """Standardize variable names to surface_soil_moisture and rootzone_soil_moisture."""
    
    # Define mappings for each dataset
    surface_mappings = {
        "CPC": "volumetric_soil_moisture",  # CPC uses volumetric_soil_moisture
        "CASM": "soil_moisture",            # CASM uses soil_moisture
    }
    
    rootzone_mappings = {
        # Most datasets already use rootzone_soil_moisture
        "CPC": "volumetric_soil_moisture",  # CPC only has one variable
    }
    
    # Create standardized dataset
    standardized = xr.Dataset(coords=ds.coords)
    
    # Handle surface soil moisture
    surface_var = surface_mappings.get(dataset_name, "surface_soil_moisture")
    if surface_var in ds.data_vars:
        standardized["surface_soil_moisture"] = ds[surface_var]
    else:
        # Create NaN-filled array if not available
        print(f"  Creating NaN-filled surface_soil_moisture for {dataset_name}")
        standardized["surface_soil_moisture"] = xr.DataArray(
            np.full((len(ds.time), len(ds.lat), len(ds.lon)), np.nan, dtype=np.float32),
            dims=["time", "lat", "lon"],
            coords={"time": ds.time, "lat": ds.lat, "lon": ds.lon}
        )
    
    # Handle rootzone soil moisture
    rootzone_var = rootzone_mappings.get(dataset_name, "rootzone_soil_moisture")
    if rootzone_var in ds.data_vars:
        standardized["rootzone_soil_moisture"] = ds[rootzone_var]
    elif dataset_name in ["CPC", "ESA_CCI", "SoMo_ML"]:
        # These datasets only have surface - duplicate surface for rootzone
        print(f"  Duplicating surface for rootzone in {dataset_name}")
        standardized["rootzone_soil_moisture"] = standardized["surface_soil_moisture"].copy()
    else:
        # Create NaN-filled array if not available
        print(f"  Creating NaN-filled rootzone_soil_moisture for {dataset_name}")
        standardized["rootzone_soil_moisture"] = xr.DataArray(
            np.full((len(ds.time), len(ds.lat), len(ds.lon)), np.nan, dtype=np.float32),
            dims=["time", "lat", "lon"],
            coords={"time": ds.time, "lat": ds.lat, "lon": ds.lon}
        )
    
    # Add dataset name as attribute
    standardized.attrs['source_dataset'] = dataset_name
    
    return standardized


def find_temporal_union(datasets: Dict[str, xr.Dataset]) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """Find the earliest start and latest end across all datasets."""
    
    min_time = None
    max_time = None
    
    for name, ds in datasets.items():
        ds_min = pd.Timestamp(ds.time.values[0])
        ds_max = pd.Timestamp(ds.time.values[-1])
        
        if min_time is None or ds_min < min_time:
            min_time = ds_min
        if max_time is None or ds_max > max_time:
            max_time = ds_max
    
    print(f"\nTemporal union: {min_time} to {max_time}", flush=True)
    return min_time, max_time


def create_unified_grid() -> Tuple[np.ndarray, np.ndarray]:
    """Create the standard 0.5x0.5 degree grid."""
    lon = np.arange(-179.75, 180, 0.5)
    lat = np.arange(-89.75, 90, 0.5)
    return lat, lon


def combine_datasets(datasets: Dict[str, xr.Dataset]) -> xr.Dataset:
    """Combine all datasets into a single unified dataset."""
    
    if not datasets:
        raise ValueError("No datasets to combine!")
    
    # Standardize variable names
    print("\nStandardizing variable names...")
    standardized_datasets = {}
    for name, ds in datasets.items():
        print(f"\nProcessing {name}...")
        standardized_datasets[name] = standardize_variable_names(ds, name)
    
    # Find temporal union
    min_time, max_time = find_temporal_union(standardized_datasets)
    
    # Create unified monthly time axis
    time_range = pd.date_range(start=min_time, end=max_time, freq='MS')
    print(f"Unified time axis: {len(time_range)} months", flush=True)
    
    # Create unified spatial grid
    lat, lon = create_unified_grid()
    print(f"Unified spatial grid: {len(lat)} x {len(lon)} (0.5° resolution)", flush=True)
    
    # Initialize combined arrays - one for each dataset
    surface_arrays = {}
    rootzone_arrays = {}
    
    # Process each dataset
    for name, ds in standardized_datasets.items():
        print(f"\nAligning {name} to unified grid...", flush=True)

        # Create full-size arrays filled with NaN
        surface_full = np.full((len(time_range), len(lat), len(lon)), np.nan, dtype=np.float32)
        rootzone_full = np.full((len(time_range), len(lat), len(lon)), np.nan, dtype=np.float32)

        # Check spatial grid match once (with tolerance)
        lat_match = np.allclose(ds.lat.values, lat, rtol=1e-6, atol=1e-6)
        lon_match = np.allclose(ds.lon.values, lon, rtol=1e-6, atol=1e-6)
        grid_match = lat_match and lon_match
        
        if not grid_match:
            print(f"  WARNING: {name} grid mismatch (lat {ds.lat.values.shape} vs {lat.shape}, lon {ds.lon.values.shape} vs {lon.shape}); interpolating to target grid", flush=True)
            # Interpolate to target grid
            try:
                ds = ds.interp(lat=lat, lon=lon, method='linear')
                print(f"  Successfully interpolated {name} to target grid", flush=True)
                grid_match = True
            except Exception as e:
                print(f"  ERROR: Failed to interpolate {name}: {e}", flush=True)
                continue

        # Vectorized monthly alignment: map every time to month start
        try:
            years = ds.time.dt.year.values
            months = ds.time.dt.month.values
            month_starts = pd.to_datetime({
                'year': years,
                'month': months,
                'day': np.ones_like(years)
            })
        except Exception:
            # Fallback using pandas conversion
            month_starts = pd.DatetimeIndex(pd.to_datetime(ds.time.values)).to_period('M').to_timestamp()

        ds_month = ds.assign_coords(time=month_starts)
        # If duplicates exist within a month, average them (defensive)
        ds_month = ds_month.groupby('time').mean(dim='time')

        # Reindex to unified time axis (fills gaps with NaN)
        ds_aligned = ds_month.reindex(time=time_range)

        if lat_match and lon_match:
            # Direct vectorized assignment
            surface_full[:, :, :] = ds_aligned['surface_soil_moisture'].values
            rootzone_full[:, :, :] = ds_aligned['rootzone_soil_moisture'].values

        # Store arrays
        surface_arrays[name] = surface_full
        rootzone_arrays[name] = rootzone_full

        # Count valid data
        valid_surface = np.sum(~np.isnan(surface_full))
        valid_rootzone = np.sum(~np.isnan(rootzone_full))
        total_cells = len(time_range) * len(lat) * len(lon)
        print(f"  Valid data: surface={valid_surface/total_cells:.1%}, rootzone={valid_rootzone/total_cells:.1%}", flush=True)
    
    # Create combined dataset with all individual datasets
    print("\nCreating combined dataset...", flush=True)
    combined = xr.Dataset(coords={
        "time": time_range,
        "lat": lat,
        "lon": lon
    })
    
    # Add each dataset's data as separate variables
    for name in surface_arrays:
        safe_name = name.replace(".", "_").replace("-", "_")
        combined[f"{safe_name}_surface"] = xr.DataArray(
            surface_arrays[name],
            dims=["time", "lat", "lon"],
            coords={"time": time_range, "lat": lat, "lon": lon},
            attrs={
                "units": "m^3/m^3",
                "long_name": f"{name} surface soil moisture",
                "source": name
            }
        )
        combined[f"{safe_name}_rootzone"] = xr.DataArray(
            rootzone_arrays[name],
            dims=["time", "lat", "lon"], 
            coords={"time": time_range, "lat": lat, "lon": lon},
            attrs={
                "units": "m^3/m^3",
                "long_name": f"{name} root zone soil moisture",
                "source": name
            }
        )
    
    # Add ensemble mean (excluding NaN values)
    print("\nCalculating ensemble statistics...", flush=True)
    
    # Calculate ensemble statistics more efficiently using xarray
    print("  Creating temporary xarray datasets for ensemble calculations...", flush=True)
    temp_surface_datasets = []
    temp_rootzone_datasets = []
    
    for name, surface_arr in surface_arrays.items():
        temp_ds = xr.Dataset({
            'surface': xr.DataArray(surface_arr, dims=['time', 'lat', 'lon']),
            'rootzone': xr.DataArray(rootzone_arrays[name], dims=['time', 'lat', 'lon'])
        }, coords={'time': time_range, 'lat': lat, 'lon': lon})
        temp_surface_datasets.append(temp_ds.surface)
        temp_rootzone_datasets.append(temp_ds.rootzone)
    
    # Concatenate along new ensemble dimension
    surface_ensemble = xr.concat(temp_surface_datasets, dim='ensemble')
    rootzone_ensemble = xr.concat(temp_rootzone_datasets, dim='ensemble')
    
    # Calculate statistics
    surface_mean = surface_ensemble.mean(dim='ensemble', skipna=True).values
    surface_std = surface_ensemble.std(dim='ensemble', skipna=True).values
    surface_count = surface_ensemble.count(dim='ensemble').values
    
    rootzone_mean = rootzone_ensemble.mean(dim='ensemble', skipna=True).values
    rootzone_std = rootzone_ensemble.std(dim='ensemble', skipna=True).values
    rootzone_count = rootzone_ensemble.count(dim='ensemble').values
    
    # Add ensemble variables
    combined["ensemble_mean_surface"] = xr.DataArray(
        surface_mean,
        dims=["time", "lat", "lon"],
        coords={"time": time_range, "lat": lat, "lon": lon},
        attrs={
            "units": "m^3/m^3",
            "long_name": "Ensemble mean surface soil moisture",
            "description": "Mean across all available datasets"
        }
    )
    
    combined["ensemble_mean_rootzone"] = xr.DataArray(
        rootzone_mean,
        dims=["time", "lat", "lon"],
        coords={"time": time_range, "lat": lat, "lon": lon},
        attrs={
            "units": "m^3/m^3",
            "long_name": "Ensemble mean root zone soil moisture",
            "description": "Mean across all available datasets"
        }
    )
    
    combined["ensemble_std_surface"] = xr.DataArray(
        surface_std,
        dims=["time", "lat", "lon"],
        coords={"time": time_range, "lat": lat, "lon": lon},
        attrs={
            "units": "m^3/m^3",
            "long_name": "Ensemble standard deviation surface soil moisture",
            "description": "Standard deviation across all available datasets"
        }
    )
    
    combined["ensemble_std_rootzone"] = xr.DataArray(
        rootzone_std,
        dims=["time", "lat", "lon"],
        coords={"time": time_range, "lat": lat, "lon": lon},
        attrs={
            "units": "m^3/m^3",
            "long_name": "Ensemble standard deviation root zone soil moisture",
            "description": "Standard deviation across all available datasets"
        }
    )
    
    combined["ensemble_count_surface"] = xr.DataArray(
        surface_count.astype(np.int8),
        dims=["time", "lat", "lon"],
        coords={"time": time_range, "lat": lat, "lon": lon},
        attrs={
            "long_name": "Number of datasets with valid surface soil moisture",
            "description": "Count of non-NaN values across ensemble"
        }
    )
    
    combined["ensemble_count_rootzone"] = xr.DataArray(
        rootzone_count.astype(np.int8),
        dims=["time", "lat", "lon"],
        coords={"time": time_range, "lat": lat, "lon": lon},
        attrs={
            "long_name": "Number of datasets with valid root zone soil moisture",
            "description": "Count of non-NaN values across ensemble"
        }
    )
    
    # Global attributes
    combined.attrs = {
        "title": "Combined Soil Moisture Dataset",
        "description": "Unified soil moisture dataset combining 12 different products",
        "datasets_included": ", ".join(sorted(surface_arrays.keys())),
        "temporal_coverage": f"{min_time.strftime('%Y-%m-%d')} to {max_time.strftime('%Y-%m-%d')}",
        "spatial_resolution": "0.5 degrees",
        "temporal_resolution": "monthly",
        "units": "volumetric soil moisture (m^3/m^3)",
        "created": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "notes": "NaN values indicate no data available from that dataset for that time/location"
    }
    
    return combined


def save_combined_dataset(combined: xr.Dataset, output_path: Path):
    """Save the combined dataset with appropriate compression."""
    
    print(f"\nSaving combined dataset to {output_path}...")
    
    # Create encoding for all variables
    encoding = {}
    for var in combined.data_vars:
        if combined[var].dtype == np.float32 or combined[var].dtype == np.float64:
            encoding[var] = {
                "zlib": True,
                "complevel": 4,
                "dtype": "float32",
                "_FillValue": np.nan
            }
        else:  # Integer types (like ensemble_count)
            encoding[var] = {
                "zlib": True,
                "complevel": 4,
                "dtype": combined[var].dtype
            }
    
    # Save
    combined.to_netcdf(output_path, encoding=encoding)
    
    # Report file size
    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Saved: {file_size_mb:.1f} MB")


def combine_streaming(datasets: Dict[str, xr.Dataset], output_path: Path) -> None:
    """Stream-write the combined dataset so the file grows incrementally on disk.

    - Normalizes each dataset to monthly start timestamps
    - Assumes all datasets are already on the 0.5° grid
    - Writes one month at a time to the NetCDF file (unlimited time dim)
    - Computes ensemble stats per-month on the fly
    """
    import netCDF4 as nc

    # Target spatial grid (0.5°)
    lat, lon = create_unified_grid()

    # Standardize variable names and normalize monthly times
    print("\nPreparing datasets for streaming...", flush=True)
    standardized: Dict[str, xr.Dataset] = {}
    for name, ds in datasets.items():
        print(f"  Standardizing {name}...", flush=True)
        std = standardize_variable_names(ds, name)
        # ERA5-specific normalization: align lon/lat exactly to target grid
        if name == 'ERA5':
            try:
                # Normalize longitudes to [-180,180)
                lon_vals = std['lon'].values
                if lon_vals.min() >= 0 or lon_vals.max() > 180:
                    new_lon = ((lon_vals + 180) % 360) - 180
                    std = std.assign_coords(lon=new_lon)
                # Ensure ascending latitude
                if np.any(np.diff(std['lat'].values) < 0):
                    std = std.sortby('lat')
                # Sort longitudes and interpolate to exact target grid if needed
                std = std.sortby('lon')
                if not ((std['lat'].values.shape == lat.shape and np.allclose(std['lat'].values, lat)) and 
                        (std['lon'].values.shape == lon.shape and np.allclose(std['lon'].values, lon))):
                    std = std.interp(lat=lat, lon=lon, method='nearest')
            except Exception as e:
                print(f"    WARNING: ERA5 normalization failed: {e}", flush=True)
        # Normalize time to month start (avoid loading data)
        try:
            years = std.time.dt.year.values
            months = std.time.dt.month.values
            month_starts = pd.to_datetime({'year': years, 'month': months, 'day': np.ones_like(years)})
        except Exception:
            month_starts = pd.DatetimeIndex(pd.to_datetime(std.time.values)).to_period('M').to_timestamp()
        std = std.assign_coords(time=month_starts)
        # If duplicates per month exist, pick the first (datasets are monthly already)
        std = std.groupby('time').first()
        standardized[name] = std

    # Build unified time axis as full contiguous monthly range (union coverage)
    all_times: List[pd.Timestamp] = []
    for std in standardized.values():
        all_times.extend(pd.to_datetime(std.time.values))
    if not all_times:
        raise ValueError("No time coordinates found across datasets")
    min_time = pd.Timestamp(min(all_times)).to_period('M').to_timestamp()
    max_time = pd.Timestamp(max(all_times)).to_period('M').to_timestamp()
    time_range = pd.date_range(min_time, max_time, freq='MS')
    print(f"Unified time axis (streaming): {len(time_range)} months from {min_time} to {max_time}", flush=True)

    # Verify spatial grid matches (tolerant) for each dataset once
    grid_ok: Dict[str, bool] = {}
    for name, std in standardized.items():
        lat_vals = std.lat.values
        lon_vals = std.lon.values
        lat_match = (lat_vals.shape == lat.shape) and np.allclose(lat_vals, lat, rtol=1e-6, atol=1e-6)
        lon_match = (lon_vals.shape == lon.shape) and np.allclose(lon_vals, lon, rtol=1e-6, atol=1e-6)
        ok = bool(lat_match and lon_match)
        
        # If grid doesn't match, try to interpolate
        if not ok:
            print(f"  WARNING: {name} grid mismatch (lat {lat_vals.shape} vs {lat.shape}, lon {lon_vals.shape} vs {lon.shape}); interpolating to target grid", flush=True)
            try:
                standardized[name] = standardized[name].interp(lat=lat, lon=lon, method='linear')
                print(f"  Successfully interpolated {name} to target grid", flush=True)
                ok = True
            except Exception as e:
                print(f"  ERROR: Failed to interpolate {name}: {e}", flush=True)
        
        grid_ok[name] = ok
        if not ok:
            print(f"  WARNING: {name} grid mismatch (lat {lat_vals.shape} vs {lat.shape}, lon {lon_vals.shape} vs {lon.shape}); values will be left NaN", flush=True)

    # Create NetCDF file with unlimited time dim
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    ds_nc = nc.Dataset(str(output_path), 'w', format='NETCDF4')
    try:
        # Dimensions
        ds_nc.createDimension('time', None)
        ds_nc.createDimension('lat', len(lat))
        ds_nc.createDimension('lon', len(lon))

        # Coordinate variables
        time_var = ds_nc.createVariable('time', 'i4', ('time',))
        time_var.units = 'days since 1970-01-01 00:00:00'
        time_var.calendar = 'standard'
        time_var.long_name = 'time'

        lat_var = ds_nc.createVariable('lat', 'f4', ('lat',))
        lat_var.units = 'degrees_north'
        lat_var.long_name = 'latitude'
        lat_var[:] = lat.astype('float32')

        lon_var = ds_nc.createVariable('lon', 'f4', ('lon',))
        lon_var.units = 'degrees_east'
        lon_var.long_name = 'longitude'
        lon_var[:] = lon.astype('float32')

        # Create per-dataset variables
        zkwargs = dict(zlib=True, complevel=4, shuffle=True, fill_value=np.nan)
        var_handles = {}
        for name in sorted(standardized.keys()):
            safe = name.replace('.', '_').replace('-', '_')
            v_s = ds_nc.createVariable(f'{safe}_surface', 'f4', ('time', 'lat', 'lon'), **zkwargs)
            v_s.units = 'm^3/m^3'
            v_s.long_name = f'{name} surface soil moisture'
            v_r = ds_nc.createVariable(f'{safe}_rootzone', 'f4', ('time', 'lat', 'lon'), **zkwargs)
            v_r.units = 'm^3/m^3'
            v_r.long_name = f'{name} root zone soil moisture'
            var_handles[name] = (v_s, v_r)

        # Ensemble variables
        ens_mean_s = ds_nc.createVariable('ensemble_mean_surface', 'f4', ('time', 'lat', 'lon'), **zkwargs)
        ens_mean_s.units = 'm^3/m^3'
        ens_mean_s.long_name = 'Ensemble mean surface soil moisture'
        ens_std_s = ds_nc.createVariable('ensemble_std_surface', 'f4', ('time', 'lat', 'lon'), **zkwargs)
        ens_std_s.units = 'm^3/m^3'
        ens_std_s.long_name = 'Ensemble standard deviation surface soil moisture'
        ens_cnt_s = ds_nc.createVariable('ensemble_count_surface', 'i1', ('time', 'lat', 'lon'))
        ens_cnt_s.long_name = 'Number of datasets with valid surface soil moisture'

        ens_mean_r = ds_nc.createVariable('ensemble_mean_rootzone', 'f4', ('time', 'lat', 'lon'), **zkwargs)
        ens_mean_r.units = 'm^3/m^3'
        ens_mean_r.long_name = 'Ensemble mean root zone soil moisture'
        ens_std_r = ds_nc.createVariable('ensemble_std_rootzone', 'f4', ('time', 'lat', 'lon'), **zkwargs)
        ens_std_r.units = 'm^3/m^3'
        ens_std_r.long_name = 'Ensemble standard deviation root zone soil moisture'
        ens_cnt_r = ds_nc.createVariable('ensemble_count_rootzone', 'i1', ('time', 'lat', 'lon'))
        ens_cnt_r.long_name = 'Number of datasets with valid root zone soil moisture'

        # Global attributes
        ds_nc.title = 'Combined Soil Moisture Dataset'
        ds_nc.description = 'Unified soil moisture dataset combining multiple products (streaming)'
        ds_nc.datasets_included = ', '.join(sorted(standardized.keys()))
        ds_nc.spatial_resolution = '0.5 degrees'
        ds_nc.temporal_resolution = 'monthly'
        ds_nc.units = 'volumetric soil moisture (m^3/m^3)'

        # Precompute per-dataset lookup dict from (year, month) -> index
        lookups: Dict[str, Dict[tuple, int]] = {}
        for name, std in standardized.items():
            idx_map: Dict[tuple, int] = {}
            std_times = pd.to_datetime(std.time.values)
            for j, tt in enumerate(std_times):
                idx_map[(tt.year, tt.month)] = j
            lookups[name] = idx_map

        # Stream write month by month
        for i, tt in enumerate(time_range):
            # Write time coordinate
            days_since_epoch = np.int32((tt - pd.Timestamp('1970-01-01')).days)
            time_var[i] = days_since_epoch

            # Collect per-dataset slices for ensemble
            surf_slices = []
            root_slices = []

            for name in standardized.keys():
                v_s, v_r = var_handles[name]
                std = standardized[name]
                idx = lookups[name].get((tt.year, tt.month))
                if idx is not None:
                    # Ensure grids match; if not, leave as NaN
                    if grid_ok.get(name, False):
                        s = std['surface_soil_moisture'].isel(time=idx).values.astype('float32', copy=False)
                        r = std['rootzone_soil_moisture'].isel(time=idx).values.astype('float32', copy=False)
                        v_s[i, :, :] = s
                        v_r[i, :, :] = r
                        surf_slices.append(s)
                        root_slices.append(r)
                else:
                    # No data this month; leave as fill
                    pass

            # Ensemble stats (on the fly)
            if surf_slices:
                surf_stack = np.stack(surf_slices, axis=0)
                ens_mean_s[i, :, :] = np.nanmean(surf_stack, axis=0).astype('float32')
                ens_std_s[i, :, :] = np.nanstd(surf_stack, axis=0).astype('float32')
                ens_cnt_s[i, :, :] = np.sum(~np.isnan(surf_stack), axis=0).astype('int8')
            # If no slices, leave as fill/default

            if root_slices:
                root_stack = np.stack(root_slices, axis=0)
                ens_mean_r[i, :, :] = np.nanmean(root_stack, axis=0).astype('float32')
                ens_std_r[i, :, :] = np.nanstd(root_stack, axis=0).astype('float32')
                ens_cnt_r[i, :, :] = np.sum(~np.isnan(root_stack), axis=0).astype('int8')

            # Ensure data is flushed so file size grows
            ds_nc.sync()

            if (i + 1) % 12 == 0 or i == 0 or (i + 1) == len(time_range):
                print(f"  Wrote {i+1}/{len(time_range)} months ({tt.strftime('%Y-%m')})", flush=True)

    finally:
        ds_nc.close()
        print(f"\n✅ Streaming combination complete → {output_path}", flush=True)

def main():
    """Main execution function."""
    
    print("=" * 80)
    print("COMBINING SOIL MOISTURE DATASETS")
    print("=" * 80)
    
    # Create output directory
    output_dir = Path("output/COMBINED")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load all datasets
    datasets = load_processed_datasets()
    
    if not datasets:
        print("\nERROR: No datasets found to combine!")
        return
    
    print(f"\nLoaded {len(datasets)} datasets successfully")
    
    # Stream-write combined dataset so file grows incrementally
    output_path = output_dir / "combined_soil_moisture.nc"
    combine_streaming(datasets, output_path)


if __name__ == "__main__":
    main()
