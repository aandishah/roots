"""
Memory-efficient chunked processing for large soil moisture datasets.

This module handles large files (like 10GB+ ERA5-Land) by processing them in time chunks
to avoid memory overflow while providing progress tracking.
"""

from __future__ import annotations

import gc
import os
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import xarray as xr

try:
    from tqdm import tqdm
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False
    # Simple fallback progress indicator
    class tqdm:
        def __init__(self, iterable=None, total=None, desc=None, **kwargs):
            self.iterable = iterable
            self.total = total or (len(iterable) if iterable else 0)
            self.desc = desc or "Processing"
            self.n = 0
            
        def __iter__(self):
            if self.iterable:
                for item in self.iterable:
                    yield item
                    self.update(1)
            
        def update(self, n=1):
            self.n += n
            if self.total > 0:
                percent = (self.n / self.total) * 100
                print(f"\r{self.desc}: {self.n}/{self.total} ({percent:.1f}%)", end="", flush=True)
            
        def close(self):
            print()  # New line after progress
            
        def __enter__(self):
            return self
            
        def __exit__(self, *args):
            self.close()

from .soil_moisture_prep import _open_dataset_with_fallback

try:
    import xesmf as xe
    _HAS_XESMF = True
except Exception:
    xe = None
    _HAS_XESMF = False

try:
    import scipy
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


def get_memory_usage_mb() -> float:
    """Get current memory usage in MB."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1024 / 1024
    except ImportError:
        return 0.0  # Return 0 if psutil not available


def estimate_chunk_size(file_size_gb: float, available_memory_gb: float = 4.0) -> int:
    """
    Estimate optimal chunk size for time dimension based on file size and available memory.
    
    Args:
        file_size_gb: Size of input file in GB
        available_memory_gb: Available memory for processing in GB (default: 4GB)
    
    Returns:
        Recommended chunk size for time dimension
    """
    # Conservative estimate: use ~25% of available memory for input data
    # and leave room for regridding operations which can be memory intensive
    safety_factor = 0.25
    max_memory_for_chunk = available_memory_gb * safety_factor
    
    # Estimate chunk size based on file size ratio
    chunk_ratio = max_memory_for_chunk / file_size_gb
    
    # Default to at least 1 time step, but not more than 50 to avoid too small chunks
    min_chunk = 1
    max_chunk = 50
    
    # For very large files, use smaller chunks
    if file_size_gb > 10:
        estimated_chunk = max(min_chunk, min(max_chunk, int(chunk_ratio * 100)))
    else:
        estimated_chunk = max_chunk
    
    return estimated_chunk


def process_large_dataset_chunked(
    input_path: str,
    output_path: str,
    layer_names: List[str],
    layer_depths: Optional[List[float]] = None,
    *,
    from_layers: bool = True,
    convert_to_volumetric: bool = False,
    soil_depth_for_conversion: Optional[float] = None,
    regrid_resolution: float = 0.5,
    time_chunk_size: Optional[int] = None,
    mask_file_path: Optional[str] = None,
    progress_desc: str = "Processing",
) -> None:
    """
    Process a large dataset in time chunks to avoid memory issues.
    
    Args:
        input_path: Path to input NetCDF file
        output_path: Path for output NetCDF file
        layer_names: Variable names for processing
        layer_depths: Layer depths in meters (required if from_layers=True)
        from_layers: If True, derive from multiple layers; else use precomputed
        convert_to_volumetric: Convert storage to volumetric fraction
        soil_depth_for_conversion: Depth for volumetric conversion
        regrid_resolution: Target resolution in degrees
        time_chunk_size: Number of time steps per chunk (auto-estimated if None)
        mask_file_path: Optional land mask file
        progress_desc: Description for progress bar
    """
    
    print(f"Starting chunked processing of {input_path}")
    print(f"Output will be saved to {output_path}")
    
    # Get file size for chunk estimation
    file_size_gb = os.path.getsize(input_path) / (1024**3)
    print(f"Input file size: {file_size_gb:.1f} GB")
    
    # Open dataset to get metadata and time dimension
    print("Opening dataset to analyze structure...")
    with _open_dataset_with_fallback(input_path) as ds:
        time_dim_name = None
        for dim in ds.dims:
            if dim.lower() in ('time', 'valid_time', 'forecast_time'):
                time_dim_name = dim
                break
        
        if time_dim_name is None:
            raise ValueError("Could not find time dimension in dataset")
        
        total_time_steps = ds.sizes[time_dim_name]
        print(f"Found {total_time_steps} time steps in dimension '{time_dim_name}'")
        
        # Estimate chunk size if not provided
        if time_chunk_size is None:
            time_chunk_size = estimate_chunk_size(file_size_gb)
        
        print(f"Using chunk size: {time_chunk_size} time steps")
        
        # Create target grid for regridding
        target_lat = np.arange(-90 + regrid_resolution / 2, 90, regrid_resolution)
        target_lon = np.arange(-180 + regrid_resolution / 2, 180, regrid_resolution)
        ds_target_grid = xr.Dataset({
            "lat": ("lat", target_lat),
            "lon": ("lon", target_lon),
        })
        
        # Load land mask if provided
        land_mask = None
        if mask_file_path:
            print(f"Loading land mask from {mask_file_path}")
            ds_mask = _open_dataset_with_fallback(mask_file_path)
            land_mask = ds_mask["land"].squeeze("time", drop=True)
            ds_mask.close()
        
        # Copy global attributes for final dataset
        global_attrs = ds.attrs.copy()
    
    # Calculate number of chunks
    num_chunks = (total_time_steps + time_chunk_size - 1) // time_chunk_size
    print(f"Will process {num_chunks} chunks")
    
    # Process chunks
    processed_chunks = []
    temp_files = []
    
    try:
        with tqdm(total=num_chunks, desc=progress_desc) as pbar:
            for chunk_idx in range(num_chunks):
                start_idx = chunk_idx * time_chunk_size
                end_idx = min(start_idx + time_chunk_size, total_time_steps)
                
                pbar.set_description(f"{progress_desc} chunk {chunk_idx+1}/{num_chunks}")
                
                # Load chunk
                with _open_dataset_with_fallback(input_path) as ds:
                    chunk_slice = {time_dim_name: slice(start_idx, end_idx)}
                    ds_chunk = ds.isel(chunk_slice).load()
                
                # Process chunk
                processed_chunk = _process_chunk(
                    ds_chunk=ds_chunk,
                    layer_names=layer_names,
                    layer_depths=layer_depths,
                    from_layers=from_layers,
                    convert_to_volumetric=convert_to_volumetric,
                    soil_depth_for_conversion=soil_depth_for_conversion,
                    ds_target_grid=ds_target_grid,
                    land_mask=land_mask,
                )
                
                # Save chunk to temporary file to free memory
                temp_file = tempfile.NamedTemporaryFile(
                    suffix=f"_chunk_{chunk_idx}.nc", 
                    delete=False,
                    dir=os.path.dirname(output_path)
                )
                temp_file.close()
                
                processed_chunk.to_netcdf(temp_file.name)
                temp_files.append(temp_file.name)
                
                # Clean up memory
                del ds_chunk, processed_chunk
                gc.collect()
                
                pbar.update(1)
                
                # Log memory usage
                if chunk_idx % 5 == 0:  # Every 5 chunks
                    mem_mb = get_memory_usage_mb()
                    pbar.set_postfix(memory_mb=f"{mem_mb:.0f}")
    
        # Combine all chunks
        print("Combining processed chunks...")
        chunk_datasets = []
        for temp_file in temp_files:
            chunk_ds = _open_dataset_with_fallback(temp_file)
            chunk_datasets.append(chunk_ds)
        
        # Concatenate along time dimension
        final_ds = xr.concat(chunk_datasets, dim=time_dim_name)
        
        # Update global attributes
        final_ds.attrs.update(global_attrs)
        
        # Add processing history
        import datetime
        now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        history_entry = (
            f"{now}: Processed in {num_chunks} time chunks of {time_chunk_size} steps each "
            f"using chunked regridding to 0.5x0.5 deg. "
            f"Input file: {os.path.basename(input_path)}"
        )
        existing_history = final_ds.attrs.get("history", "")
        final_ds.attrs["history"] = history_entry + ("\n" + existing_history if existing_history else "")
        
        # Save final result with compression
        print(f"Saving final result to {output_path}")
        var_name = list(final_ds.data_vars)[0]
        encoding = {
            var_name: {
                "_FillValue": np.nan,
                "dtype": "float32", 
                "zlib": True,
                "complevel": 4,
            }
        }
        final_ds.to_netcdf(output_path, encoding=encoding)
        
        # Close chunk datasets
        for chunk_ds in chunk_datasets:
            chunk_ds.close()
        
        print(f"Successfully saved {output_path}")
        
    finally:
        # Clean up temporary files
        for temp_file in temp_files:
            try:
                os.unlink(temp_file)
            except OSError:
                pass


def _process_chunk(
    ds_chunk: xr.Dataset,
    layer_names: List[str],
    layer_depths: Optional[List[float]],
    from_layers: bool,
    convert_to_volumetric: bool,
    soil_depth_for_conversion: Optional[float],
    ds_target_grid: xr.Dataset,
    land_mask: Optional[xr.DataArray],
) -> xr.Dataset:
    """Process a single time chunk."""
    
    # Handle coordinate name variations
    dim_map = {}
    for d in ds_chunk.dims:
        dl = d.lower()
        if dl in ("latitude", "y"):
            dim_map[d] = "lat"
        elif dl in ("longitude", "x"):
            dim_map[d] = "lon"
    if dim_map:
        ds_chunk = ds_chunk.rename(dim_map)
    
    if from_layers:
        if layer_depths is None:
            raise ValueError("layer_depths required when from_layers=True")
        
        # Load layers and compute root zone storage
        sm_layers = [ds_chunk[name] for name in layer_names]
        
        # Apply land mask if provided
        if land_mask is not None:
            land_mask_aligned, _ = xr.align(land_mask, sm_layers[0], join="override", copy=False)
            sm_layers = [sm.where(land_mask_aligned == 1) for sm in sm_layers]
        
        # Compute root zone storage
        root_zone_sm = sum([sm * depth for sm, depth in zip(sm_layers, layer_depths)])
        root_zone_sm.name = "root_zone_sm"
    else:
        # Use precomputed variable
        if len(layer_names) != 1:
            raise ValueError("When from_layers=False, layer_names must contain only one variable")
        
        root_zone_sm = ds_chunk[layer_names[0]]
        root_zone_sm.name = layer_names[0]
        
        # Apply land mask if provided
        if land_mask is not None:
            land_mask_aligned, _ = xr.align(land_mask, root_zone_sm, join="override", copy=False)
            root_zone_sm = root_zone_sm.where(land_mask_aligned == 1)
    
    # Convert to dataset for regridding
    ds_proc = root_zone_sm.to_dataset()
    
    # Regrid
    if _HAS_XESMF:
        regridder = xe.Regridder(
            ds_proc, ds_target_grid, method="bilinear", periodic=True, unmapped_to_nan=True
        )
        soilw_regridded = regridder(ds_proc[root_zone_sm.name], keep_attrs=True)
        # Clean up regridder to save memory
        del regridder
    else:
        # Fallback using xarray interpolation
        var = ds_proc[root_zone_sm.name]
        target_lat = ds_target_grid.lat.values
        target_lon = ds_target_grid.lon.values
        interp_method = "linear" if _HAS_SCIPY else "nearest"
        soilw_regridded = var.interp(lat=target_lat, lon=target_lon, method=interp_method)
    
    # Optional volumetric conversion
    if convert_to_volumetric:
        if soil_depth_for_conversion is None:
            soil_depth_for_conversion = float(sum(layer_depths)) if from_layers else 1.0
        
        volumetric_sm = soilw_regridded / soil_depth_for_conversion
        volumetric_sm.name = "volumetric_soil_moisture"
        volumetric_sm.attrs = soilw_regridded.attrs.copy()
        volumetric_sm.attrs.update({
            "units": "m3 m-3",
            "long_name": f"Volumetric Soil Moisture (0.5x0.5 deg, {soil_depth_for_conversion}m soil depth)",
            "standard_name": "volume_fraction_of_water_in_soil_layer",
        })
        final_var = volumetric_sm
    else:
        final_var = soilw_regridded
        final_var.name = root_zone_sm.name
    
    return final_var.to_dataset()
