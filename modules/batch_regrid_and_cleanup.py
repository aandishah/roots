"""
Batch regrid completed datasets and cleanup originals to free space.

Targets the fully downloaded sets:
- CPC: data/CPC/cpc_soilw.mon.mean.v2.nc -> output/CPC/cpc_soilw_regridded.nc
- GLDAS v2.0 monthly: data/GLDAS_2.0/*.nc4 -> output/GLDAS_2.0/*.nc4
- GLDAS v2.1 monthly: data/GLDAS_2.1/*.nc4 -> output/GLDAS_2.1/*.nc4
- FLDAS monthly: data/FLDAS/*.nc4 -> output/FLDAS/*.nc4
- ESA CCI: data/ESA_CCI/*.nc (daily) -> output/ESA_CCI/*_regridded.nc (monthly means)
- ERA5-Land: Uses chunked processing for large files
- ERA5: Uses chunked processing for large files

After successfully writing the regridded file, delete the source file.
For ESA CCI, daily files are aggregated to monthly means before regridding.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

import xarray as xr

from .soil_moisture_prep import process_root_zone_soil_moisture, _open_dataset_with_fallback
from .soil_moisture_chunked import process_large_dataset_chunked


ROOT = Path(__file__).resolve().parent.parent

# Size threshold for using chunked processing (in GB)
LARGE_FILE_THRESHOLD_GB = 5.0


def _is_large_file(file_path: Path) -> bool:
    """Check if file is large enough to warrant chunked processing."""
    try:
        size_gb = file_path.stat().st_size / (1024**3)
        return size_gb > LARGE_FILE_THRESHOLD_GB
    except OSError:
        return False


def _regrid_single_file_chunked(
    src_file: Path,
    dst_file: Path,
    layer_names: List[str],
    layer_depths: List[float] | None,
    from_layers: bool,
    progress_desc: str = "Processing"
) -> bool:
    """
    Regrid a single large file using chunked processing.
    
    Returns True if successful, False otherwise.
    """
    try:
        convert_to_volumetric = layer_depths is not None
        process_large_dataset_chunked(
            input_path=str(src_file),
            output_path=str(dst_file),
            layer_names=layer_names,
            layer_depths=layer_depths,
            from_layers=from_layers,
            convert_to_volumetric=convert_to_volumetric,
            progress_desc=progress_desc
        )
        return True
    except Exception as exc:
        print(f"Failed chunked processing for {src_file.name}: {exc}")
        return False


def regrid_cpc() -> None:
    src = ROOT / "data/CPC/cpc_soilw.mon.mean.v2.nc"
    if not src.exists():
        return
    dst_dir = ROOT / "output/CPC"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / "cpc_soilw_regridded.nc"
    ds = _open_dataset_with_fallback(str(src))
    var = "soilw"
    out = process_root_zone_soil_moisture(
        ds_sm=ds,
        layer_names=[var],
        from_layers=False,
        convert_to_volumetric=False,
    )
    out.to_netcdf(dst)
    ds.close()
    os.remove(src)
    print(f"Regridded CPC -> {dst}; removed source {src}")


def _regrid_dir(src_dir: Path, dst_dir: Path, var_map: List[Tuple[List[str], List[float] | None, bool]]) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    # Process both .nc and .nc4 files
    files = [
        f for f in sorted(src_dir.iterdir())
        if f.is_file() and f.suffix.lower() in {".nc", ".nc4"}
    ]

    # Cache xESMF regridder across files with the same grid (major speedup)
    _cached_regridder = None
    _cached_grid_key = None

    for f in files:
        dst = dst_dir / f.name

        # Check if file is large and should use chunked processing
        if _is_large_file(f):
            print(f"Large file detected ({f.stat().st_size / (1024**3):.1f} GB): {f.name}")
            print("Using chunked processing to avoid memory issues...")

            # Find appropriate variable mapping
            layer_config = None
            with _open_dataset_with_fallback(str(f)) as ds_check:
                for layer_names, layer_depths, from_layers in var_map:
                    has_all = all(name in ds_check.data_vars for name in layer_names)
                    if has_all:
                        layer_config = (layer_names, layer_depths, from_layers)
                        break

            if layer_config is None:
                print(f"Skip {f}: variables not found")
                continue

            layer_names, layer_depths, from_layers = layer_config
            success = _regrid_single_file_chunked(
                src_file=f,
                dst_file=dst,
                layer_names=layer_names,
                layer_depths=layer_depths,
                from_layers=from_layers,
                progress_desc=f"Processing {f.name}"
            )

            if success:
                os.remove(f)
                print(f"Chunked regridding completed: {f.name} -> {dst}; removed source")
            else:
                print(f"Chunked regridding failed: {f.name}")

        else:
            # Use original processing for smaller files
            try:
                ds = _open_dataset_with_fallback(str(f))

                # Determine grid key for regridder caching
                grid_key = None
                for dim_name in ("lat", "latitude", "y"):
                    if dim_name in ds.dims:
                        lat_size = ds.dims[dim_name]
                        break
                else:
                    lat_size = 0
                for dim_name in ("lon", "longitude", "x"):
                    if dim_name in ds.dims:
                        lon_size = ds.dims[dim_name]
                        break
                else:
                    lon_size = 0
                grid_key = (lat_size, lon_size)

                # Reuse cached regridder if grid matches
                use_regridder = None
                if _cached_regridder is not None and grid_key == _cached_grid_key:
                    use_regridder = _cached_regridder

                # Try in order of provided mappings
                out_ds = None
                for layer_names, layer_depths, from_layers in var_map:
                    has_all = all(name in ds.data_vars for name in layer_names)
                    if not has_all:
                        continue
                    out_ds = process_root_zone_soil_moisture(
                        ds_sm=ds,
                        layer_names=layer_names,
                        layer_depths=layer_depths,
                        from_layers=from_layers,
                        convert_to_volumetric=(layer_depths is not None),
                        regridder=use_regridder,
                    )
                    break
                if out_ds is None:
                    print(f"Skip {f}: variables not found")
                    ds.close()
                    continue
                out_ds.to_netcdf(dst)
                ds.close()
                os.remove(f)
                print(f"Regridded {f.name} -> {dst}; removed source")
            except Exception as exc:
                print(f"Failed {f.name}: {exc}")


def regrid_gldas20() -> None:
    src = ROOT / "data/GLDAS_2.0"
    if not src.exists():
        return
    dst = ROOT / "output/GLDAS_2.0"
    var_map = [
        (
            [
                "SoilMoi0_10cm_inst",
                "SoilMoi10_40cm_inst",
                "SoilMoi40_100cm_inst",
                "SoilMoi100_200cm_inst",
            ],
            [0.10, 0.30, 0.60, 1.00],
            True,
        ),
    ]
    _regrid_dir(src, dst, var_map)


def regrid_merra2() -> None:
    """Regrid MERRA-2 data.

    Supports two layouts:
    - Legacy: data/MERRA-2/*.nc[4] with variables like RZMC/SFMC
    - Monthly: data/MERRA-2/monthly/YYYY/MERRA2_*.nc4 (M2TMNXLND) with GWETTOP/GWETROOT/GWETPROF
    """
    monthly_base = ROOT / "data/MERRA-2/monthly"
    dst_root = ROOT / "output/MERRA-2"

    if monthly_base.exists():
        # Handle monthly MERRA-2 (M2TMNXLND/M2TMNXSLV) files
        dst_root.mkdir(parents=True, exist_ok=True)
        target_vars = ("GWETROOT", "GWETTOP", "GWETPROF")
        # Traverse year directories
        for year_dir in sorted([p for p in monthly_base.iterdir() if p.is_dir()]):
            out_year_dir = dst_root / year_dir.name
            out_year_dir.mkdir(parents=True, exist_ok=True)
            files = sorted([f for f in year_dir.iterdir() if f.is_file() and f.suffix.lower() in {".nc", ".nc4"}])
            for f in files:
                dst = out_year_dir / f.name
                if dst.exists():
                    continue
                try:
                    ds = _open_dataset_with_fallback(str(f))
                    present = [v for v in target_vars if v in ds.data_vars]
                    # Fallback to legacy var names if present in these monthly files
                    if not present:
                        for v in ("RZMC", "SFMC"):
                            if v in ds.data_vars:
                                present.append(v)
                    if not present:
                        ds.close()
                        print(f"Skip {f.name}: no expected soil moisture variables found")
                        continue

                    # Regrid each present variable and merge
                    import xarray as xr
                    parts = []
                    for var in present:
                        out_part = process_root_zone_soil_moisture(
                            ds_sm=ds,
                            layer_names=[var],
                            from_layers=False,
                            convert_to_volumetric=False,
                        )
                        parts.append(out_part)
                    out_ds = xr.merge(parts)

                    # Save with compression
                    import numpy as np
                    encoding = {}
                    for var in out_ds.data_vars:
                        encoding[var] = {
                            "_FillValue": np.nan,
                            "dtype": "float32",
                            "zlib": True,
                            "complevel": 4,
                        }
                    out_ds.to_netcdf(dst, encoding=encoding)
                    ds.close()
                    try:
                        os.remove(f)
                    except Exception:
                        pass
                    print(f"Regridded {f.name} -> {dst}; removed source")
                except Exception as exc:
                    print(f"Failed {f.name}: {exc}")
                    continue

        # Build annual concatenations from regridded monthly outputs
        _create_concatenated_merra2(dst_root)
        return

    # Fallback: legacy layout
    src = ROOT / "data/MERRA-2"
    if not src.exists():
        return
    dst = dst_root
    var_map = [
        ( ["RZMC"], None, False ),
        ( ["SFMC"], None, False ),
    ]
    _regrid_dir(src, dst, var_map)
    _create_concatenated_merra2(dst)


def _create_concatenated_merra2(dst_dir: Path) -> None:
    """Create concatenated yearly MERRA-2 files from monthly regridded outputs.

    - Scans output/MERRA-2 recursively for monthly NetCDFs
    - Infers year/month from filename (YYYYMM) or falls back to reading 'time'
    """
    import xarray as xr
    import numpy as np
    import re

    # Collect candidate monthly files recursively
    candidates = []
    for pattern in ("*.nc", "*.nc4"):
        candidates.extend([p for p in dst_dir.rglob(pattern) if p.is_file()])

    if not candidates:
        print("No MERRA-2 monthly files found for concatenation")
        return

    # Group files by year using filename when possible
    year_to_files: dict[int, list[Path]] = {}
    for f in sorted(candidates):
        year: int | None = None
        month: int | None = None
        m = re.search(r"(19|20)\d{2}(\d{2})", f.name)
        if m:
            try:
                year = int(f.name[m.start():m.start()+4])
                month = int(f.name[m.start()+4:m.start()+6])
            except Exception:
                year = None
        if year is None:
            # Fallback: open and read time coordinate
            try:
                with xr.open_dataset(f) as ds_probe:
                    if "time" in ds_probe.coords and ds_probe.sizes.get("time", 0) >= 1:
                        t0 = ds_probe["time"].values[0]
                        # Convert to string and slice year
                        t0s = np.datetime_as_string(t0, unit="D")
                        year = int(t0s[:4])
            except Exception:
                pass
        if year is None:
            continue
        year_to_files.setdefault(year, []).append(f)

    if not year_to_files:
        print("Could not determine years from monthly files; skipping concatenation")
        return

    for year, files in sorted(year_to_files.items()):
        # Sort files by detected month if present in name
        def _month_key(p: Path) -> int:
            mm = re.search(r"(19|20)\d{2}(\d{2})", p.name)
            if mm:
                try:
                    return int(p.name[mm.start()+4:mm.start()+6])
                except Exception:
                    return 99
            return 99
        year_files = sorted(files, key=_month_key)

        dst_file = dst_dir / f"merra2_processed_{year}.nc"
        if dst_file.exists():
            print(f"Concatenated file already exists: {dst_file.name}")
            continue

        print(f"Creating concatenated file for {year} from {len(year_files)} monthly files...")
        try:
            ds = xr.open_mfdataset(
                [str(p) for p in year_files],
                combine="by_coords",
                decode_times=True,
            )

            # Update attributes
            ds.attrs.update({
                'title': 'MERRA-2 Soil Moisture (regridded 0.5°)',
                'temporal_coverage': str(year),
                'spatial_coverage': 'Global',
                'spatial_resolution': '0.5 degrees',
                'source': 'MERRA-2 monthly products',
                'processing': f'Concatenated from {len(year_files)} monthly files',
            })

            # Save with compression
            encoding = {}
            for var in ds.data_vars:
                encoding[var] = {
                    '_FillValue': np.nan,
                    'dtype': 'float32',
                    'zlib': True,
                    'complevel': 4,
                }
            ds.to_netcdf(dst_file, encoding=encoding)
            ds.close()
            print(f"✅ Created concatenated file: {dst_file.name}")
        except Exception as exc:
            print(f"❌ Error creating concatenated file for {year}: {exc}")
            continue


def regrid_gldas21() -> None:
    src = ROOT / "data/GLDAS_2.1"
    if not src.exists():
        return
    dst = ROOT / "output/GLDAS_2.1"
    var_map = [
        (
            [
                "SoilMoi0_10cm_inst",
                "SoilMoi10_40cm_inst",
                "SoilMoi40_100cm_inst",
                "SoilMoi100_200cm_inst",
            ],
            [0.10, 0.30, 0.60, 1.00],
            True,
        ),
    ]
    _regrid_dir(src, dst, var_map)


def regrid_fldas() -> None:
    src = ROOT / "data/FLDAS"
    if not src.exists():
        return
    dst = ROOT / "output/FLDAS"
    var_map = [
        (
            [
                "SoilMoi00_10cm_tavg",
                "SoilMoi10_40cm_tavg",
                "SoilMoi40_100cm_tavg",
                "SoilMoi100_200cm_tavg",
            ],
            [0.10, 0.30, 0.60, 1.00],
            True,
        ),
        ( ["SoilMoi00_10cm_tavg"], None, False ),
    ]
    _regrid_dir(src, dst, var_map)


def regrid_casm() -> None:
    """
    Process CASM data using bilinear interpolation to eliminate streak artifacts.
    Processes each year individually then combines into final dataset.
    """
    from .soil_moisture_prep import process_casm_soil_moisture
    
    src = ROOT / "data/CASM"
    if not src.exists():
        print("CASM data directory not found, skipping...")
        return
    
    dst = ROOT / "output/CASM"
    dst.mkdir(parents=True, exist_ok=True)
    
    # Find all CASM files
    casm_files = sorted(src.glob("CASM_SM_*.nc"))
    if not casm_files:
        print("No CASM files found, skipping...")
        return
    
    print(f"Processing {len(casm_files)} CASM files with bilinear interpolation...")
    
    # Process each year individually (memory efficient)
    yearly_files = []
    total_successful = 0
    total_slices = 0
    
    for i, input_file in enumerate(casm_files):
        # Extract year from filename
        year = int(input_file.name.split('_')[-1].replace('.nc', ''))
        output_file = dst / f"casm_year_{year}.nc"
        
        # Skip if already processed
        if output_file.exists():
            print(f"Year {year} already processed, skipping...")
            yearly_files.append(output_file)
            continue
        
        print(f"\n📅 Processing CASM year {year} ({i+1}/{len(casm_files)})...")
        print(f"   Input: {input_file.name} ({input_file.stat().st_size / (1024*1024):.0f} MB)")
        
        try:
            # Load and process this year
            ds = _open_dataset_with_fallback(str(input_file))
            
            # Add year info to attributes for better time coordinate handling
            ds.attrs['title'] = f'CASM Soil Moisture {year}'
            
            # Process with bilinear interpolation
            ds_processed = process_casm_soil_moisture(ds, regrid_resolution=0.5)
            
            # Save this year
            encoding = {'soil_moisture': {'zlib': True, 'complevel': 6, 'dtype': 'float32'}}
            ds_processed.to_netcdf(output_file, encoding=encoding)
            
            # Track statistics
            successful = int(ds_processed.soil_moisture.attrs.get('successful_interpolations', 0))
            total_slices_year = int(ds_processed.soil_moisture.attrs.get('total_time_slices', 0))
            total_successful += successful
            total_slices += total_slices_year
            
            output_size = output_file.stat().st_size / (1024*1024)
            print(f"   ✅ Year {year} complete: {output_file.name} ({output_size:.1f} MB)")
            print(f"   📊 Success: {successful}/{total_slices_year} time slices")
            
            yearly_files.append(output_file)
            
            # Clean up
            ds.close()
            ds_processed.close()
            
            # Force garbage collection
            import gc
            gc.collect()
            
        except Exception as exc:
            print(f"   ❌ Failed to process year {year}: {exc}")
            continue
    
    if not yearly_files:
        print("❌ No CASM years were successfully processed!")
        return
    
    # Combine all yearly files into final dataset
    print(f"\n🔗 Combining {len(yearly_files)} yearly files into final dataset...")
    
    try:
        # Load all yearly datasets
        yearly_datasets = []
        for file_path in yearly_files:
            print(f"   Loading {file_path.name}...")
            ds = _open_dataset_with_fallback(str(file_path))
            yearly_datasets.append(ds)
        
        # Combine along time dimension
        print(f"   🔄 Concatenating along time dimension...")
        combined_ds = xr.concat(yearly_datasets, dim='time')
        combined_ds = combined_ds.sortby('time')
        
        # Add comprehensive metadata
        start_year = int(yearly_files[0].name.split('_')[-1].replace('.nc', ''))
        end_year = int(yearly_files[-1].name.split('_')[-1].replace('.nc', ''))
        
        combined_ds.attrs.update({
            'title': f'CASM Soil Moisture Dataset {start_year}-{end_year} - Bilinear Interpolated',
            'description': 'Complete CASM soil moisture dataset with streak artifacts eliminated',
            'processing_method': 'scipy bilinear interpolation to 0.5° uniform grid',
            'time_coverage': f'{start_year}-{end_year}',
            'total_time_slices': len(combined_ds.time),
            'total_successful_interpolations': total_successful,
            'total_attempted_slices': total_slices,
            'overall_success_rate': f'{total_successful/total_slices*100:.1f}%',
            'processing_date': datetime.datetime.now().isoformat(),
            'streak_artifacts': 'eliminated',
            'grid_type': 'uniform 0.5° × 0.5°',
            'visualization_note': 'compatible with pcolormesh and all matplotlib methods'
        })
        
        # Save combined dataset
        combined_file = dst / f'casm_processed_{start_year}-{end_year}.nc'
        print(f"   💾 Saving combined dataset: {combined_file.name}")
        
        encoding = {'soil_moisture': {'zlib': True, 'complevel': 6, 'dtype': 'float32'}}
        combined_ds.to_netcdf(combined_file, encoding=encoding)
        
        # Get final statistics
        final_size_mb = combined_file.stat().st_size / (1024*1024)
        total_input_size = sum(f.stat().st_size for f in casm_files) / (1024*1024)
        
        print(f"\n🎉 CASM processing complete!")
        print(f"   📁 Final dataset: {combined_file.name}")
        print(f"   💾 Final size: {final_size_mb:.1f} MB")
        print(f"   📊 Compression: {total_input_size/final_size_mb:.0f}x smaller")
        print(f"   📈 Overall success: {total_successful}/{total_slices} time slices ({total_successful/total_slices*100:.1f}%)")
        print(f"   ✅ Streak artifacts: ELIMINATED!")
        
        # Clean up
        for ds in yearly_datasets:
            ds.close()
        combined_ds.close()
        
    except Exception as exc:
        print(f"❌ Failed to combine yearly files: {exc}")
        return


def regrid_smap_l3_monthly() -> None:
    src_dir = ROOT / "data/SMAP_L3"
    if not src_dir.exists():
        return
    out_dir = ROOT / "output/SMAP_L3"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Group daily HDF5 files by year-month based on filename pattern
    files = sorted([f for f in src_dir.glob("SMAP_L3_SM_P_*.h5")])
    from collections import defaultdict
    groups: dict[str, list[Path]] = defaultdict(list)
    for f in files:
        name = f.name  # SMAP_L3_SM_P_YYYYMMDD_...
        try:
            ym = name.split("_")[4][:6]  # YYYYMM
        except Exception:
            continue
        groups[ym].append(f)

    import numpy as np
    import h5py
    import xarray as xr
    for ym, group in sorted(groups.items()):
        dst = out_dir / f"SMAP_L3_SM_P_{ym}.nc"
        if dst.exists():
            continue
        # Initialize 0.5° target grid accumulators
        lat_centers = np.arange(-89.75, 90.0, 0.5)
        lon_centers = np.arange(-179.75, 180.0, 0.5)
        sum_grid = np.zeros((lat_centers.size, lon_centers.size), dtype=np.float64)
        cnt_grid = np.zeros((lat_centers.size, lon_centers.size), dtype=np.int32)

        for f in group:
            try:
                with h5py.File(f, "r") as h:
                    g = None
                    for gname in (
                        "Soil_Moisture_Retrieval_Data",
                        "Soil_Moisture_Retrieval_Data_AM",
                        "/Soil_Moisture_Retrieval_Data",
                    ):
                        if gname in h:
                            g = h[gname]
                            break
                    if g is None:
                        continue
                    if (
                        "soil_moisture" not in g
                        or "latitude" not in g
                        or "longitude" not in g
                    ):
                        continue
                    sm = g["soil_moisture"][()]
                    lat = g["latitude"][()]
                    lon = g["longitude"][()]
            except Exception as exc:
                print(f"Skip corrupted or unreadable file {f.name}: {exc}")
                continue

            # Flatten and filter valid points
            smf = sm.reshape(-1)
            latf = lat.reshape(-1)
            lonf = lon.reshape(-1)
            valid = np.isfinite(smf) & np.isfinite(latf) & np.isfinite(lonf)
            # Remove fill values (SMAP uses ~-9999)
            valid &= (smf > -900)
            # Keep plausible volumetric range
            valid &= (smf >= 0) & (smf <= 1.0)
            if not np.any(valid):
                continue
            smv = smf[valid]
            latv = latf[valid]
            lonv = lonf[valid]

            # Map to 0.5° grid indices
            lat_idx = np.floor((latv + 90.0) / 0.5).astype(int)
            lon_idx = np.floor((lonv + 180.0) / 0.5).astype(int)
            in_bounds = (
                (lat_idx >= 0)
                & (lat_idx < lat_centers.size)
                & (lon_idx >= 0)
                & (lon_idx < lon_centers.size)
            )
            if not np.any(in_bounds):
                continue
            lat_idx = lat_idx[in_bounds]
            lon_idx = lon_idx[in_bounds]
            smv = smv[in_bounds]

            np.add.at(sum_grid, (lat_idx, lon_idx), smv)
            np.add.at(cnt_grid, (lat_idx, lon_idx), 1)

        if cnt_grid.sum() == 0:
            continue

        with np.errstate(invalid="ignore"):
            monthly = sum_grid / np.where(cnt_grid == 0, np.nan, cnt_grid)
        da = xr.DataArray(
            monthly.astype("float32"),
            dims=("lat", "lon"),
            coords={"lat": lat_centers, "lon": lon_centers},
            name="soil_moisture",
        )
        ds_month = da.to_dataset()
        ds_month["soil_moisture"].attrs.update(
            {
                "units": "m3 m-3",
                "long_name": "SMAP L3 Surface Soil Moisture (0.5° bin-mean)",
                "regridding_method": "bin_mean_0.5deg",
                "source": "SMAP L3 SPL3SMP",
            }
        )
        ds_month.to_netcdf(dst)
        print(f"Regridded SMAP L3 monthly SMAP_L3_SM_P_{ym} -> {dst}")


def regrid_smap_l4_monthly() -> None:
    """Aggregate SMAP L4 SPL4SMGP daily/subdaily HDF5 granules to 0.5° monthly NetCDF.

    - Inputs: data/SMAP_L4/SMAP_L4_SM_gph_*.h5
    - Output: output/SMAP_L4/SMAP_L4_SM_YYYYMM.nc
    - After writing each month, delete the source .h5 files for that month to free space
    """
    src_dir = ROOT / "data/SMAP_L4"
    if not src_dir.exists():
        return
    out_dir = ROOT / "output/SMAP_L4"
    out_dir.mkdir(parents=True, exist_ok=True)

    from collections import defaultdict
    import numpy as np
    import h5py
    import xarray as xr

    files = sorted([f for f in src_dir.glob("SMAP_L4_SM_gph_*.h5")])
    if not files:
        return

    groups: dict[str, list[Path]] = defaultdict(list)
    for f in files:
        parts = f.name.split("_")
        if len(parts) < 5:
            continue
        ts = parts[4]  # e.g., 20150429T193000
        ym = ts[:6]
        groups[ym].append(f)

    for ym, group in sorted(groups.items()):
        dst = out_dir / f"SMAP_L4_SM_{ym}.nc"
        if dst.exists():
            # Already produced; cleanup any stale inputs and continue
            for f in group:
                try:
                    f.unlink()
                except Exception:
                    pass
            continue

        lat_centers = np.arange(-89.75, 90.0, 0.5)
        lon_centers = np.arange(-179.75, 180.0, 0.5)
        sum_grid = np.zeros((lat_centers.size, lon_centers.size), dtype=np.float64)
        cnt_grid = np.zeros((lat_centers.size, lon_centers.size), dtype=np.int32)

        preferred_vars = [
            "Geophysical_Data/sm_surface",
            "Geophysical_Data/sm_surface_analysis",
            "Geophysical_Data/sm_rootzone",
            "sm_surface",
            "sm_surface_analysis",
            "soil_moisture",
        ]

        for fp in group:
            try:
                with h5py.File(fp, "r") as h:
                    var_ds = None
                    for v in preferred_vars:
                        if v in h:
                            var_ds = h[v]
                            break
                    if var_ds is None:
                        found = {"var": None}
                        def _find_var(name, obj):
                            if isinstance(obj, h5py.Dataset):
                                lname = name.lower()
                                if lname.endswith("sm_surface") or lname.endswith("soil_moisture") or "sm_surface" in lname:
                                    found["var"] = obj
                        h.visititems(_find_var)
                        var_ds = found["var"]

                    # Geolocation: prefer cell_lat/cell_lon, else latitude/longitude under geolocation groups
                    lat_ds = h.get("cell_lat")
                    lon_ds = h.get("cell_lon")
                    if lat_ds is None or lon_ds is None:
                        def _find_geo():
                            g = {"lat": None, "lon": None}
                            def _v(name, obj):
                                if isinstance(obj, h5py.Dataset):
                                    lname = name.lower()
                                    if g["lat"] is None and (lname.endswith("/latitude") or lname == "latitude"):
                                        g["lat"] = obj
                                    if g["lon"] is None and (lname.endswith("/longitude") or lname == "longitude"):
                                        g["lon"] = obj
                            h.visititems(_v)
                            return g
                        g = _find_geo()
                        lat_ds = lat_ds or g["lat"]
                        lon_ds = lon_ds or g["lon"]

                    if var_ds is None or lat_ds is None or lon_ds is None:
                        continue

                    sm = var_ds[()]
                    lat = lat_ds[()]
                    lon = lon_ds[()]
            except Exception:
                continue

            smf = sm.reshape(-1)
            latf = lat.reshape(-1)
            lonf = lon.reshape(-1)
            valid = np.isfinite(smf) & np.isfinite(latf) & np.isfinite(lonf)
            valid &= (smf > -900) & (smf >= 0) & (smf <= 1.0)
            if not np.any(valid):
                continue
            smv = smf[valid]
            latv = latf[valid]
            lonv = lonf[valid]
            lat_idx = np.floor((latv + 90.0) / 0.5).astype(int)
            lon_idx = np.floor((lonv + 180.0) / 0.5).astype(int)
            inb = (lat_idx >= 0) & (lat_idx < lat_centers.size) & (lon_idx >= 0) & (lon_idx < lon_centers.size)
            if not np.any(inb):
                continue
            np.add.at(sum_grid, (lat_idx[inb], lon_idx[inb]), smv[inb])
            np.add.at(cnt_grid, (lat_idx[inb], lon_idx[inb]), 1)

        if cnt_grid.sum() == 0:
            # No valid data; clean inputs anyway
            for f in group:
                try:
                    f.unlink()
                except Exception:
                    pass
            continue

        with np.errstate(invalid="ignore"):
            monthly = sum_grid / np.where(cnt_grid == 0, np.nan, cnt_grid)
        da = xr.DataArray(
            monthly.astype("float32"),
            dims=("lat", "lon"),
            coords={"lat": lat_centers, "lon": lon_centers},
            name="soil_moisture",
        )
        ds_month = da.to_dataset()
        ds_month["soil_moisture"].attrs.update(
            {
                "units": "m3 m-3",
                "long_name": "SMAP L4 Surface Soil Moisture (0.5° bin-mean)",
                "regridding_method": "bin_mean_0.5deg",
                "source": "SMAP L4 SPL4SMGP",
            }
        )
        ds_month.to_netcdf(dst)
        print(f"Regridded SMAP L4 monthly {ym} -> {dst}")

        # Delete inputs for this month to free space
        for f in group:
            try:
                f.unlink()
            except Exception:
                pass

def regrid_smap_l4_from_gee() -> None:
    """Regrid SMAP L4 monthly NetCDFs exported via Google Earth Engine.

    - Inputs: data/SMAP_L4/SMAP_L4_monthly_YYYY_MM.nc
    - Variables: sm_surface (0–5 cm), sm_rootzone (0–100 cm) when present
    - Output: output/SMAP_L4/SMAP_L4_monthly_YYYY_MM_regridded.nc
    """
    src_dir = ROOT / "data/SMAP_L4"
    if not src_dir.exists():
        return
    dst_dir = ROOT / "output/SMAP_L4"
    dst_dir.mkdir(parents=True, exist_ok=True)

    files = sorted([f for f in src_dir.glob("SMAP_L4_monthly_*.nc")])
    for f in files:
        dst = dst_dir / f.name.replace(".nc", "_regridded.nc")
        if dst.exists():
            continue
        try:
            ds = _open_dataset_with_fallback(str(f))
            present_vars = [v for v in ("sm_surface", "sm_rootzone") if v in ds.data_vars]
            if not present_vars:
                print(f"Skip {f.name}: expected bands not found")
                ds.close()
                continue

            regridded_parts = []
            for var in present_vars:
                out_part = process_root_zone_soil_moisture(
                    ds_sm=ds,
                    layer_names=[var],
                    from_layers=False,
                    convert_to_volumetric=False,
                )
                regridded_parts.append(out_part)
            out_ds = xr.merge(regridded_parts)
            out_ds.to_netcdf(dst)
            ds.close()
            print(f"Regridded {f.name} -> {dst}")
        except Exception as exc:
            print(f"Failed {f.name}: {exc}")


def regrid_gleam_version(version: str) -> None:
    base = ROOT / f"data/GLEAM/{version}/monthly"
    if not base.exists():
        return
    out_base = ROOT / f"output/GLEAM/{version}/monthly"
    out_base.mkdir(parents=True, exist_ok=True)

    for var_name in ("SMrz", "SMs"):
        src_dir = base / var_name
        if not src_dir.exists():
            continue
        dst_dir = out_base / var_name
        dst_dir.mkdir(parents=True, exist_ok=True)
        files = sorted([f for f in src_dir.glob("*.nc") if f.is_file()])
        for f in files:
            # Preserve name if already regridded; otherwise append suffix
            if f.name.endswith("_regridded.nc"):
                out_name = f.name
            else:
                out_name = f.name.replace(".nc", "_regridded.nc")
            dst = dst_dir / out_name
            if dst.exists():
                continue
            try:
                ds = _open_dataset_with_fallback(str(f))
                if var_name not in ds.data_vars:
                    print(f"Skip {f.name}: variable '{var_name}' not found")
                    ds.close()
                    continue
                out_ds = process_root_zone_soil_moisture(
                    ds_sm=ds,
                    layer_names=[var_name],
                    from_layers=False,
                    convert_to_volumetric=False,
                    prefer_coarsen=True,
                )
                out_ds.to_netcdf(dst)
                ds.close()
                print(f"Regridded {f.name} -> {dst}")
            except Exception as exc:
                print(f"Failed {f.name}: {exc}")


def regrid_gleam() -> None:
    # Regrid known versions if present
    for version in ("v4.2a", "v4.1a"):
        regrid_gleam_version(version)


def regrid_era5_land() -> None:
    src = ROOT / "data/ERA5-Land"
    if not src.exists():
        return
    dst = ROOT / "output/ERA5-Land"
    # Prefer 0–100 cm using first three ERA5-Land layers with standard depths
    var_map = [
        ( ["swvl1", "swvl2", "swvl3"], [0.07, 0.21, 0.72], True ),
        # Fallback to all four layers (0–289 cm) if needed
        ( ["swvl1", "swvl2", "swvl3", "swvl4"], [0.07, 0.21, 0.72, 1.89], True ),
    ]
    _regrid_dir(src, dst, var_map)


def regrid_era5() -> None:
    """Regrid ERA5 per-year with lon/lat normalization and xESMF bilinear, then combine.

    This avoids quadrant-coverage artifacts by normalizing each input before concatenation.
    """
    from modules.soil_moisture_prep import process_era5_soil_moisture
    import xarray as xr
    import numpy as np

    src_dir = ROOT / "data/ERA5"
    if not src_dir.exists():
        print("ERA5 source directory not found")
        return

    out_dir = ROOT / "output/ERA5"
    out_dir.mkdir(parents=True, exist_ok=True)

    year_files = sorted([p for p in src_dir.glob("era5_monthly_swvl_*.nc") if p.is_file()])
    if not year_files:
        print("No ERA5 monthly files found in data/ERA5")
        return

    per_year_outputs = []
    for p in year_files:
        try:
            year = int(p.stem.split("_")[-1].split(".")[0])
        except Exception:
            print(f"Skip (cannot parse year): {p.name}")
            continue

        dst_file = out_dir / f"era5_year_{year}.nc"

        print(f"Processing ERA5 {year}: {p.name}")
        try:
            ds = xr.open_dataset(p)
            ds_proc = process_era5_soil_moisture(ds, regrid_resolution=0.5)
            # Ensure time coordinate exists; rename valid_time if present
            if 'valid_time' in ds_proc.dims and 'time' not in ds_proc.dims:
                ds_proc = ds_proc.rename({'valid_time': 'time'})
            # Save with compression
            enc = {
                'surface_soil_moisture': {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
                'rootzone_soil_moisture': {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
            }
            ds_proc.to_netcdf(dst_file, encoding=enc)
            try: ds.close(); ds_proc.close()
            except Exception: pass
            per_year_outputs.append(dst_file)
            print(f"  Wrote: {dst_file.name}")
        except Exception as exc:
            print(f"  Failed {p.name}: {exc}")
            continue

    if not per_year_outputs:
        print("No per-year outputs to combine")
        return

    # Combine per-year files by time
    print(f"Combining {len(per_year_outputs)} yearly files into final ERA5 product...")
    try:
        ds_all = xr.open_mfdataset([str(p) for p in per_year_outputs], combine='by_coords', parallel=False)
        # Ensure time sorted and continuous monthly axis
        if 'time' in ds_all:
            ds_all = ds_all.sortby('time')
        final_path = out_dir / "era5_processed_1940-2025.nc"
        enc = {
            'surface_soil_moisture': {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
            'rootzone_soil_moisture': {"_FillValue": np.nan, "dtype": "float32", "zlib": True, "complevel": 4},
        }
        ds_all.to_netcdf(final_path, encoding=enc)
        try: ds_all.close()
        except Exception: pass
        print(f"✅ Final ERA5 written: {final_path}")
    except Exception as exc:
        print(f"Failed to combine ERA5 yearly files: {exc}")


def regrid_esa_cci() -> None:
    """
    Process ESA CCI daily files into monthly means and regrid to 0.5°.
    
    ESA CCI provides daily surface soil moisture files that need to be:
    1. Aggregated to monthly temporal resolution
    2. Regridded from 0.25° to 0.5° spatial resolution
    """
    import calendar
    from collections import defaultdict
    
    src_dir = ROOT / "data/ESA_CCI"
    if not src_dir.exists():
        print("ESA CCI data directory not found")
        return
    
    dst_dir = ROOT / "output/ESA_CCI"
    dst_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all daily files and group by year-month
    daily_files = sorted([f for f in src_dir.glob("*.nc") if f.is_file()])
    if not daily_files:
        print("No ESA CCI files found")
        return
    
    print(f"Found {len(daily_files)} ESA CCI daily files")
    
    # Group files by year-month
    monthly_groups = defaultdict(list)
    for f in daily_files:
        # Extract date from filename: ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED-YYYYMMDDHHMMSS-fv08.1.nc
        try:
            parts = f.stem.split('-')
            date_part = parts[5]  # YYYYMMDDHHMMSS
            year_month = date_part[:6]  # YYYYMM
            monthly_groups[year_month].append(f)
        except (IndexError, ValueError):
            print(f"Warning: Could not parse date from filename: {f.name}")
            continue
    
    print(f"Processing {len(monthly_groups)} months of data...")

    # Cache xESMF regridder across months (all ESA CCI files share the same 0.25° grid)
    _cached_regridder = None

    # Process each month
    for year_month, files in sorted(monthly_groups.items()):
        year = int(year_month[:4])
        month = int(year_month[4:6])
        
        dst_file = dst_dir / f"ESA_CCI_SM_{year:04d}_{month:02d}_regridded.nc"
        if dst_file.exists():
            print(f"Monthly file already exists: {dst_file.name}")
            continue
        
        print(f"Processing {year}-{month:02d}: {len(files)} daily files")
        
        try:
            # Load all daily files for this month
            daily_datasets = []
            for f in files:
                ds = _open_dataset_with_fallback(str(f))
                daily_datasets.append(ds)
            
            # Concatenate along time dimension and compute monthly mean
            combined_ds = xr.concat(daily_datasets, dim='time')
            monthly_mean = combined_ds.mean(dim='time', keep_attrs=True)
            
            # Close individual datasets to free memory
            for ds in daily_datasets:
                ds.close()
            combined_ds.close()
            
            # Process with regridding (ESA CCI sm is already surface soil moisture)
            # Pass cached regridder if available (all months share same 0.25° grid)
            regridded_ds = process_root_zone_soil_moisture(
                ds_sm=monthly_mean,
                layer_names=['sm'],  # ESA CCI soil moisture variable
                from_layers=False,   # Already a surface product
                convert_to_volumetric=False,  # ESA CCI is already volumetric
                regrid_resolution=0.5,
                regridder=_cached_regridder,
            )
            
            # Add temporal information
            import numpy as np
            # Create monthly timestamp (middle of month)
            mid_day = 15
            time_stamp = np.datetime64(f'{year:04d}-{month:02d}-{mid_day:02d}')
            regridded_ds = regridded_ds.expand_dims('time')
            regridded_ds = regridded_ds.assign_coords(time=[time_stamp])
            
            # Update attributes
            regridded_ds['sm'].attrs.update({
                'long_name': 'ESA CCI Surface Soil Moisture Monthly Mean',
                'standard_name': 'volume_fraction_of_water_in_soil_layer',
                'units': 'm3 m-3',
                'temporal_resolution': 'monthly',
                'spatial_resolution': '0.5 degrees',
                'source': 'ESA CCI Soil Moisture v08.1',
                'processing': f'Monthly mean from {len(files)} daily files'
            })
            
            regridded_ds.attrs.update({
                'title': f'ESA CCI Surface Soil Moisture Monthly Mean - {year}-{month:02d}',
                'temporal_coverage': f'{year}-{month:02d}',
                'spatial_coverage': 'Global',
            })
            
            # Save with compression
            encoding = {
                'sm': {
                    '_FillValue': np.nan,
                    'dtype': 'float32',
                    'zlib': True,
                    'complevel': 4,
                }
            }
            regridded_ds.to_netcdf(dst_file, encoding=encoding)
            regridded_ds.close()
            monthly_mean.close()
            
            print(f"✅ Created monthly file: {dst_file.name}")
            
        except Exception as exc:
            print(f"❌ Failed to process {year}-{month:02d}: {exc}")
            continue
    
    print(f"ESA CCI processing complete. Monthly files saved to {dst_dir}")


def main() -> None:
    regrid_cpc()
    regrid_gldas20()
    regrid_gldas21()
    regrid_fldas()
    regrid_casm()
    regrid_merra2()
    regrid_smap_l3_monthly()
    regrid_smap_l4_monthly()
    regrid_smap_l4_from_gee()
    regrid_gleam()
    regrid_era5_land()
    regrid_era5()
    regrid_esa_cci()  # Process ESA CCI daily files to monthly means


if __name__ == "__main__":
    main()


