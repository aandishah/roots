"""
Downloader for common soil moisture datasets referenced by this project.

Supports:
- ERA5-Land (monthly means) via CDS API
- ERA5 (monthly means) via CDS API
- ESA CCI Soil Moisture (monthly) via CEDA Archive
- GLDAS NOAH v2.1 and v2.0 via NASA Earthdata (earthaccess)
- FLDAS via NASA Earthdata (earthaccess)
- MERRA-2 via NASA Earthdata (earthaccess)
- SMAP L3 and SMAP L4 via NASA Earthdata (earthaccess)
- CPC soil moisture (direct HTTP)
- GLEAM (SFTP download)
- SoMo.ML (Figshare direct links for layers 1–3)
- CASM (Zenodo record download)

Notes:
- Some datasets require accounts/keys:
  - CDS (ERA5/ERA5-Land): set up ~/.cdsapirc with your key
  - NASA Earthdata (GLDAS/FLDAS/MERRA/SMAP): `pip install earthaccess` and run earthaccess.login() once to persist
  - ESA CCI: Open access - no credentials required
- This script aims to make the process easy, but large downloads can take time and storage.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import requests
import re
import netrc as _netrc
from datetime import datetime, timedelta
from zipfile import ZipFile, is_zipfile


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_stream(url: str, dest: Path, chunk_size: int = 1_048_576, session: Optional[requests.Session] = None) -> None:
    """Download a file from URL to destination path, optionally using an authenticated session."""
    if session:
        with session.get(url, stream=True) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)
    else:
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)


# -----------------------------
# ESA CCI Soil Moisture (CEDA Archive)
# -----------------------------

def download_cci_soil_moisture_monthly(
    years: Iterable[int],
    product_type: str,
    version: str,
    output_dir: Path,
    debug: bool = False,
) -> List[Path]:
    """Download ESA CCI monthly soil moisture from CEDA Archive.

    Parameters
    - years: list of years (e.g., 1980..2023)
    - product_type: 'COMBINED' | 'ACTIVE' | 'PASSIVE'
    - version: e.g., 'v08.1' or 'v07.1'
    - output_dir: where to save
    - debug: print debug information
    
    CEDA paths: /neodc/esacci/soil_moisture/data/daily_files/{product_type}/{version}/
    
    Note: ESA CCI Soil Moisture data is open access - no authentication required.
    """
    ensure_dir(output_dir)
    
    # Create session (no authentication needed - open access)
    sess = requests.Session()
    
    # Build base URL using correct CEDA archive structure
    # Based on https://data.ceda.ac.uk/neodc/esacci/soil_moisture/data/daily_files/ACTIVE
    base_url = f"https://dap.ceda.ac.uk/neodc/esacci/soil_moisture/data/daily_files/{product_type.upper()}/{version}"
    
    if debug:
        print(f"Base URL: {base_url}")
        print("Note: ESA CCI data is open access - no credentials required")
    
    saved: List[Path] = []
    years_list = sorted(list(years))
    
    print(f"Downloading ESA CCI SM {version} {product_type} for {len(years_list)} years: {years_list[0]}-{years_list[-1]}")
    
    for year in years_list:
        year_url = f"{base_url}/{year}/"  # Add trailing slash for CEDA directory listing
        if debug:
            print(f"Checking year directory: {year_url}")
            
        try:
            listing = _http_listdir(sess, year_url)
            if debug:
                print(f"Found {len(listing)} items for {year}")
        except Exception as exc:
            print(f"⚠️  Skip year {year}: cannot list {year_url}")
            if debug:
                print(f"   Error: {exc}")
            continue
        
        if not listing:
            print(f"⚠️  No files found for year {year}")
            continue
            
        # Filter to NetCDF files - ESA CCI uses daily files, so we'll get monthly aggregates
        nc_files = [name for name in listing if name.lower().endswith(('.nc', '.nc4'))]
        if debug:
            print(f"NetCDF files for {year}: {len(nc_files)} files")
            
        if not nc_files:
            print(f"⚠️  No NetCDF files found for year {year}")
            continue
        
        # For monthly processing, we might want to download all files for the year
        # or create monthly aggregates from daily files
        print(f"📅 Found {len(nc_files)} daily files for {year}")
        
        for name in nc_files:
            dest = output_dir / name
            if dest.exists() and dest.stat().st_size > 0:
                if debug:
                    print(f"Skipping existing file: {name}")
                saved.append(dest)
                continue
                
            file_url = f"{year_url}{name}"  # year_url already has trailing slash
            try:
                if debug:
                    print(f"📥 Downloading {product_type} {year}: {name}")
                else:
                    # Show progress for every 30th file to avoid spam
                    if len(saved) % 30 == 0:
                        print(f"📥 Downloading {product_type} {year}: {len(saved)+1}/{len(nc_files)} files...")
                        
                save_stream(file_url, dest, session=sess)
                
                if debug:
                    print(f"✅ Saved: {dest} ({dest.stat().st_size / 1024 / 1024:.1f} MB)")
                    
                saved.append(dest)
            except Exception as exc:
                print(f"❌ Failed {name}: {exc}")
                if dest.exists():
                    try:
                        dest.unlink()
                    except Exception:
                        pass
                continue
    
    print(f"✅ Downloaded {len(saved)} files to {output_dir}")
    return saved


# -----------------------------
# CPC (direct HTTP)
# -----------------------------

def download_cpc_soilw(output_dir: Path) -> List[Path]:
    ensure_dir(output_dir)
    # Primary PSL HTTP endpoint; fallback to THREDDS fileServer
    urls = [
        "https://downloads.psl.noaa.gov/Datasets/cpcsoil/soilw.mon.mean.v2.nc",
        "https://psl.noaa.gov/thredds/fileServer/Datasets/cpcsoil/soilw.mon.mean.v2.nc",
    ]
    out_file = output_dir / "cpc_soilw.mon.mean.v2.nc"
    for u in urls:
        try:
            print(f"Downloading CPC soil moisture from {u}")
            save_stream(u, out_file)
            print(f"Saved: {out_file}")
            return [out_file]
        except Exception as exc:
            print(f"Failed from {u}: {exc}")
    raise RuntimeError("All CPC URLs failed")


# -----------------------------
# CDS (ERA5 / ERA5-Land)
# -----------------------------

def _require_cds():
    try:
        import cdsapi  # noqa: F401
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "cdsapi is required. Install with `pip install cdsapi` and configure ~/.cdsapirc"
        ) from exc


def download_era5_land_monthly(years: Iterable[int], months: Iterable[int], output_dir: Path) -> List[Path]:
    """Monthly means, variables swvl1–swvl4, global NetCDF per given years/months.
    
    Downloads one year at a time to manage memory and allow incremental processing.
    """
    _require_cds()
    import cdsapi

    ensure_dir(output_dir)
    c = cdsapi.Client()
    months_s = [f"{m:02d}" for m in months]
    
    downloaded_files = []
    
    # Download one year at a time
    for year in years:
        print(f"\n📥 Downloading ERA5-Land for year {year}...")
        
        req = {
            "product_type": "monthly_averaged_reanalysis",
            "variable": [
                "volumetric_soil_water_layer_1",
                "volumetric_soil_water_layer_2",
                "volumetric_soil_water_layer_3",
                "volumetric_soil_water_layer_4",
            ],
            "year": [str(year)],
            "month": months_s,
            "time": "00:00",
            "format": "netcdf",
        }
        
        # Individual year filename
        out = output_dir / f"era5-land_monthly_swvl_{year}.nc"
        
        print(f"Requesting ERA5-Land monthly means for {year} from CDS...")
        c.retrieve("reanalysis-era5-land-monthly-means", req, str(out))
        print(f"✅ Saved: {out}")
        
        downloaded_files.append(out)
    
    print(f"\n🎉 Completed ERA5-Land download: {len(downloaded_files)} year(s)")
    return downloaded_files


def download_era5_monthly(years: Iterable[int], months: Iterable[int], output_dir: Path) -> List[Path]:
    """Monthly means, variables swvl1–swvl4.
    
    Downloads one year at a time to manage memory and allow incremental processing.
    """
    _require_cds()
    import cdsapi

    ensure_dir(output_dir)
    c = cdsapi.Client()
    months_s = [f"{m:02d}" for m in months]
    
    downloaded_files = []
    
    # Download one year at a time
    for year in years:
        print(f"\n📥 Downloading ERA5 for year {year}...")
        
        req = {
            "product_type": "monthly_averaged_reanalysis",
            "variable": [
                "volumetric_soil_water_layer_1",
                "volumetric_soil_water_layer_2",
                "volumetric_soil_water_layer_3",
                "volumetric_soil_water_layer_4",
            ],
            "year": [str(year)],
            "month": months_s,
            "time": "00:00",
            "format": "netcdf",
            # Request CDS to regrid to 0.5° directly to avoid downstream artifacts
            "grid": [0.5, 0.5],
            # Full global domain (N, W, S, E)
            "area": [90, -180, -90, 180],
        }
        
        # Individual year filename
        out = output_dir / f"era5_monthly_swvl_{year}.nc"
        
        print(f"Requesting ERA5 monthly means for {year} from CDS...")
        c.retrieve("reanalysis-era5-single-levels-monthly-means", req, str(out))
        print(f"✅ Saved: {out}")
        
        downloaded_files.append(out)
    
    print(f"\n🎉 Completed ERA5 download: {len(downloaded_files)} year(s)")
    return downloaded_files


# -----------------------------
# Earthdata (earthaccess)
# -----------------------------

def _require_earthaccess():
    try:
        import earthaccess  # noqa: F401
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "earthaccess is required. Install with `pip install earthaccess` and ensure NASA Earthdata login."
        ) from exc


def _ea_search_and_download(
    short_name: str,
    temporal: Tuple[str, str],
    version: Optional[str],
    bbox: Optional[Tuple[float, float, float, float]],
    output_dir: Path,
    data_center: Optional[str] = "GES_DISC",
) -> List[Path]:
    import earthaccess

    ensure_dir(output_dir)
    print("Authenticating with NASA Earthdata ...")
    earthaccess.login()

    # Build parameters only for those provided (avoid passing None for bounding_box)
    params = {
        "short_name": short_name,
        "temporal": temporal,
    }
    if version:
        params["version"] = version
    if bbox is not None:
        params["bounding_box"] = bbox
    if data_center:
        params["data_center"] = data_center

    print(
        "Searching:",
        "short_name=", short_name,
        "version=", version,
        "temporal=", temporal,
        "bbox=", bbox,
    )
    results = earthaccess.search_data(**params)
    if not results:
        print("No results found.")
        return []

    print(f"Found {len(results)} granules. Downloading to {output_dir} ...")
    files = earthaccess.download(results, local_path=str(output_dir))
    saved = [Path(f) for f in files]
    for p in saved:
        print(f"Saved: {p}")
    return saved


def download_gldas_21(
    temporal: Tuple[str, str],
    output_dir: Path,
    bbox: Optional[Tuple[float, float, float, float]] = None,
    version: Optional[str] = "2.1",
    monthly: bool = True,
) -> List[Path]:
    """Download GLDAS Noah v2.1 (monthly by default; set monthly=False for 3-hourly)."""
    _require_earthaccess()
    base = "GLDAS_NOAH025_M" if monthly else "GLDAS_NOAH025_3H"
    return _ea_search_and_download(base, temporal, version, bbox, output_dir)


def download_gldas_20(
    temporal: Tuple[str, str],
    output_dir: Path,
    bbox: Optional[Tuple[float, float, float, float]] = None,
    version: Optional[str] = "2.0",
    monthly: bool = True,
) -> List[Path]:
    """Download GLDAS Noah v2.0 (monthly by default; set monthly=False for 3-hourly)."""
    _require_earthaccess()
    base = "GLDAS_NOAH025_M" if monthly else "GLDAS_NOAH025_3H"
    return _ea_search_and_download(base, temporal, version, bbox, output_dir)


def download_fldas(temporal: Tuple[str, str], output_dir: Path, bbox: Optional[Tuple[float, float, float, float]] = None, short_name: str = "FLDAS_NOAH01_C_GL_M") -> List[Path]:
    """
    FLDAS short_name examples:
    - FLDAS_NOAH01_C_GL_M (monthly)
    - FLDAS_NOAH01_C_GL_001 (3-hourly)
    """
    _require_earthaccess()
    return _ea_search_and_download(short_name, temporal, None, bbox, output_dir)


def download_merra2_monthly_to_yearly(
    start_year: int,
    end_year: int,
    output_dir: Path,
    bbox: Optional[Tuple[float, float, float, float]] = None,
    version: str = "5.12.4",
    short_name: str = "M2T1NXLND",
    cleanup_daily: bool = True,
    cleanup_monthly: bool = True
) -> List[Path]:
    """
    Download MERRA-2 data month by month, concatenate to monthly files,
    then combine into yearly files. This approach prevents data overflow.
    
    Args:
        start_year: Start year (e.g., 1980)
        end_year: End year (e.g., 2025)
        output_dir: Output directory for yearly files
        bbox: Optional bounding box
        version: MERRA-2 version
        short_name: Collection short name
        cleanup_daily: Remove daily files after monthly concatenation
        cleanup_monthly: Remove monthly files after yearly concatenation
    
    Returns:
        List of yearly NetCDF file paths
    """
    _require_earthaccess()
    import earthaccess
    import xarray as xr
    from datetime import datetime, timedelta
    import tempfile
    import shutil
    
    ensure_dir(output_dir)
    
    # Create temporary directories
    temp_daily_dir = output_dir / "temp_daily"
    temp_monthly_dir = output_dir / "temp_monthly"
    ensure_dir(temp_daily_dir)
    ensure_dir(temp_monthly_dir)
    
    yearly_files = []
    
    try:
        print(f"Starting MERRA-2 monthly-to-yearly download for {start_year}-{end_year}")
        print("Strategy: Download month → Concatenate to monthly → Combine to yearly → Cleanup")
        
        for year in range(start_year, end_year + 1):
            print(f"\n📅 Processing year {year}...")
            year_monthly_files = []
            
            for month in range(1, 13):
                print(f"  📆 Processing {year}-{month:02d}...")
                
                # Calculate month boundaries
                month_start = datetime(year, month, 1)
                if month == 12:
                    month_end = datetime(year + 1, 1, 1) - timedelta(seconds=1)
                else:
                    month_end = datetime(year, month + 1, 1) - timedelta(seconds=1)
                
                temporal = (month_start.strftime("%Y-%m-%d"), month_end.strftime("%Y-%m-%d"))
                
                # Download daily files for this month
                print(f"    📥 Downloading daily files...")
                daily_files = _ea_search_and_download(
                    short_name, temporal, version, bbox, 
                    temp_daily_dir / f"{year:04d}_{month:02d}"
                )
                
                if not daily_files:
                    print(f"    ⚠️  No daily files found for {year}-{month:02d}")
                    continue
                
                print(f"    📊 Concatenating {len(daily_files)} daily files to monthly...")
                
                # Concatenate daily files to monthly using chunked approach
                monthly_file = temp_monthly_dir / f"merra2_{year:04d}_{month:02d}.nc"
                try:
                    print(f"      🔄 Concatenating {len(daily_files)} daily files (chunked approach)...")
                    
                    # Use chunked concatenation to avoid memory issues
                    # Start with first file
                    first_ds = xr.open_dataset(daily_files[0])
                    monthly_ds = first_ds.copy()
                    
                    # Append remaining files one by one
                    for i, daily_file in enumerate(daily_files[1:], 1):
                        print(f"        Processing file {i+1}/{len(daily_files)}: {daily_file.name}")
                        ds = xr.open_dataset(daily_file)
                        
                        # Concatenate along time dimension
                        monthly_ds = xr.concat([monthly_ds, ds], dim='time')
                        
                        # Close the daily dataset to free memory
                        ds.close()
                        
                        # Force garbage collection
                        import gc
                        gc.collect()
                    
                    # Save monthly file with compression
                    print(f"      💾 Saving monthly file with compression...")
                    encoding = {var: {'zlib': True, 'complevel': 4} for var in monthly_ds.data_vars}
                    monthly_ds.to_netcdf(monthly_file, encoding=encoding)
                    
                    # Close datasets to free memory
                    first_ds.close()
                    monthly_ds.close()
                    gc.collect()
                    
                    year_monthly_files.append(monthly_file)
                    print(f"    ✅ Monthly file created: {monthly_file.name}")
                    
                except Exception as exc:
                    print(f"    ❌ Failed to create monthly file: {exc}")
                    continue
                
                # Cleanup daily files if requested
                if cleanup_daily:
                    print(f"    🗑️  Cleaning up daily files...")
                    for daily_file in daily_files:
                        try:
                            daily_file.unlink()
                        except Exception:
                            pass
                    # Remove daily directory
                    try:
                        shutil.rmtree(temp_daily_dir / f"{year:04d}_{month:02d}")
                    except Exception:
                        pass
            
            # Combine monthly files into yearly file
            if year_monthly_files:
                print(f"  🔗 Combining {len(year_monthly_files)} monthly files to yearly...")
                yearly_file = output_dir / f"merra2_{year}.nc"
                
                try:
                    print(f"    🔄 Concatenating {len(year_monthly_files)} monthly files (ultra-chunked approach)...")
                    
                    # Process months in smaller batches to avoid memory issues
                    batch_size = 3  # Process 3 months at a time
                    yearly_ds = None
                    
                    for batch_start in range(0, len(year_monthly_files), batch_size):
                        batch_end = min(batch_start + batch_size, len(year_monthly_files))
                        batch_files = year_monthly_files[batch_start:batch_end]
                        
                        print(f"      Processing batch {batch_start//batch_size + 1}/{(len(year_monthly_files) + batch_size - 1)//batch_size}: months {batch_start+1}-{batch_end}")
                        
                        # Process this batch
                        batch_datasets = []
                        for monthly_file in batch_files:
                            ds = xr.open_dataset(monthly_file)
                            batch_datasets.append(ds)
                        
                        # Concatenate batch
                        if len(batch_datasets) == 1:
                            batch_ds = batch_datasets[0]
                        else:
                            batch_ds = xr.concat(batch_datasets, dim='time')
                        
                        # Close batch datasets
                        for ds in batch_datasets:
                            ds.close()
                        
                        # Combine with existing yearly dataset
                        if yearly_ds is None:
                            yearly_ds = batch_ds.copy()
                        else:
                            yearly_ds = xr.concat([yearly_ds, batch_ds], dim='time')
                        
                        # Close batch dataset
                        batch_ds.close()
                        
                        # Force garbage collection
                        import gc
                        gc.collect()
                        
                        print(f"        Memory usage after batch: {yearly_ds.nbytes / 1e9:.1f} GB")
                    
                    # Save yearly file with compression
                    print(f"    💾 Saving yearly file with compression...")
                    encoding = {var: {'zlib': True, 'complevel': 4} for var in yearly_ds.data_vars}
                    yearly_ds.to_netcdf(yearly_file, encoding=encoding)
                    
                    # Close final dataset
                    yearly_ds.close()
                    gc.collect()
                    
                    yearly_files.append(yearly_file)
                    print(f"  ✅ Yearly file created: {yearly_file.name}")
                    
                except Exception as exc:
                    print(f"  ❌ Failed to create yearly file: {exc}")
                    continue
                
                # Cleanup monthly files if requested
                if cleanup_monthly:
                    print(f"  🗑️  Cleaning up monthly files...")
                    for monthly_file in year_monthly_files:
                        try:
                            monthly_file.unlink()
                        except Exception:
                            pass
        
        print(f"\n🎉 MERRA-2 download complete! Created {len(yearly_files)} yearly files")
        return yearly_files
        
    finally:
        # Cleanup temporary directories
        print("🧹 Cleaning up temporary directories...")
        try:
            shutil.rmtree(temp_daily_dir)
            shutil.rmtree(temp_monthly_dir)
        except Exception:
            pass


def download_merra2(temporal: Tuple[str, str], output_dir: Path, bbox: Optional[Tuple[float, float, float, float]] = None, version: Optional[str] = "5.12.4", short_name: str = "M2T1NXLND") -> List[Path]:
    """Legacy function - now recommends using monthly_to_yearly approach"""
    print("⚠️  WARNING: Direct MERRA-2 download may cause data overflow!")
    print("💡 RECOMMENDED: Use --monthly-to-yearly flag for efficient processing")
    print("   This will download month by month and create yearly files")
    return _ea_search_and_download(short_name, temporal, version, bbox, output_dir)


# -----------------------------
# MERRA-2 Monthly Products (OPeNDAP annual, or S3 monthly)
# -----------------------------

def _merra2_stream_id(year: int) -> str:
    """Return MERRA-2 stream ID for a given year (100, 200, 300, 400)."""
    if year <= 1991:
        return "100"
    elif year <= 2000:
        return "200"
    elif year <= 2010:
        return "300"
    else:
        return "400"


def _merra2_monthly_suffix(collection: str) -> str:
    """Map monthly collection to filename middle segment (lnd vs slv)."""
    c = collection.upper()
    if c == "M2TMNXLND":
        return "lnd"
    if c == "M2TMNXSLV":
        return "slv"
    # Fallback: try to infer last 3 chars as suffix
    return c[-3:].lower()


def download_merra2_monthly_opendap_to_annual(
    years: Iterable[int],
    output_dir: Path,
    collection: str = "M2TMNXLND",
    version: str = "5.12.4",
    variables: Optional[List[str]] = None,
    host: Optional[str] = None,
) -> List[Path]:
    """Stream monthly MERRA-2 via OPeNDAP and write one NetCDF per year.

    - collection: "M2TMNXLND" (land diagnostics monthly) or "M2TMNXSLV" (single-level monthly)
    - Requires Earthdata credentials available to netCDF4 OPeNDAP (e.g., ~/.netrc)
    """
    import xarray as xr

    ensure_dir(output_dir)

    # Prefer goldsmr4; fallback to goldsmr3 if needed
    hosts = [host] if host else [
        "https://goldsmr4.gesdisc.eosdis.nasa.gov",
        "https://goldsmr3.gesdisc.eosdis.nasa.gov",
    ]
    saved: List[Path] = []

    suffix = _merra2_monthly_suffix(collection)

    for year in sorted(set(years)):
        stream = _merra2_stream_id(year)
        rel_dir = f"MERRA2/{collection}.{version}/{year:04d}"
        fname_base = f"MERRA2_{stream}.tavgM_2d_{suffix}_Nx.{year:04d}"
        out_path = output_dir / f"{collection.lower()}_{year:04d}.nc"
        if out_path.exists() and out_path.stat().st_size > 0:
            print(f"Exists, skipping: {out_path}")
            saved.append(out_path)
            continue

        last_error: Optional[Exception] = None
        for h in hosts:
            urls = [f"{h}/opendap/{rel_dir}/{fname_base}{m:02d}.nc4" for m in range(1, 13)]
            try:
                print(f"Opening {collection} {year} via OPeNDAP at {h} ...")
                ds = xr.open_mfdataset(
                    urls,
                    engine="netcdf4",
                    combine="by_coords",
                    chunks={"time": 1},
                    decode_times=True,
                    parallel=False,
                )
                if variables:
                    # Keep only requested variables if provided
                    keep = [v for v in variables if v in ds]
                    if not keep:
                        print("Warning: none of the requested variables were found; writing all variables")
                    else:
                        ds = ds[keep]

                # Save with compression
                encoding = {var: {"zlib": True, "complevel": 4} for var in ds.data_vars}
                ds.to_netcdf(out_path, encoding=encoding)
                try:
                    ds.close()
                except Exception:
                    pass
                print(f"Saved: {out_path}")
                saved.append(out_path)
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                try:
                    ds.close()  # type: ignore[name-defined]
                except Exception:
                    pass
                print(f"  Fallback: {h} failed for {collection} {year}: {exc}")
                continue

        if last_error is not None and (not saved or saved[-1] != out_path):
            raise RuntimeError(f"Failed to fetch {collection} {year} via OPeNDAP: {last_error}")

    return saved


def download_merra2_monthly_s3(
    years: Iterable[int],
    output_dir: Path,
    collection: str = "M2TMNXLND",
    version: str = "5.12.4",
) -> List[Path]:
    """Download monthly MERRA-2 granules for given years via Earthdata Cloud S3.

    - Produces 12 monthly files per year in subdirectories under output_dir
    - Requires `earthaccess` and Earthdata credentials
    """
    _require_earthaccess()
    import earthaccess

    ensure_dir(output_dir)
    print("Authenticating with NASA Earthdata ...")
    earthaccess.login()

    all_saved: List[Path] = []
    for y in sorted(set(years)):
        print(f"Searching S3 monthly granules for {collection} {y} ...")
        params = {
            "short_name": collection,
            "temporal": (f"{y:04d}-01-01", f"{y:04d}-12-31"),
            "version": version,
        }
        try:
            results = earthaccess.search_data(cloud_hosted=True, **params)  # type: ignore[call-arg]
            if not results:
                # Fallback without cloud_hosted flag (older earthaccess)
                results = earthaccess.search_data(**params)
        except TypeError:
            results = earthaccess.search_data(**params)

        if not results:
            print(f"No results for {collection} {y}")
            continue

        year_dir = output_dir / f"{y:04d}"
        ensure_dir(year_dir)
        files = earthaccess.download(results, local_path=str(year_dir))
        paths = [Path(f) for f in files]
        for p in paths:
            print(f"Saved: {p}")
        all_saved.extend(paths)

    return all_saved


def download_smap_l3(
    temporal: Tuple[str, str],
    output_dir: Path,
    bbox: Optional[Tuple[float, float, float, float]] = None,
    version: Optional[str] = None,
    short_name: str = "SPL3SMP",
) -> List[Path]:
    """Download SMAP L3 Soil Moisture (default SPL3SMP) from NSIDC.

    Note: do not force data_center; NSIDC routing varies across versions.
    """
    _require_earthaccess()
    return _ea_search_and_download(short_name, temporal, version, bbox, output_dir, data_center=None)


def download_smap_l4(
    temporal: Tuple[str, str],
    output_dir: Path,
    bbox: Optional[Tuple[float, float, float, float]] = None,
    version: Optional[str] = None,
    short_name: str = "SPL4SMGP",
) -> List[Path]:
    """Download SMAP L4 (default SPL4SMGP) from NSIDC."""
    _require_earthaccess()
    return _ea_search_and_download(short_name, temporal, version, bbox, output_dir, data_center=None)


def download_smap_l4_monthly_to_yearly(
    start_year: int,
    end_year: int,
    output_dir: Path,
    bbox: Optional[Tuple[float, float, float, float]] = None,
    version: str = "008",
    short_name: str = "SPL4SMGP",
    cleanup_daily: bool = True,
    cleanup_monthly: bool = True
) -> List[Path]:
    """
    Download SMAP L4 data month by month, aggregate to monthly files,
    then combine into yearly files. This approach prevents data overflow.
    
    Args:
        start_year: Start year (e.g., 2015)
        end_year: End year (e.g., 2025)
        output_dir: Output directory for yearly files
        bbox: Optional bounding box
        version: SMAP L4 version (default: 008)
        short_name: Collection short name (default: SPL4SMGP)
        cleanup_daily: Remove daily files after monthly aggregation
        cleanup_monthly: Remove monthly files after yearly concatenation
    
    Returns:
        List of yearly NetCDF file paths
    """
    _require_earthaccess()
    import earthaccess
    import xarray as xr
    import numpy as np
    import h5py
    from datetime import datetime, timedelta
    import tempfile
    import shutil
    
    ensure_dir(output_dir)
    
    # Create temporary directories
    temp_daily_dir = output_dir / "temp_daily"
    temp_monthly_dir = output_dir / "temp_monthly"
    ensure_dir(temp_daily_dir)
    ensure_dir(temp_monthly_dir)
    
    yearly_files = []
    
    try:
        print(f"Starting SMAP L4 monthly-to-yearly download for {start_year}-{end_year}")
        print("Strategy: Download daily → Aggregate to monthly → Combine to yearly → Cleanup")
        
        for year in range(start_year, end_year + 1):
            print(f"\n📅 Processing year {year}...")
            year_monthly_files = []
            
            for month in range(1, 13):
                # Skip months before SMAP L4 start date (March 31, 2015)
                if year == 2015 and month < 4:
                    continue
                    
                # Skip future months
                current_date = datetime.now()
                if year > current_date.year or (year == current_date.year and month > current_date.month):
                    continue
                
                print(f"  📆 Processing {year}-{month:02d}...")
                
                # Calculate month boundaries
                month_start = datetime(year, month, 1)
                if month == 12:
                    month_end = datetime(year + 1, 1, 1) - timedelta(seconds=1)
                else:
                    month_end = datetime(year, month + 1, 1) - timedelta(seconds=1)
                
                temporal = (month_start.strftime("%Y-%m-%d"), month_end.strftime("%Y-%m-%d"))
                
                # Download daily files for this month
                print(f"    📥 Downloading daily files...")
                daily_files = _ea_search_and_download(
                    short_name, temporal, version, bbox, 
                    temp_daily_dir / f"{year:04d}_{month:02d}",
                    data_center=None
                )
                
                if not daily_files:
                    print(f"    ⚠️  No daily files found for {year}-{month:02d}")
                    continue
                
                print(f"    📊 Aggregating {len(daily_files)} daily files to monthly...")
                
                # Create monthly file by averaging daily data
                monthly_file = temp_monthly_dir / f"smap_l4_{year:04d}_{month:02d}.nc"
                try:
                    print(f"      🔄 Processing {len(daily_files)} daily files...")
                    
                    # Process SMAP L4 HDF5 files
                    monthly_data = None
                    count = 0
                    
                    for i, daily_file in enumerate(daily_files):
                        print(f"        Processing file {i+1}/{len(daily_files)}: {daily_file.name}")
                        
                        try:
                            # Read SMAP L4 HDF5 file
                            with h5py.File(daily_file, 'r') as f:
                                # Extract geophysical data
                                gph_data = f['Geophysical_Data']
                                
                                # Get soil moisture variables
                                sm_surface = np.array(gph_data['sm_surface'][:])
                                sm_rootzone = np.array(gph_data['sm_rootzone'][:])
                                
                                # Get coordinates (first file only)
                                if monthly_data is None:
                                    # Get lat/lon from cell center coordinates
                                    if 'cell_lat' in gph_data and 'cell_lon' in gph_data:
                                        lat = np.array(gph_data['cell_lat'][:])
                                        lon = np.array(gph_data['cell_lon'][:])
                                    else:
                                        # Fallback to metadata if needed
                                        metadata = f.attrs
                                        lat_min = metadata.get('SouthBoundingCoordinate', -85.044)
                                        lat_max = metadata.get('NorthBoundingCoordinate', 85.044)
                                        lon_min = metadata.get('WestBoundingCoordinate', -180.0)
                                        lon_max = metadata.get('EastBoundingCoordinate', 180.0)
                                        
                                        # Create coordinate arrays based on shape
                                        nlat, nlon = sm_surface.shape
                                        lat = np.linspace(lat_min, lat_max, nlat)
                                        lon = np.linspace(lon_min, lon_max, nlon)
                                    
                                    # Initialize accumulator arrays
                                    monthly_data = {
                                        'sm_surface_sum': np.zeros_like(sm_surface, dtype=np.float64),
                                        'sm_rootzone_sum': np.zeros_like(sm_rootzone, dtype=np.float64),
                                        'sm_surface_count': np.zeros_like(sm_surface, dtype=np.int32),
                                        'sm_rootzone_count': np.zeros_like(sm_rootzone, dtype=np.int32),
                                        'lat': lat,
                                        'lon': lon
                                    }
                                
                                # Get fill value
                                fill_value = gph_data['sm_surface'].attrs.get('_FillValue', -9999.0)
                                
                                # Accumulate valid data
                                valid_surface = (sm_surface != fill_value) & (~np.isnan(sm_surface))
                                valid_rootzone = (sm_rootzone != fill_value) & (~np.isnan(sm_rootzone))
                                
                                monthly_data['sm_surface_sum'][valid_surface] += sm_surface[valid_surface]
                                monthly_data['sm_rootzone_sum'][valid_rootzone] += sm_rootzone[valid_rootzone]
                                monthly_data['sm_surface_count'][valid_surface] += 1
                                monthly_data['sm_rootzone_count'][valid_rootzone] += 1
                                
                                count += 1
                                
                        except Exception as e:
                            print(f"        ⚠️  Error processing {daily_file.name}: {e}")
                            continue
                        
                        # Force garbage collection
                        import gc
                        gc.collect()
                    
                    if count == 0 or monthly_data is None:
                        print(f"    ❌ No valid data processed for {year}-{month:02d}")
                        continue
                    
                    # Calculate monthly means
                    print(f"      📈 Calculating monthly means from {count} files...")
                    sm_surface_mean = np.full_like(monthly_data['sm_surface_sum'], np.nan)
                    sm_rootzone_mean = np.full_like(monthly_data['sm_rootzone_sum'], np.nan)
                    
                    mask_surface = monthly_data['sm_surface_count'] > 0
                    mask_rootzone = monthly_data['sm_rootzone_count'] > 0
                    
                    sm_surface_mean[mask_surface] = (
                        monthly_data['sm_surface_sum'][mask_surface] / 
                        monthly_data['sm_surface_count'][mask_surface]
                    )
                    sm_rootzone_mean[mask_rootzone] = (
                        monthly_data['sm_rootzone_sum'][mask_rootzone] / 
                        monthly_data['sm_rootzone_count'][mask_rootzone]
                    )
                    
                    # Create xarray dataset
                    print(f"      💾 Saving monthly file...")
                    
                    # Create time coordinate for middle of month
                    time_val = np.datetime64(f"{year:04d}-{month:02d}-15")
                    
                    ds = xr.Dataset(
                        {
                            'sm_surface': xr.DataArray(
                                sm_surface_mean[np.newaxis, :, :],
                                dims=['time', 'lat', 'lon'],
                                attrs={
                                    'long_name': 'Surface soil moisture',
                                    'units': 'm3/m3',
                                    'valid_min': 0.0,
                                    'valid_max': 1.0
                                }
                            ),
                            'sm_rootzone': xr.DataArray(
                                sm_rootzone_mean[np.newaxis, :, :],
                                dims=['time', 'lat', 'lon'],
                                attrs={
                                    'long_name': 'Root zone soil moisture',
                                    'units': 'm3/m3',
                                    'valid_min': 0.0,
                                    'valid_max': 1.0
                                }
                            ),
                            'observation_count': xr.DataArray(
                                monthly_data['sm_surface_count'][np.newaxis, :, :],
                                dims=['time', 'lat', 'lon'],
                                attrs={
                                    'long_name': 'Number of valid observations',
                                    'units': 'count'
                                }
                            )
                        },
                        coords={
                            'time': [time_val],
                            'lat': monthly_data['lat'],
                            'lon': monthly_data['lon']
                        },
                        attrs={
                            'title': f'SMAP L4 Monthly Mean - {year:04d}-{month:02d}',
                            'source': f'Aggregated from {count} daily SPL4SMGP files',
                            'institution': 'NASA NSIDC',
                            'processing_date': datetime.now().isoformat()
                        }
                    )
                    
                    # Save with compression
                    encoding = {
                        var: {'zlib': True, 'complevel': 4, 'dtype': 'float32'} 
                        for var in ['sm_surface', 'sm_rootzone']
                    }
                    encoding['observation_count'] = {'zlib': True, 'complevel': 4, 'dtype': 'int16'}
                    
                    ds.to_netcdf(monthly_file, encoding=encoding)
                    ds.close()
                    gc.collect()
                    
                    year_monthly_files.append(monthly_file)
                    print(f"    ✅ Monthly file created: {monthly_file.name}")
                    
                except Exception as exc:
                    print(f"    ❌ Failed to create monthly file: {exc}")
                    continue
                
                # Cleanup daily files if requested
                if cleanup_daily:
                    print(f"    🗑️  Cleaning up daily files...")
                    for daily_file in daily_files:
                        try:
                            daily_file.unlink()
                        except Exception:
                            pass
                    # Remove daily directory
                    try:
                        shutil.rmtree(temp_daily_dir / f"{year:04d}_{month:02d}")
                    except Exception:
                        pass
            
            # Combine monthly files into yearly file
            if year_monthly_files:
                print(f"  🔗 Combining {len(year_monthly_files)} monthly files to yearly...")
                yearly_file = output_dir / f"smap_l4_{year}.nc"
                
                try:
                    # Use xarray to concatenate monthly files
                    print(f"    🔄 Concatenating monthly files...")
                    
                    monthly_datasets = []
                    for monthly_file in sorted(year_monthly_files):
                        ds = xr.open_dataset(monthly_file)
                        monthly_datasets.append(ds)
                    
                    # Concatenate along time dimension
                    yearly_ds = xr.concat(monthly_datasets, dim='time')
                    
                    # Sort by time
                    yearly_ds = yearly_ds.sortby('time')
                    
                    # Close monthly datasets
                    for ds in monthly_datasets:
                        ds.close()
                    
                    # Save yearly file with compression
                    print(f"    💾 Saving yearly file with compression...")
                    encoding = {
                        var: {'zlib': True, 'complevel': 4, 'dtype': 'float32'} 
                        for var in ['sm_surface', 'sm_rootzone']
                    }
                    encoding['observation_count'] = {'zlib': True, 'complevel': 4, 'dtype': 'int16'}
                    
                    yearly_ds.attrs.update({
                        'title': f'SMAP L4 Yearly Mean - {year}',
                        'processing_date': datetime.now().isoformat()
                    })
                    
                    yearly_ds.to_netcdf(yearly_file, encoding=encoding)
                    yearly_ds.close()
                    
                    import gc
                    gc.collect()
                    
                    yearly_files.append(yearly_file)
                    print(f"  ✅ Yearly file created: {yearly_file.name}")
                    
                except Exception as exc:
                    print(f"  ❌ Failed to create yearly file: {exc}")
                    continue
                
                # Cleanup monthly files if requested
                if cleanup_monthly:
                    print(f"  🗑️  Cleaning up monthly files...")
                    for monthly_file in year_monthly_files:
                        try:
                            monthly_file.unlink()
                        except Exception:
                            pass
        
        print(f"\n🎉 SMAP L4 download complete! Created {len(yearly_files)} yearly files")
        return yearly_files
        
    finally:
        # Cleanup temporary directories
        print("🧹 Cleaning up temporary directories...")
        try:
            shutil.rmtree(temp_daily_dir)
            shutil.rmtree(temp_monthly_dir)
        except Exception:
            pass


# -----------------------------
# SMAP L4 HTTPS (NSIDC direct, SPL4SMGP v8)
# -----------------------------

_NSIDC_BASES = [
    # Earthdata Cloud primary
    "https://data.nsidc.earthdatacloud.nasa.gov/nsidc-daac-data/SMAP",
    # Legacy on-prem (may be retired but keep as fallback)
    "https://n5eil01u.ecs.nsidc.org/SMAP",
]


def _read_netrc_auth(*hosts: str) -> Optional[Tuple[str, str]]:
    try:
        n = _netrc.netrc()
    except Exception:
        n = None
    if n:
        for host in hosts:
            try:
                auth = n.authenticators(host)
                if auth and auth[0] and auth[2]:
                    return (auth[0], auth[2])
            except Exception:
                continue
    # Optional project-local credentials
    try:
        proj_netrc = Path("data/auth/netrc")
        if proj_netrc.exists():
            n2 = _netrc.netrc(str(proj_netrc))
            for host in hosts:
                auth = n2.authenticators(host)
                if auth and auth[0] and auth[2]:
                    return (auth[0], auth[2])
    except Exception:
        pass
    return None


def _http_listdir(session: requests.Session, url: str, timeout: int = 45) -> List[str]:
    """List directory contents from HTTP directory listing."""
    try:
        r = session.get(url, timeout=timeout)
        if r.status_code == 401:
            raise RuntimeError("Authentication failed - check your CEDA credentials")
        elif r.status_code == 403:
            raise RuntimeError("Access forbidden - check permissions for this dataset")
        elif r.status_code == 404:
            raise RuntimeError("Directory not found - check the URL path")
        elif r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.reason}")
        
        # Extract HREFs from directory index - handle different formats
        # CEDA uses format: <a href="filename">display_name</a>
        hrefs = re.findall(r'href\s*=\s*["\']([^"\']+)["\']', r.text, flags=re.IGNORECASE)
        
        # Filter out navigation links and normalize
        filtered = []
        for h in hrefs:
            # Skip empty, query strings, parent/current dir, absolute URLs
            if not h or h.startswith("?") or h in ("/", "../", "./", "..") or h.startswith("http"):
                continue
            # Remove trailing slashes from directories
            h = h.rstrip("/")
            if h:
                filtered.append(h)
        
        # Debug: if no files found, it might be a parsing issue
        if not filtered:
            # Try alternative parsing for CEDA's format
            # Look for NetCDF files specifically in the HTML
            nc_pattern = r'href\s*=\s*["\']([^"\']*\.nc[^"\']*)["\']'
            nc_files = re.findall(nc_pattern, r.text, flags=re.IGNORECASE)
            filtered.extend(nc_files)
        
        return filtered
        
    except requests.exceptions.Timeout:
        raise RuntimeError(f"Request timeout after {timeout}s")
    except requests.exceptions.ConnectionError:
        raise RuntimeError("Connection error - check internet connection")
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Request failed: {e}")


def _iter_days(start: str, end: str):
    s = datetime.fromisoformat(start)
    e = datetime.fromisoformat(end)
    cur = datetime(s.year, s.month, s.day)
    last = datetime(e.year, e.month, e.day)
    while cur <= last:
        yield cur
        cur += timedelta(days=1)


def download_smap_l4_https(
    temporal: Tuple[str, str],
    output_dir: Path,
    version: str = "008",
) -> List[Path]:
    """Direct HTTPS crawl of NSIDC SPL4SMGP v{version} daily folders.

    - Uses ~/.netrc (or data/auth/netrc) credentials for 'urs.earthdata.nasa.gov'
    - Crawls day directories and downloads .h5 granules named 'SMAP_L4_SM_gph_*.h5'
    """
    ensure_dir(output_dir)
    sess = requests.Session()
    auth = _read_netrc_auth("urs.earthdata.nasa.gov", "data.nsidc.earthdatacloud.nasa.gov", "n5eil01u.ecs.nsidc.org")
    if auth:
        sess.auth = auth
    saved: List[Path] = []

    start, end = temporal
    for day in _iter_days(start, end):
        y = f"{day:%Y}"; m = f"{day:%m}"; d = f"{day:%d}"
        sub = f"SPL4SMGP.{version}/{y}.{m}.{d}/"
        # Try bases in order
        day_urls = [f"{base}/{sub}" for base in _NSIDC_BASES]
        listing: List[str] = []
        base_url: Optional[str] = None
        for base in day_urls:
            listing = _http_listdir(sess, base)
            if listing:
                base_url = base
                break
        if not listing or base_url is None:
            # Nothing for this day at probed endpoints
            continue
        # Filter to SMAP L4 geophysical files
        for name in listing:
            if not name.endswith('.h5'):
                continue
            if not name.startswith('SMAP_L4_SM_gph_'):
                continue
            dest = output_dir / name
            if dest.exists():
                continue
            try:
                url = base_url + name
                with sess.get(url, stream=True, timeout=60) as r:
                    r.raise_for_status()
                    with open(dest, 'wb') as f:
                        for chunk in r.iter_content(chunk_size=1_048_576):
                            if chunk:
                                f.write(chunk)
                print(f"Saved: {dest}")
                saved.append(dest)
            except Exception as exc:
                print(f"Failed to download {name}: {exc}")
                if dest.exists():
                    try:
                        dest.unlink()
                    except Exception:
                        pass
                continue
    return saved


# -----------------------------
# SMAP L4 via Google Earth Engine (monthly → NetCDF)
# -----------------------------

def _require_ee():
    try:
        import ee  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "earthengine-api is required. Install with `pip install earthengine-api` and authenticate."
        ) from exc
    return ee


def _ee_initialize():
    ee = _require_ee()
    service_account = os.environ.get("EE_SERVICE_ACCOUNT")
    private_key = os.environ.get("EE_PRIVATE_KEY") or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    try:
        if service_account and private_key and os.path.exists(private_key):
            credentials = ee.ServiceAccountCredentials(service_account, private_key)
            ee.Initialize(credentials, project=os.environ.get("EE_PROJECT", "ee-croppers1"))
        else:
            ee.Initialize(project=os.environ.get("EE_PROJECT", "ee-croppers1"))
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Failed to initialize Google Earth Engine. Set 'EE_SERVICE_ACCOUNT' and 'EE_PRIVATE_KEY' (path to JSON key) or run `earthengine authenticate`."
        ) from exc
    return ee


def _month_start(dt: datetime) -> datetime:
    return datetime(dt.year, dt.month, 1)


def _iter_months(start: str, end: str):
    s = datetime.fromisoformat(start)
    e = datetime.fromisoformat(end)
    cur = _month_start(s)
    last = _month_start(e)
    while cur <= last:
        yield cur
        year = cur.year + (1 if cur.month == 12 else 0)
        month = 1 if cur.month == 12 else cur.month + 1
        cur = datetime(year, month, 1)


def _ensure_rioxarray():
    try:
        import rioxarray  # noqa: F401
        import xarray  # noqa: F401
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "rioxarray and xarray are required. Install with `pip install rioxarray xarray`."
        ) from exc


def _download_ee_image_to_tif(ee, image, out_tif: Path, region, scale: int = 11000, crs: str = "EPSG:4326") -> Path:
    params = {
        "scale": scale,
        "crs": crs,
        "region": region,
        "filePerBand": False,
        "format": "GEO_TIFF",
    }
    url = image.getDownloadURL(params)
    tmp = out_tif.with_suffix(".download")
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1_048_576):
                if chunk:
                    f.write(chunk)
    if is_zipfile(tmp):
        with ZipFile(tmp, "r") as zf:
            tif_names = [n for n in zf.namelist() if n.lower().endswith(".tif")]
            if not tif_names:
                raise RuntimeError(f"No GeoTIFF found in EE download zip: {tmp}")
            with zf.open(tif_names[0]) as zf_tif, open(out_tif, "wb") as out_f:
                out_f.write(zf_tif.read())
        try:
            tmp.unlink()
        except Exception:
            pass
    else:
        tmp.rename(out_tif)
    return out_tif


def _tif_to_netcdf(tif_path: Path, nc_path: Path, band_names: list[str]) -> Path:
    _ensure_rioxarray()
    import rioxarray as rxr

    da = rxr.open_rasterio(tif_path)
    if len(band_names) == da.sizes.get("band", 1):
        da = da.assign_coords(band=band_names)
        ds = da.to_dataset(dim="band")
    else:
        ds = da.to_dataset(name="band_1")
    nc_path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(nc_path)
    try:
        ds.close()
    except Exception:
        pass
    return nc_path


def download_smap_l4_gee_monthly(
    temporal: Tuple[str, str],
    output_dir: Path,
    bands: Optional[list[str]] = None,
) -> List[Path]:
    """Use Google Earth Engine to compute monthly means of SMAP L4 and save as NetCDF.

    - Default bands: sm_surface, sm_rootzone
    - Global extent (-180, -85.044, 180, 85.044) in EPSG:4326
    - ~11 km nominal scale
    """
    ee = _ee_initialize()
    ensure_dir(output_dir)

    if bands is None:
        bands = ["sm_surface", "sm_rootzone"]

    collection = ee.ImageCollection("NASA/SMAP/SPL4SMGP/008").select(bands)
    region = ee.Geometry.Rectangle([-180.0, -85.044, 180.0, 85.044], geodesic=False)

    start, end = temporal
    saved_nc: List[Path] = []
    for month_start in _iter_months(start, end):
        if month_start.month == 12:
            month_end = datetime(month_start.year + 1, 1, 1)
        else:
            month_end = datetime(month_start.year, month_start.month + 1, 1)

        ee_start = ee.Date(month_start.strftime("%Y-%m-%d"))
        ee_end = ee.Date(month_end.strftime("%Y-%m-%d"))
        monthly_mean = (
            collection
            .filterDate(ee_start, ee_end)
            .mean()
            .set({"system:time_start": ee_start.millis()})
        )
        monthly_mean = monthly_mean.toFloat()

        y = month_start.year
        m = month_start.month
        base_name = f"SMAP_L4_monthly_{y:04d}_{m:02d}"
        tif_path = output_dir / f"{base_name}.tif"
        nc_path = output_dir / f"{base_name}.nc"

        if nc_path.exists():
            print(f"Exists, skipping: {nc_path}")
            saved_nc.append(nc_path)
            continue

        try:
            print(f"Exporting {base_name} from Earth Engine → GeoTIFF ...")
            _download_ee_image_to_tif(ee, monthly_mean, tif_path, region, scale=13000, crs="EPSG:4326")
            print(f"Converting to NetCDF: {nc_path}")
            _tif_to_netcdf(tif_path, nc_path, bands)
            try:
                tif_path.unlink()
            except Exception:
                pass
            print(f"Saved: {nc_path}")
            saved_nc.append(nc_path)
        except Exception as exc:
            print(f"Failed month {y}-{m:02d}: {exc}")
            if tif_path.exists():
                try:
                    tif_path.unlink()
                except Exception:
                    pass
            if nc_path.exists():
                try:
                    nc_path.unlink()
                except Exception:
                    pass
            continue

    return saved_nc

# -----------------------------
# SoMo.ML (Figshare) & CASM (Zenodo)
# -----------------------------

def _figshare_download_article(article_id: int, output_dir: Path) -> List[Path]:
    """Download all files from a Figshare article using the public API."""
    ensure_dir(output_dir)
    api_url = f"https://api.figshare.com/v2/articles/{article_id}"
    print(f"Fetching Figshare article {article_id} ...")
    r = requests.get(api_url, timeout=60)
    r.raise_for_status()
    data = r.json()
    files = data.get("files", [])
    saved: List[Path] = []
    for f in files:
        name = f.get("name") or f.get("filename")
        link = f.get("download_url") or f.get("supplied_md5")
        if not name or not link:
            continue
        out = output_dir / name
        print(f"Downloading from Figshare: {name}")
        save_stream(link, out)
        print(f"Saved: {out}")
        saved.append(out)
    return saved


def download_somo_ml(output_dir: Path, layers: Optional[List[int]] = None) -> List[Path]:
    """Download SoMo.ML via Figshare article IDs (default layers 1–3)."""
    ensure_dir(output_dir)
    # Known article IDs for SoMo.ML layers (may change upstream)
    layer_to_article = {
        1: 13052792,
        2: 13053011,
        3: 13053398,
    }
    if not layers:
        layers = [1, 2, 3]
    saved: List[Path] = []
    for layer in layers:
        article = layer_to_article.get(layer)
        if not article:
            print(f"Unknown SoMo.ML layer: {layer}")
            continue
        try:
            saved += _figshare_download_article(article, output_dir)
        except Exception as exc:
            print(f"Failed to download SoMo.ML layer {layer} (article {article}): {exc}")
    return saved


def download_zenodo_record(record_id: int, output_dir: Path) -> List[Path]:
    """Download all files from a Zenodo record using the public API."""
    ensure_dir(output_dir)
    api_url = f"https://zenodo.org/api/records/{record_id}"
    print(f"Fetching Zenodo record {record_id} ...")
    r = requests.get(api_url, timeout=60)
    r.raise_for_status()
    data = r.json()
    files = data.get("files", [])
    if not files:
        print("No files listed in the record.")
        return []
    saved: List[Path] = []
    for f in files:
        fname = f.get("key") or f.get("filename")
        link = f.get("links", {}).get("self") or f.get("links", {}).get("download")
        if not fname or not link:
            continue
        out = output_dir / fname
        print(f"Downloading from Zenodo: {fname}")
        save_stream(link, out)
        print(f"Saved: {out}")
        saved.append(out)
    return saved


def download_casm(output_dir: Path, record_id: int = 7072512) -> List[Path]:
    return download_zenodo_record(record_id, output_dir)


# -----------------------------
# GLEAM (SFTP via Paramiko)
# -----------------------------


def _require_paramiko():
    try:
        import paramiko  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "paramiko is required. Install with `pip install paramiko`."
        ) from exc
    return paramiko


def _sftp_connect(host: str, port: int, username: str, password: str):
    paramiko = _require_paramiko()
    client = paramiko.Transport((host, port))
    client.connect(username=username, password=password)
    sftp = paramiko.SFTPClient.from_transport(client)
    # Expose transport for closing later
    sftp._transport = client  # type: ignore[attr-defined]
    return sftp


def _sftp_close(sftp) -> None:
    try:
        try:
            sftp.close()
        finally:
            if hasattr(sftp, "_transport"):
                sftp._transport.close()  # type: ignore[attr-defined]
    except Exception:
        pass


def _gleam_default_creds():
    return (
        os.environ.get("GLEAM_SFTP_HOST", "hydras.ugent.be"),
        int(os.environ.get("GLEAM_SFTP_PORT", "2225")),
        os.environ.get("GLEAM_SFTP_USER", "gleamuser"),
        os.environ.get("GLEAM_SFTP_PASS", "GLEAM4#h-cel_924"),
    )


def _is_netcdf_name(name: str) -> bool:
    n = name.lower()
    return n.endswith(".nc") or n.endswith(".nc4")


def download_gleam(
    version: str,
    variables: List[str],
    output_dir: Path,
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
) -> List[Path]:
    """Download GLEAM monthly data for given variables via SFTP.

    - version: e.g., 'v4.2a' or 'v4.1a'
    - variables: e.g., ['SMrz', 'SMs']
    - start_year/end_year: optional filename filter if years appear in names
    - Output structure: {output_dir}/{version}/monthly/{var}/<files>
    """
    ensure_dir(output_dir)
    host, port, user, pw = _gleam_default_creds()
    base_remote = f"/data/{version}/monthly"

    saved: List[Path] = []
    sftp = None
    try:
        print(f"Connecting to GLEAM SFTP {host}:{port} as {user} ...")
        sftp = _sftp_connect(host, port, user, pw)
        for var in variables:
            remote_dir = f"{base_remote}/{var}"
            local_dir = output_dir / version / "monthly" / var
            ensure_dir(local_dir)
            try:
                names = sftp.listdir(remote_dir)
            except Exception as exc:
                print(f"Skip {var}: cannot list {remote_dir}: {exc}")
                continue

            # Filter netcdf files, optionally by year substring
            for name in sorted(names):
                if not _is_netcdf_name(name):
                    continue
                if start_year or end_year:
                    # naive filename year filter
                    yr = None
                    for token in name.replace("-", "_").split("_"):
                        if token.isdigit() and len(token) == 4:
                            try:
                                yr = int(token)
                                break
                            except Exception:
                                pass
                    if yr is not None:
                        if start_year and yr < start_year:
                            continue
                        if end_year and yr > end_year:
                            continue
                local_path = local_dir / name
                if local_path.exists() and local_path.stat().st_size > 0:
                    continue
                remote_path = f"{remote_dir}/{name}"
                tmp_path = local_path.with_suffix(local_path.suffix + ".part")
                tries = 0
                while True:
                    tries += 1
                    try:
                        print(f"Downloading {var}: {name}")
                        with open(tmp_path, "wb") as out_f:
                            sftp.getfo(remote_path, out_f)
                        tmp_path.rename(local_path)
                        saved.append(local_path)
                        break
                    except Exception as exc:
                        print(f"Failed {name} (try {tries}): {exc}")
                        if tries >= 5:
                            # give up on this file
                            try:
                                if tmp_path.exists():
                                    tmp_path.unlink()
                            except Exception:
                                pass
                            break
                        # Reconnect and retry
                        _sftp_close(sftp)
                        sftp = _sftp_connect(host, port, user, pw)
                        continue
        return saved
    finally:
        if sftp:
            _sftp_close(sftp)

# -----------------------------
# CLI
# -----------------------------


def parse_years(years: str) -> List[int]:
    years_list: List[int] = []
    for part in years.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-", 1)
            years_list.extend(list(range(int(start), int(end) + 1)))
        elif part:
            years_list.append(int(part))
    return sorted(set(years_list))


def parse_months(months: str) -> List[int]:
    months_list: List[int] = []
    for part in months.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-", 1)
            months_list.extend(list(range(int(start), int(end) + 1)))
        elif part:
            months_list.append(int(part))
    months_list = [m for m in months_list if 1 <= m <= 12]
    return sorted(set(months_list))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download soil moisture datasets into the ./data folder",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # ERA5-Land monthly
    p_era5l = sub.add_parser("era5-land", help="Download ERA5-Land monthly means (swvl1–swvl4)")
    p_era5l.add_argument("--years", default=None, help="e.g., '1950-{}' (defaults to full range)".format(date.today().year))
    p_era5l.add_argument("--months", default=None, help="e.g., '1-12' (defaults to all months)")
    p_era5l.add_argument("--out", default="data/ERA5-Land", help="Output directory")

    # ERA5 monthly
    p_era5 = sub.add_parser("era5", help="Download ERA5 monthly means (swvl1–swvl4)")
    p_era5.add_argument("--years", default=None, help="e.g., '1940-{}' (defaults to full range)".format(date.today().year))
    p_era5.add_argument("--months", default=None, help="e.g., '1-12' (defaults to all months)")
    p_era5.add_argument("--out", default="data/ERA5", help="Output directory")

    # GLDAS v2.1/v2.0
    p_gldas21 = sub.add_parser("gldas21", help="Download GLDAS NOAH v2.1 (3-hourly, 0.25°)")
    p_gldas21.add_argument("--start", default=None, help="YYYY-MM-DD (defaults to 2000-01-01)")
    p_gldas21.add_argument("--end", default=None, help="YYYY-MM-DD (defaults to today)")
    p_gldas21.add_argument("--out", default="data/GLDAS_2.1", help="Output directory")
    p_gldas21.add_argument("--bbox", default=None, help="minlon,minlat,maxlon,maxlat (optional)")

    p_gldas20 = sub.add_parser("gldas20", help="Download GLDAS NOAH v2.0 (3-hourly, 0.25°)")
    p_gldas20.add_argument("--start", default=None, help="YYYY-MM-DD (defaults to 1948-01-01)")
    p_gldas20.add_argument("--end", default=None, help="YYYY-MM-DD (defaults to 2014-12-31)")
    p_gldas20.add_argument("--out", default="data/GLDAS_2.0", help="Output directory")
    p_gldas20.add_argument("--bbox", default=None, help="minlon,minlat,maxlon,maxlat (optional)")

    # FLDAS
    p_fldas = sub.add_parser("fldas", help="Download FLDAS (monthly or 3-hourly)")
    p_fldas.add_argument("--start", default=None, help="YYYY-MM-DD (defaults to 1982-01-01)")
    p_fldas.add_argument("--end", default=None, help="YYYY-MM-DD (defaults to today)")
    p_fldas.add_argument("--out", default="data/FLDAS", help="Output directory")
    p_fldas.add_argument("--short-name", default="FLDAS_NOAH01_C_GL_M", help="FLDAS collection short name")
    p_fldas.add_argument("--bbox", default=None, help="minlon,minlat,maxlon,maxlat (optional)")

    # MERRA-2
    p_merra = sub.add_parser("merra2", help="Download MERRA-2 (e.g., M2T1NXLND land diagnostics) - RECOMMENDED: use --monthly-to-yearly flag")
    p_merra.add_argument("--start", default=None, help="YYYY-MM-DD (defaults to 1980-01-01)")
    p_merra.add_argument("--end", default=None, help="YYYY-MM-DD (defaults to today)")
    p_merra.add_argument("--out", default="data/MERRA-2", help="Output directory")
    p_merra.add_argument("--short-name", default="M2T1NXLND", help="MERRA-2 collection short name")
    p_merra.add_argument("--version", default="5.12.4", help="Collection version (optional)")
    p_merra.add_argument("--bbox", default=None, help="minlon,minlat,maxlon,maxlat (optional)")
    p_merra.add_argument("--monthly-to-yearly", action="store_true", 
                        help="Download month by month, create monthly files, then combine to yearly files (RECOMMENDED)")
    p_merra.add_argument("--start-year", type=int, help="Start year for monthly-to-yearly approach (e.g., 1980)")
    p_merra.add_argument("--end-year", type=int, help="End year for monthly-to-yearly approach (e.g., 2025)")
    p_merra.add_argument("--keep-monthly", action="store_true", help="Keep monthly files (default: remove after yearly creation)")
    p_merra.add_argument("--keep-daily", action="store_true", help="Keep daily files (default: remove after monthly creation)")

    # MERRA-2 monthly (direct monthly products): OPeNDAP → yearly files OR S3 → monthly files
    p_merra_monthly = sub.add_parser("merra2-monthly", help="Download MERRA-2 monthly products (M2TMNXLND/M2TMNXSLV) via OPeNDAP or S3")
    p_merra_monthly.add_argument("--years", required=True, help="Years, e.g., '1980-2025' or '2000,2005,2010'")
    p_merra_monthly.add_argument("--collection", default="M2TMNXLND", choices=["M2TMNXLND", "M2TMNXSLV"], help="Monthly collection")
    p_merra_monthly.add_argument("--version", default="5.12.4", help="Collection version")
    p_merra_monthly.add_argument("--mode", default="opendap", choices=["opendap", "s3"], help="Transfer mode")
    p_merra_monthly.add_argument("--variables", default=None, help="Comma-separated variable names to keep (OPeNDAP only)")
    p_merra_monthly.add_argument("--host", default=None, help="Override OPeNDAP host (e.g., https://goldsmr4.gesdisc.eosdis.nasa.gov)")
    p_merra_monthly.add_argument("--out", default="data/MERRA-2/monthly", help="Output directory")

    # SMAP
    p_smap3 = sub.add_parser("smap-l3", help="Download SMAP L3 (SPL3SMP or SPL3SMP_E)")
    p_smap3.add_argument("--start", default=None, help="YYYY-MM-DD (defaults to 2015-04-01)")
    p_smap3.add_argument("--end", default=None, help="YYYY-MM-DD (defaults to today)")
    p_smap3.add_argument("--out", default="data/SMAP_L3", help="Output directory")
    p_smap3.add_argument("--short-name", default="SPL3SMP", help="Collection short name (SPL3SMP or SPL3SMP_E)")
    p_smap3.add_argument("--version", default="009", help="Collection version (e.g., 009, 010)")
    p_smap3.add_argument("--bbox", default=None, help="minlon,minlat,maxlon,maxlat (optional)")

    p_smap4 = sub.add_parser("smap-l4", help="Download SMAP L4 (SPL4SMGP) - RECOMMENDED: use --monthly-to-yearly flag")
    p_smap4.add_argument("--start", default=None, help="YYYY-MM-DD (defaults to 2015-03-31)")
    p_smap4.add_argument("--end", default=None, help="YYYY-MM-DD (defaults to today)")
    p_smap4.add_argument("--out", default="data/SMAP_L4", help="Output directory")
    p_smap4.add_argument("--short-name", default="SPL4SMGP", help="Collection short name")
    p_smap4.add_argument("--version", default="008", help="Collection version (e.g., 008)")
    p_smap4.add_argument("--bbox", default=None, help="minlon,minlat,maxlon,maxlat (optional)")
    p_smap4.add_argument("--monthly-to-yearly", action="store_true", 
                        help="Download day by day, aggregate to monthly, then combine to yearly files (RECOMMENDED)")
    p_smap4.add_argument("--start-year", type=int, help="Start year for monthly-to-yearly approach (e.g., 2015)")
    p_smap4.add_argument("--end-year", type=int, help="End year for monthly-to-yearly approach (e.g., 2025)")
    p_smap4.add_argument("--keep-monthly", action="store_true", help="Keep monthly files (default: remove after yearly creation)")
    p_smap4.add_argument("--keep-daily", action="store_true", help="Keep daily files (default: remove after monthly creation)")

    # SMAP L4 via HTTPS crawler (NSIDC)
    p_smap4_https = sub.add_parser("smap-l4-https", help="Download SMAP L4 via NSIDC HTTPS (SPL4SMGP)")
    p_smap4_https.add_argument("--start", default=None, help="YYYY-MM-DD (defaults to 2015-03-31)")
    p_smap4_https.add_argument("--end", default=None, help="YYYY-MM-DD (defaults to today)")
    p_smap4_https.add_argument("--out", default="data/SMAP_L4", help="Output directory")
    p_smap4_https.add_argument("--version", default="008", help="Collection version (e.g., 008)")

    # SMAP L4 via Google Earth Engine (monthly NC)
    p_smap4_gee = sub.add_parser("smap-l4-gee", help="Download SMAP L4 monthly means via Google Earth Engine (NetCDF)")
    p_smap4_gee.add_argument("--start", default=None, help="YYYY-MM-DD (defaults to 2015-03-31)")
    p_smap4_gee.add_argument("--end", default=None, help="YYYY-MM-DD (defaults to today)")
    p_smap4_gee.add_argument("--out", default="data/SMAP_L4", help="Output directory")
    p_smap4_gee.add_argument("--bands", default="sm_surface,sm_rootzone", help="Comma-separated band names from the EE dataset")

    # ESA CCI SM Monthly (CEDA Archive) - Open Access
    p_cci = sub.add_parser("cci-sm-monthly", help="Download ESA CCI soil moisture from CEDA Archive (open access)")
    p_cci.add_argument("--years", default=None, help="e.g., '1980-2023' (defaults to 1991-2019 for v08.1)")
    p_cci.add_argument("--product", default="COMBINED", choices=["COMBINED", "ACTIVE", "PASSIVE"], help="CCI product type")
    p_cci.add_argument("--version", default="v08.1", help="CCI dataset version (e.g., v08.1, v07.1)")
    p_cci.add_argument("--out", default="data/ESA_CCI", help="Output directory")
    p_cci.add_argument("--debug", action="store_true", help="Enable debug output")

    # GLEAM (SFTP)
    p_gleam = sub.add_parser("gleam", help="Download GLEAM monthly data via SFTP (e.g., SMrz, SMs)")
    p_gleam.add_argument("--version", default="v4.2a", help="GLEAM version directory (e.g., v4.2a, v4.1a)")
    p_gleam.add_argument("--vars", default="SMrz,SMs", help="Comma-separated variable names (e.g., SMrz,SMs)")
    p_gleam.add_argument("--out", default="data/GLEAM", help="Output directory")
    p_gleam.add_argument("--start-year", type=int, default=None, help="Optional start year filter (e.g., 1980)")
    p_gleam.add_argument("--end-year", type=int, default=None, help="Optional end year filter (e.g., 2023)")
    p_gleam.add_argument("--host", default=None, help="Override SFTP host (default hydras.ugent.be)")
    p_gleam.add_argument("--port", type=int, default=None, help="Override SFTP port (default 2225)")
    p_gleam.add_argument("--user", default=None, help="Override SFTP username")
    p_gleam.add_argument("--password", default=None, help="Override SFTP password")

    # CPC
    p_cpc = sub.add_parser("cpc", help="Download CPC monthly soil moisture (soilw.mon.mean.v2.nc)")
    p_cpc.add_argument("--out", default="data/CPC", help="Output directory")

    # SoMo.ML
    p_somo = sub.add_parser("somo-ml", help="Download SoMo.ML Layers 1–3 (Figshare)")
    p_somo.add_argument("--out", default="data/SoMo_ML", help="Output directory")
    p_somo.add_argument("--layers", default="1,2,3", help="Comma-separated layer indices (1..3)")

    # CASM
    p_casm = sub.add_parser("casm", help="Download CASM (Zenodo record)")
    p_casm.add_argument("--out", default="data/CASM", help="Output directory")
    p_casm.add_argument("--record-id", type=int, default=7072512, help="Zenodo record id")

    args = parser.parse_args()

    if args.cmd == "era5-land":
        # Default to full available range: 1950..current year, all months
        years = parse_years(args.years) if args.years else list(range(1950, date.today().year + 1))
        months = parse_months(args.months) if args.months else list(range(1, 13))
        download_era5_land_monthly(years, months, Path(args.out))
    elif args.cmd == "era5":
        # Default to full available range: 1940..current year, all months
        years = parse_years(args.years) if args.years else list(range(1940, date.today().year + 1))
        months = parse_months(args.months) if args.months else list(range(1, 13))
        download_era5_monthly(years, months, Path(args.out))
    elif args.cmd == "gldas21":
        bbox = tuple(map(float, args.bbox.split(","))) if args.bbox else None
        start = args.start or "2000-01-01"
        end = args.end or str(date.today())
        download_gldas_21((start, end), Path(args.out), bbox)
    elif args.cmd == "gldas20":
        bbox = tuple(map(float, args.bbox.split(","))) if args.bbox else None
        start = args.start or "1948-01-01"
        end = args.end or "2014-12-31"
        download_gldas_20((start, end), Path(args.out), bbox)
    elif args.cmd == "fldas":
        bbox = tuple(map(float, args.bbox.split(","))) if args.bbox else None
        start = args.start or "1982-01-01"
        end = args.end or str(date.today())
        download_fldas((start, end), Path(args.out), bbox, args.short_name)
    elif args.cmd == "merra2":
        bbox = tuple(map(float, args.bbox.split(","))) if args.bbox else None
        
        if args.monthly_to_yearly:
            # Use the new efficient monthly-to-yearly approach
            start_year = args.start_year or 1980
            end_year = args.end_year or date.today().year
            cleanup_monthly = not args.keep_monthly
            cleanup_daily = not args.keep_daily
            
            print(f"🚀 Using MERRA-2 monthly-to-yearly approach for {start_year}-{end_year}")
            print("💡 This prevents data overflow by processing month by month")
            
            download_merra2_monthly_to_yearly(
                start_year=start_year,
                end_year=end_year,
                output_dir=Path(args.out),
                bbox=bbox,
                version=args.version,
                short_name=args.short_name,
                cleanup_monthly=cleanup_monthly,
                cleanup_daily=cleanup_daily
            )
        else:
            # Legacy approach with warning
            start = args.start or "1980-01-01"
            end = args.end or str(date.today())
            print("⚠️  WARNING: Using legacy MERRA-2 download approach")
            print("💡 RECOMMENDED: Add --monthly-to-yearly flag for efficient processing")
            download_merra2((start, end), Path(args.out), bbox, args.version, args.short_name)
    elif args.cmd == "merra2-monthly":
        years = parse_years(args.years)
        out_dir = Path(args.out)
        if args.mode == "opendap":
            vars_list = None
            if args.variables:
                vars_list = [v.strip() for v in args.variables.split(',') if v.strip()]
            download_merra2_monthly_opendap_to_annual(
                years=years,
                output_dir=out_dir,
                collection=args.collection,
                version=args.version,
                variables=vars_list,
                host=args.host,
            )
        else:
            download_merra2_monthly_s3(
                years=years,
                output_dir=out_dir,
                collection=args.collection,
                version=args.version,
            )
    elif args.cmd == "smap-l3":
        # NSIDC SMAP L3 defaults to SPL3SMP v009
        start = args.start or "2015-04-01"
        end = args.end or str(date.today())
        download_smap_l3((start, end), Path(args.out), None, args.version, args.short_name)
    elif args.cmd == "smap-l4":
        bbox = tuple(map(float, args.bbox.split(","))) if args.bbox else None
        
        if args.monthly_to_yearly:
            # Use the new efficient monthly-to-yearly approach
            start_year = args.start_year or 2015
            end_year = args.end_year or date.today().year
            cleanup_monthly = not args.keep_monthly
            cleanup_daily = not args.keep_daily
            
            print(f"🚀 Using SMAP L4 monthly-to-yearly approach for {start_year}-{end_year}")
            print("💡 This prevents data overflow by processing day by day and aggregating to monthly")
            
            download_smap_l4_monthly_to_yearly(
                start_year=start_year,
                end_year=end_year,
                output_dir=Path(args.out),
                bbox=bbox,
                version=args.version,
                short_name=args.short_name,
                cleanup_monthly=cleanup_monthly,
                cleanup_daily=cleanup_daily
            )
        else:
            # Legacy approach with warning
            start = args.start or "2015-03-31"
            end = args.end or str(date.today())
            print("⚠️  WARNING: Using legacy SMAP L4 download approach")
            print("💡 RECOMMENDED: Add --monthly-to-yearly flag for efficient processing")
            print("⚠️  The dataset can be extremely large (0.6-1.2 TB) without aggregation!")
            download_smap_l4((start, end), Path(args.out), bbox, args.version, args.short_name)
    elif args.cmd == "smap-l4-https":
        start = args.start or "2015-03-31"
        end = args.end or str(date.today())
        download_smap_l4_https((start, end), Path(args.out), args.version)
    elif args.cmd == "smap-l4-gee":
        start = args.start or "2015-03-31"
        end = args.end or str(date.today())
        bands = [b.strip() for b in args.bands.split(",") if b.strip()]
        download_smap_l4_gee_monthly((start, end), Path(args.out), bands)
    elif args.cmd == "cci-sm-monthly":
        # Default years based on actual CEDA archive coverage
        if args.years:
            years = parse_years(args.years)
        else:
            # Default ranges based on version - ESA CCI typically starts from 1991
            if args.version == "v08.1":
                years = list(range(1991, 2020))  # Conservative range for v08.1
            elif args.version == "v07.1":
                years = list(range(1991, 2020))  # v07.1 coverage
            else:
                # Conservative default for unknown versions
                years = list(range(1991, 2010))  # Small test range
        download_cci_soil_moisture_monthly(years, args.product, args.version, Path(args.out), debug=args.debug)
    elif args.cmd == "gleam":
        # Allow overriding env defaults for this process
        if args.host:
            os.environ["GLEAM_SFTP_HOST"] = args.host
        if args.port:
            os.environ["GLEAM_SFTP_PORT"] = str(args.port)
        if args.user:
            os.environ["GLEAM_SFTP_USER"] = args.user
        if args.password:
            os.environ["GLEAM_SFTP_PASS"] = args.password
        vars_list = [v.strip() for v in args.vars.split(",") if v.strip()]
        download_gleam(args.version, vars_list, Path(args.out), args.start_year, args.end_year)
    elif args.cmd == "cpc":
        download_cpc_soilw(Path(args.out))
    elif args.cmd == "somo-ml":
        layers = [int(x) for x in args.layers.split(",") if x.strip()]
        download_somo_ml(Path(args.out), layers)
    elif args.cmd == "casm":
        download_casm(Path(args.out), args.record_id)
    else:
        parser.error("Unknown command")


if __name__ == "__main__":
    main()


