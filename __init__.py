"""
Soil Moisture Processing Modules

This package contains the modular components for soil moisture data processing:
- soil_moisture_prep: Core processing utilities
- soil_moisture_chunked: Memory-efficient large file processing
- batch_regrid_and_cleanup: Batch processing pipeline

For unified access, use the main unified_processor.py script.
"""

# Lazy imports to avoid dependency issues at module load time
def _import_soil_moisture_prep():
    from .soil_moisture_prep import (
        process_root_zone_soil_moisture,
        process_era5_land_soil_moisture,
        process_era5_land_multiyear,
        process_era5_soil_moisture,
        process_era5_multiyear,
        _open_dataset_with_fallback
    )
    return (process_root_zone_soil_moisture, process_era5_land_soil_moisture, 
            process_era5_land_multiyear, process_era5_soil_moisture, 
            process_era5_multiyear, _open_dataset_with_fallback)

def _import_soil_moisture_chunked():
    from .soil_moisture_chunked import (
        process_large_dataset_chunked,
        get_memory_usage_mb,
        estimate_chunk_size
    )
    return process_large_dataset_chunked, get_memory_usage_mb, estimate_chunk_size

def _import_batch_regrid_and_cleanup():
    from .batch_regrid_and_cleanup import (
        _is_large_file,
        LARGE_FILE_THRESHOLD_GB,
        regrid_gldas21,
        regrid_gldas20,
        regrid_fldas,
        regrid_era5_land,
        regrid_era5,
        regrid_cpc,
        regrid_merra2,
        regrid_casm,
        regrid_smap_l3_monthly,
        regrid_smap_l4_monthly,
        regrid_gleam,
        regrid_somo_ml,
        regrid_esa_cci_monthly
    )
    return (_is_large_file, LARGE_FILE_THRESHOLD_GB, regrid_gldas21, 
            regrid_gldas20, regrid_fldas, regrid_era5_land, regrid_era5, 
            regrid_cpc, regrid_merra2, regrid_casm, regrid_smap_l3_monthly, 
            regrid_smap_l4_monthly, regrid_gleam, regrid_somo_ml, regrid_esa_cci_monthly)

__all__ = [
    # Core processing
    'process_root_zone_soil_moisture',
    'process_era5_land_soil_moisture',
    'process_era5_land_multiyear',
    'process_era5_soil_moisture',
    'process_era5_multiyear',
    '_open_dataset_with_fallback',
    
    # Chunked processing
    'process_large_dataset_chunked',
    'get_memory_usage_mb',
    'estimate_chunk_size',
    
    # Batch processing
    '_is_large_file',
    'LARGE_FILE_THRESHOLD_GB',
    'regrid_gldas21',
    'regrid_gldas20',
    'regrid_fldas',
    'regrid_era5_land',
    'regrid_era5',
    'regrid_cpc',
    'regrid_merra2',
    'regrid_casm',
    'regrid_smap_l3_monthly',
    'regrid_smap_l4_monthly',
    'regrid_gleam',
    'regrid_somo_ml',
    'regrid_esa_cci_monthly',
]

__version__ = "2.0.0"
__author__ = "Soil Moisture Processing Team"
