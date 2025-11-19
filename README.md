# ROOTS: Re-gridded Observations Of Terrestrial Soil Moisture

A comprehensive Python pipeline for downloading, processing, and combining multiple global soil moisture datasets into a unified, standardized format.

## Overview

This project processes 11 different soil moisture datasets from various sources (satellite, reanalysis, land surface models, and machine learning) and combines them into a single, harmonized dataset with consistent spatial and temporal resolution. The pipeline handles different data formats, coordinate systems, and temporal coverage to create a comprehensive global soil moisture dataset spanning 1948-2025.

## Datasets Processed

| Dataset | Type | Temporal Coverage | Spatial Resolution | Variables | Status |
|---------|------|------------------|-------------------|-----------|--------|
| **ERA5** | Hybrid | 1980-2025 | 0.5° | Surface + Rootzone | ✅ Processed |
| **ERA5-Land** | LSM-Only | 1950-2025 | 0.5° | Surface + Rootzone | ✅ Processed |
| **MERRA-2** | LSM-Only | 1980-2025 | 0.5° | Surface + Rootzone | ✅ Processed |
| **CPC** | LSM-Only | 1948-2025 | 0.5° | Bulk (Single Variable) | ✅ Processed |
| **SMAP L3** | Satellite-Only | 2015-2025 | 0.5° | Surface + Rootzone | ✅ Processed |
| **ESA CCI** | Satellite-Only | 1980-2022 | 0.5° | Surface + Rootzone | ✅ Processed |
| **GLEAM v4** | Hybrid | 1980-2024 | 0.5° | Surface + Rootzone | ✅ Processed |
| **GLDAS v2.0** | Hybrid | 1948-2014 | 0.5° | Surface + Rootzone | ✅ Processed |
| **GLDAS v2.1** | Hybrid | 2000-2025 | 0.5° | Surface + Rootzone | ✅ Processed |
| **FLDAS** | Hybrid | 1982-2025 | 0.5° | Surface + Rootzone | ✅ Processed |
| **SoMo.ML** | ML-Based | 2000-2019 | 0.5° | Surface + Rootzone | ✅ Processed |
| **CASM** | ML-Based | 2002-2020 | 0.5° | Surface (Single Variable) | ✅ Processed |

## Key Features

- **Unified Processing**: All datasets standardized to 0.5° × 0.5° global grid
- **Temporal Harmonization**: Monthly resolution with consistent time coordinates
- **Spatial Interpolation**: Handles different grid resolutions and coordinate systems
- **Quality Control**: Includes data validation and coverage analysis
- **Ensemble Statistics**: Generates ensemble mean, standard deviation, and count
- **Memory Efficient**: Chunked processing for large datasets
- **Reproducible**: Automated download and processing pipeline

## Project Structure

```
roots/
├── README.md                           # This file
├── combine.py                          # Main script to combine all datasets
├── download_datasets.py                # Download scripts for various datasets
├── unified_processor.py                # Main processing pipeline
├── install_requirements.py             # Environment setup
├── modules/                            # Core processing modules
│   ├── soil_moisture_prep.py          # Data preparation functions
│   ├── soil_moisture_chunked.py       # Memory-efficient processing
│   └── batch_regrid_and_cleanup.py    # Regridding functions
├── data/                              # Configuration and metadata
│   ├── datasets.csv                   # Dataset metadata
│   ├── datasets.json                  # Dataset configuration
│   └── auth/                          # Authentication examples
└── output/                            # Processed datasets (excluded from Git)
    ├── COMBINED/
    │   └── combined_soil_moisture.nc  # Final combined dataset
    └── [dataset_name]/                # Individual processed datasets
        └── [dataset]_processed_*.nc
```

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/aandishah/roots.git
   cd roots
   ```

2. **Set up the environment:**
   ```bash
   python install_requirements.py
   ```

3. **Configure authentication:**
   - Copy `data/auth/cdsapirc.example` to `~/.cdsapirc` for ERA5/ERA5-Land access
   - Copy `data/auth/netrc.example` to `~/.netrc` for NASA Earthdata access

## Usage

### 1. Download Datasets

```bash
# Download all datasets
python download_datasets.py

# Download specific datasets
python download_datasets.py --datasets ERA5 MERRA-2 SMAP_L3
```

### 2. Process Individual Datasets

```bash
# Process all datasets
python unified_processor.py

# Process specific datasets
python unified_processor.py --datasets ERA5 CASM SMAP_L3
```

### 3. Combine All Datasets

```bash
# Create the final combined dataset
python combine.py
```

## Data Processing Details

### Spatial Standardization
- **Target Grid**: 0.5° × 0.5° global grid (360 × 720 points)
- **Coordinate System**: Latitude: -89.75° to 89.75°, Longitude: -179.75° to 179.75°
- **Interpolation**: Linear interpolation for grid mismatches (e.g., FLDAS)

### Temporal Standardization
- **Resolution**: Monthly
- **Time Coordinate**: Days since 1900-01-01
- **Alignment**: All datasets aligned to month start

### Variable Standardization
- **Surface Soil Moisture**: 0-10cm depth (varies by dataset)
- **Root Zone Soil Moisture**: 0-100cm depth (varies by dataset)
- **Units**: Volumetric soil moisture (m³/m³)

### Special Handling
- **CASM**: Bilinear interpolation from irregular grid to regular 0.5° grid
- **SMAP L3**: EASE grid to lat/lon conversion with quality filtering
- **FLDAS**: Spatial interpolation to handle different latitude coverage
- **ERA5/ERA5-Land**: Longitude coordinate transformation (0-360° to -180-180°)

## Output Files

### Individual Datasets
Each processed dataset is saved as:
```
output/[dataset_name]/[dataset]_processed_[start_year]-[end_year].nc
```

### Combined Dataset
The final combined dataset includes:
- **Individual Variables**: `[dataset]_surface` and `[dataset]_rootzone`
- **Ensemble Statistics**: `ensemble_mean_surface`, `ensemble_std_surface`, `ensemble_count_surface`
- **Metadata**: Complete dataset information and processing history

## Data Quality

The pipeline includes comprehensive quality control:
- **Coverage Analysis**: Spatial and temporal coverage statistics
- **Data Validation**: Range checks and consistency verification
- **Interpolation Quality**: Validation of spatial interpolation results
- **Temporal Continuity**: Detection of temporal gaps and discontinuities

## Requirements

- Python 3.8+
- xarray
- netCDF4
- h5py
- scipy
- pandas
- numpy
- matplotlib
- cartopy (optional, for plotting)
- earthaccess (for NASA data access)

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this dataset in your research, please cite:

```bibtex
@software{roots_soil_moisture,
  title={ROOTS: Global Soil Moisture Dataset Processing Pipeline},
  author={[Your Name]},
  year={2024},
  url={https://github.com/yourusername/roots}
}
```

## Acknowledgments

This project builds upon data from multiple sources:
- ECMWF (ERA5, ERA5-Land)
- NASA (MERRA-2, GLDAS, FLDAS, SMAP)
- ESA (CCI Soil Moisture)
- GLEAM project
- NOAA (CPC)
- Various research groups (SoMo.ML, CASM)

## Contact

For questions or project collaboration:

- **Aandishah Tehzeeb Samara** — `aandishah.s@columbia.edu`  
- **Stephen Cropped** — `croppers@g.ucla.edu`  