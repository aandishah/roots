---
layout: default
title: ROOTS
---

# ROOTS: Re-gridded Observations Of Terrestrial Soil Moisture
<p>
<a href="{{ site.baseurl }}/">Home</a> |
<a href="{{ site.baseurl }}/dataset/">Dataset</a> |
<a href="{{ site.baseurl }}/validation/">Validation</a> |
<a href="{{ site.baseurl }}/tutorials/">Tutorials</a> |
<a href="{{ site.baseurl }}/about/">About</a>
</p>
<hr/>

---
<p align="center" style="margin: 2rem 0;">
  <img src="{{ site.baseurl }}/assets/img/roots-banner.png" 
       alt="ROOTS header image" 
       style="width: 90%; border-radius: 10px;">
</p>

---


Welcome to ROOTS!  

This project processes 11 different soil moisture datasets from various sources (satellite, reanalysis, land surface models, and machine learning) and combines them into a single, harmonized dataset with consistent spatial and temporal resolution. The pipeline handles different data formats, coordinate systems, and temporal coverage to create a comprehensive global soil moisture dataset spanning 1948-2025.

## Datasets Processed

Below is the current list of all datasets included in ROOTS, along with their type,
coverage, resolution, and processing status.

| Dataset     | Type            | Temporal Coverage | Spatial Resolution | Variables               | Status        |
|-------------|-----------------|-------------------|--------------------|--------------------------|---------------|
| **ERA5**        | Hybrid          | 1980–2025         | 0.5°               | Surface + Rootzone       |   ✓ Processed  |
| **ERA5-Land**   | LSM-Only        | 1950–2025         | 0.5°               | Surface + Rootzone       |   ✓ Processed  |
| **MERRA-2**     | LSM-Only        | 1980–2025         | 0.5°               | Surface + Rootzone       |   ✓ Processed  |
| **CPC**         | LSM-Only        | 1948–2025         | 0.5°               | Bulk (Single Variable)   |   ✓ Processed |
| **SMAP L3**     | Satellite-Only  | 2015–2025         | 0.5°               | Surface + Rootzone       |   ✓ Processed  |
| **ESA CCI**     | Satellite-Only  | 1980–2022         | 0.5°               | Surface + Rootzone       |   ✓ Processed |
| **GLEAM v4**    | Hybrid          | 1980–2024         | 0.5°               | Surface + Rootzone       |   ✓ Processed  |
| **GLDAS v2.0**  | Hybrid          | 1948–2014         | 0.5°               | Surface + Rootzone       |   ✓ Processed |
| **GLDAS v2.1**  | Hybrid          | 2000–2025         | 0.5°               | Surface + Rootzone       |   ✓ Processed |
| **FLDAS**       | Hybrid          | 1982–2025         | 0.5°               | Surface + Rootzone       |   ✓ Processed |
| **SoMo.ML**     | ML-Based        | 2000–2019         | 0.5°               | Surface + Rootzone       |   ✓ Processed |
| **CASM**        | ML-Based        | 2002–2020         | 0.5°               | Surface (Single Variable) |   ✓ Processed |

## How to cite ROOTS

> PAPER EXAMPLE., *et al.* (20XX):  
> *Re-gridded Observations Of Terrestrial Soil Moisture (ROOTS) v1.x.*  
> Zenodo Dataset DOI: `10.5281/zenodo.17468164 `.

More detailed citation information will be added once the dataset and paper are finalized.

---

