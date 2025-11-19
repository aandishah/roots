---
layout: default
title: ROOTS Dataset
---

# ROOTS Dataset Overview

<p>
<a href="/roots/web/">Home</a> |
<a href="/roots/web/dataset/">Dataset</a> |
<a href="/roots/web/access/">Access</a> |
<a href="/roots/web/validation/">Validation</a> |
<a href="/roots/web/tutorials/">Tutorials</a> |
<a href="/roots/web/about/">About</a>
</p>
<hr/>



## Spatial and temporal coverage

- **Domain:** Global land (land mask applied consistently across products)  
- **Grid:** 0.5° × 0.5° regular latitude–longitude  
- **Temporal resolution:** Monthly (with derived seasonal/annual fields as needed)  
- **Period:** 19XX–2023 (exact coverage depends on the input products)  

ROOTS provides harmonized soil-moisture fields and standardized anomalies
derived from multiple observational and reanalysis products, intended to be
GDI/GWI-ready.

## Input products (conceptual)

Update this list to match the final ROOTS configuration:

- GLEAM (v3.7a) soil moisture  
- ERA5-Land soil moisture  
- MERRA-2 soil moisture  
- CRU-based PDSI and SPEI (for drought index comparison)  
- Additional products as incorporated in ROOTS v1.x  

## Processed variables (example names)

- `sm_raw_<product>` – harmonized soil moisture for each input product  
- `sm_std_<product>` – standardized anomaly fields  
- `sm_ens_mean` – ensemble mean across selected products  
- `sm_ens_spread` – ensemble spread / uncertainty metric  
- `gdi`, `gwi` – Global Drought / Wetness Index fields (if distributed through ROOTS)  

Use this page to document the exact variable names and units used in the
released dataset.
