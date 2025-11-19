---
layout: default
title: Access
---

# Access & Download

<p>
<a href="/roots/web/">Home</a> |
<a href="/roots/web/dataset/">Dataset</a> |
<a href="/roots/web/access/">Access</a> |
<a href="/roots/web/validation/">Validation</a> |
<a href="/roots/web/tutorials/">Tutorials</a> |
<a href="/roots/web/about/">About</a>
</p>
<hr/>



This page will list the official locations where ROOTS is hosted
(e.g., Zenodo, institutional repository, or other data servers).

## Data locations (placeholders)

- Primary archive (DOI): *to be added*  
- Direct HTTP/OPeNDAP access: *to be added*  
- GitHub releases or ancillary files: *to be added*  

## File naming convention (example)

- `ROOTS_sm_ens_mean_mon_1900-2023.nc`  
- `ROOTS_sm_ens_spread_mon_1900-2023.nc`  
- `ROOTS_sm_std_<product>_mon_1900-2023.nc`  
- `ROOTS_gdi_mon_1900-2023.nc`  
- `ROOTS_gwi_mon_1900-2023.nc`  

## Example: opening ROOTS with xarray

```python
import xarray as xr

# Local file
ds = xr.open_dataset("ROOTS_sm_ens_mean_mon_1900-2023.nc")

print(ds)

# Example: global-mean time series
w_lat = ds['lat']
weights = xr.ufuncs.cos(xr.ufuncs.deg2rad(w_lat))
ts = ds['sm_ens_mean'].weighted(weights).mean(dim=("lat", "lon"))
ts.plot()
```

Update the variable names in the example once the final ROOTS NetCDF structure
is fixed.
