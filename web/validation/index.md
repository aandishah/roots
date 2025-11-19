---
layout: default
title: Validation
---

# Validation & Limitations

<p>
<a href="/roots/web/">Home</a> |
<a href="/roots/web/dataset/">Dataset</a> |
<a href="/roots/web/access/">Access</a> |
<a href="/roots/web/validation/">Validation</a> |
<a href="/roots/web/tutorials/">Tutorials</a> |
<a href="/roots/web/about/">About</a>
</p>
<hr/>



ROOTS is evaluated against in-situ soil-moisture observations and other
independent benchmarks to assess its performance and limitations.

## In-situ validation (e.g., ISMN)

Typical steps:

1. Match ROOTS grid cells to station locations.  
2. Harmonize depths (e.g., 0–10 cm or root-zone).  
3. Compute metrics such as correlation, RMSE, and bias for each product and the ensemble.  
4. Aggregate metrics by region, climate zone, or depth.

You can insert validation maps or figures here once they are ready
(e.g., PNGs in `/web/assets/`):

```html
<!-- Example placeholder for a figure -->
<!-- <img src="/web/assets/validation_map_r.png" alt="ROOTS vs ISMN correlation" width="70%"> -->
```

## Internal consistency checks

- Compare ROOTS ensemble to each individual product.  
- Inspect variance and trend patterns across the 20th and 21st centuries.  
- Check sensitivity to baseline choices used for standardization.  

## Known limitations

Document key caveats here, such as:

- Sparse observational constraints in some regions.  
- Strong reliance on reanalyses in data-poor areas.  
- Differences in vertical soil layers and model parameterizations.  
- Uncertainties in absolute soil moisture values at local scales.

ROOTS is best suited for large-scale patterns, anomalies, and
comparative analyses, rather than precise point-scale soil-moisture values.
