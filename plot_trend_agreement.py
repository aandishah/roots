"""
Regenerate the Trend Agreement figure for ROOTS.

Computes the linear trend in seasonal surface soil moisture (2000-2019)
for each dataset, then sums the sign of the trend across datasets.
Agreement of +N means N datasets show wetting; -N means drying.

Layout: 5 rows (Annual, DJF, MAM, JJA, SON) x 2 columns (full agreement, masked |agreement| <= 3).
"""

import numpy as np
import xarray as xr
from scipy import stats
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import warnings

warnings.filterwarnings("ignore")

# 8 datasets with surface_soil_moisture covering 2000-2019
DATASETS = {
    "ERA5":      "output/ERA5/era5_processed_1980-2026.nc",
    "ERA5-Land": "output/ERA5-Land/era5-land_processed_1950-2026.nc",
    "MERRA-2":   "output/MERRA-2/merra2_processed_1980-2026.nc",
    "ESA_CCI":   "output/ESA_CCI/esa-cci_processed_1980-2023.nc",
    "GLEAM":     "output/GLEAM/gleam_processed_1980-2024.nc",
    "GLDAS-2.1": "output/GLDAS-2.1/gldas-2v1_processed_2000_2025.nc",
    "FLDAS":     "output/FLDAS/fldas_processed_1982-2026.nc",
    "SoMo_ML":   "output/SoMo_ML/somo_ml_processed_2000-2019.nc",
}

SEASONS = {
    "Annual": list(range(1, 13)),
    "DJF": [12, 1, 2],
    "MAM": [3, 4, 5],
    "JJA": [6, 7, 8],
    "SON": [9, 10, 11],
}

# Target grid matches the processed data (already land-masked and clipped to 60S-60N)
TARGET_LAT = np.arange(-59.75, 60, 0.5)
TARGET_LON = np.arange(-179.75, 180, 0.5)


def compute_seasonal_trend_sign(filepath, months, var="surface_soil_moisture"):
    """Compute sign of linear trend in seasonal-mean surface soil moisture, 2000-2019."""
    ds = xr.open_dataset(filepath)
    da = ds[var]

    # Select season months within 2000-2019
    seasonal = da.sel(time=da.time.dt.month.isin(months))
    seasonal = seasonal.sel(time=slice("2000-01-01", "2019-12-31"))

    # For DJF, assign Dec to the following year's season so groupby works correctly
    if 12 in months:
        adjusted_year = seasonal.time.dt.year.values.copy()
        month_vals = seasonal.time.dt.month.values
        adjusted_year[month_vals == 12] += 1
        seasonal = seasonal.assign_coords(season_year=("time", adjusted_year))
        seasonal = seasonal.where(
            (seasonal.season_year >= 2001) & (seasonal.season_year <= 2019), drop=True
        )
        seasonal_annual = seasonal.groupby("season_year").mean("time")
        seasonal_annual = seasonal_annual.rename({"season_year": "year"})
    else:
        seasonal_annual = seasonal.groupby("time.year").mean("time")

    years = seasonal_annual.year.values.astype(float)

    # Align to common grid (handles minor lat/lon differences between datasets)
    seasonal_annual = seasonal_annual.interp(
        lat=TARGET_LAT, lon=TARGET_LON, method="nearest"
    )

    data = seasonal_annual.values  # (year, lat, lon)
    nlat, nlon = data.shape[1], data.shape[2]
    trend_sign = np.full((nlat, nlon), np.nan)

    for i in range(nlat):
        for j in range(nlon):
            vals = data[:, i, j]
            valid = ~np.isnan(vals)
            if valid.sum() >= 10:
                slope, _, _, _, _ = stats.linregress(years[valid], vals[valid])
                trend_sign[i, j] = np.sign(slope)

    ds.close()
    return trend_sign


def compute_agreement(months):
    """Compute trend agreement across all datasets for a given season."""
    agreement = np.zeros((len(TARGET_LAT), len(TARGET_LON)))
    count = np.zeros_like(agreement)

    for name, path in DATASETS.items():
        sign = compute_seasonal_trend_sign(path, months)
        valid = ~np.isnan(sign)
        agreement[valid] += sign[valid]
        count[valid] += 1

    return np.where(count > 0, agreement, np.nan)


def main():
    # Pre-compute agreement for all seasons
    season_data = {}
    for season_name, months in SEASONS.items():
        print(f"Computing {season_name}...")
        season_data[season_name] = compute_agreement(months)

    # --- Plot: 5 rows x 2 cols ---
    fig, axes = plt.subplots(
        5, 2,
        figsize=(14, 22),
        subplot_kw={"projection": ccrs.PlateCarree()},
    )

    cmap = plt.cm.BrBG

    for row, (season_name, agreement) in enumerate(season_data.items()):
        # Left column: full agreement
        ax_full = axes[row, 0]
        mesh = ax_full.pcolormesh(
            TARGET_LON, TARGET_LAT, agreement,
            cmap=cmap, vmin=-8, vmax=8,
            transform=ccrs.PlateCarree(), shading="auto",
        )
        ax_full.add_feature(cfeature.COASTLINE, linewidth=0.5)
        ax_full.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=":")
        ax_full.set_extent([-180, 180, -60, 60], crs=ccrs.PlateCarree())
        gl = ax_full.gridlines(draw_labels=True, linewidth=0.3, color="gray", alpha=0.5)
        gl.top_labels = False
        gl.right_labels = False
        if row < 4:
            gl.bottom_labels = False
        ax_full.set_title(f"Trend Agreement — {season_name}", fontsize=12, fontweight="bold")

        # Right column: masked where |agreement| > 3
        ax_masked = axes[row, 1]
        masked = agreement.copy()
        masked[np.abs(masked) > 3] = np.nan
        mesh2 = ax_masked.pcolormesh(
            TARGET_LON, TARGET_LAT, masked,
            cmap=cmap, vmin=-8, vmax=8,
            transform=ccrs.PlateCarree(), shading="auto",
        )
        ax_masked.add_feature(cfeature.COASTLINE, linewidth=0.5)
        ax_masked.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=":")
        ax_masked.set_extent([-180, 180, -60, 60], crs=ccrs.PlateCarree())
        gl2 = ax_masked.gridlines(draw_labels=True, linewidth=0.3, color="gray", alpha=0.5)
        gl2.top_labels = False
        gl2.right_labels = False
        if row < 4:
            gl2.bottom_labels = False
        ax_masked.set_title(
            f"Low Agreement (|n| ≤ 3) — {season_name}", fontsize=12, fontweight="bold"
        )

    # Shared colorbar at bottom
    fig.subplots_adjust(bottom=0.06, hspace=0.22, wspace=0.08)
    cbar_ax = fig.add_axes([0.25, 0.02, 0.5, 0.015])
    cbar = fig.colorbar(
        mesh, cax=cbar_ax, orientation="horizontal",
        ticks=np.arange(-8, 9, 1), extend="neither",
    )
    cbar.set_label("Agreement", fontsize=12)

    fig.suptitle(
        "Trend Agreement — 2000-2019",
        fontsize=16, fontweight="bold", y=0.98,
    )

    plt.savefig("trend_agreement.png", dpi=200, bbox_inches="tight")
    print("Saved trend_agreement.png")
    plt.close()


if __name__ == "__main__":
    main()
