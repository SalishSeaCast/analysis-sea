"""Calculate median votemper from historical SalishSeaCast results."""

from pathlib import Path
import numpy as np
import xarray as xr


def compute_median_votemper(
    results_dir: Path = Path("/home/ubuntu/MEOPAR/Results"),
    excluded_filename: str = "SalishSea_1d_20261111_20261111_grid_T.nc",
    output_path: Path = Path("/home/ubuntu/MEOPAR/Results/median_votemper.nc"),
) -> xr.Dataset:
    """Compute median votemper across all files in results_dir except excluded_filename."""
    all_files = sorted(results_dir.glob("*.nc"))
    files = [f for f in all_files if f.name != excluded_filename]

    if not files:
        raise ValueError(f"No valid files found in {results_dir}")

    print(f"Loading votemper from {len(files)} files...")
    datasets = [xr.open_dataset(f)[["votemper"]] for f in files]
    combined = xr.concat(datasets, dim="time_counter")

    print("Computing median field along time_counter...")
    median_field = combined["votemper"].median(dim="time_counter", keep_attrs=True)

    # Compute domain-wide scalar median across all valid ocean points
    wet_mask = ~np.isnan(median_field.values) & (median_field.values > 0)
    scalar_median = float(np.median(median_field.values[wet_mask]))

    ds_out = xr.Dataset(
        data_vars={
            "votemper": median_field,
            "votemper_scalar_median": xr.DataArray(
                np.float32(scalar_median),
                attrs={
                    "long_name": "Domain median votemper for ocean points",
                    "units": "degree_C",
                },
            ),
        },
        attrs={
            "title": "Median Conservative Temperature (votemper)",
            "description": (
                f"Median votemper calculated across {len(files)} historical files "
                f"in {results_dir} (excluding {excluded_filename})"
            ),
            "source_file_count": len(files),
            "excluded_file": excluded_filename,
            "ocean_median_value_degC": scalar_median,
        },
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing NetCDF to {output_path}...")
    ds_out.to_netcdf(output_path)
    print("Done!")
    return ds_out


def main() -> None:
    results_out = Path("/home/ubuntu/MEOPAR/Results/median_votemper.nc")
    analysis_out = Path("/home/ubuntu/MEOPAR/ANALYSIS/analysis-sea/median_votemper.nc")

    ds = compute_median_votemper(output_path=results_out)

    # Also save a copy in the analysis directory
    print(f"Saving copy to {analysis_out}...")
    ds.to_netcdf(analysis_out)
    print("Complete.")


if __name__ == "__main__":
    main()
