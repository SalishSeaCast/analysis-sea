# AGENTS.md - analysis-sea

Guidance and instructions for AI coding assistants working in the `analysis-sea` repository.

---

## 1. Project Overview

`analysis-sea` is an analysis repository within the **SalishSeaCast** project (MOAD group, University of British Columbia / MEOPAR). It contains Python scripts, workflows, and analyses for processing numerical ocean model outputs from the Salish Sea NEMO configuration.

- **Primary Repository**: `SalishSeaCast/analysis-sea`
- **Working Directory**: `/home/ubuntu/MEOPAR/ANALYSIS/analysis-sea`
- **Associated Results Directory**: `/home/ubuntu/MEOPAR/Results`
- **Grid & Bathymetry Directory**: `/home/ubuntu/MEOPAR/grid`

---

## 2. Environment & Dependency Management

This project uses **[Pixi](https://pixi.sh/)** with the `conda-forge` channel for deterministic environment management.

### Commands
- Run a Python script inside the managed environment:
  ```bash
  pixi run python <script_name>.py
  ```
- Add a new dependency:
  ```bash
  pixi add <package_name>
  ```
- Launch an interactive subshell:
  ```bash
  pixi shell
  ```

### Core Dependencies
- Python: `3.14.*`
- `xarray`: Multidimensional array and dataset operations
- `numpy`: Numerical calculations
- `netcdf4`: NetCDF I/O backend for xarray
- `matplotlib`: Plotting and visualization

> [!IMPORTANT]
> Never install packages using bare `pip install` into the system Python. Always use `pixi add` or run commands within `pixi run`.

### Git Commits
* GitHub CLI: The GitHub CLI (gh) tool is included in the default environment for use by agents.

* Only commit when explicitly asked by the  do not commit automatically.
* Commit message format:
   - Start with a short imperative 50 characters, no period).
   - Leave a blank line.
   - Follow with a detailed explanation of 3 sentences maximum.
   - Avoid overly verbose descriptions or unnecessary details.
---

## 3. Data & Model Output Conventions

### NEMO Output Files (`~/MEOPAR/Results/`)
- Daily average physics tracer outputs follow the naming convention:
  `SalishSea_1d_YYYYMMDD_YYYYMMDD_grid_T.nc`
- Standard SalishSea model grid dimensions:
  - `time_counter`: 1 (time interval center, UTC)
  - `deptht`: 40 vertical levels (0.5 m down to ~441.5 m)
  - `y`: 898 (grid indices along model y-axis)
  - `x`: 398 (grid indices along model x-axis)

### Key Model Variables
- `votemper`: Conservative Temperature (`degree_C`)
- `vosaline`: Reference Salinity (`g/kg`)
- `sossheig`: Sea Surface Height (`m`)
- `e3t`: Vertical scale factor (cell thickness, `m`)

### Land Masking & Mesh Mask (`~/MEOPAR/grid/mesh_mask202108.nc`)
- The authoritative way to identify wet ocean cells is using the model mesh mask file:
  `/home/ubuntu/MEOPAR/grid/mesh_mask202108.nc`
- The `tmask` variable in the mesh mask file has dimensions `(t: 1, z: 40, y: 898, x: 398)`.
- Index `tmask[0]` has shape `(40, 898, 398)` corresponding to the model depth and horizontal grid points:
  - `tmask[0] == 1`: Water / wet ocean cell
  - `tmask[0] == 0`: Land / dry cell
- When calculating domain-wide ocean statistics (e.g., mean, median) or masking tracer variables (like `votemper` or `vosaline`):
  ```python
  import xarray as xr

  with xr.open_dataset("/home/ubuntu/MEOPAR/grid/mesh_mask202108.nc") as mesh:
      tmask = mesh["tmask"][0].values == 1

  # Extract values only at wet cells:
  ocean_values = data[tmask]
  ```

---

## 4. Coding & Architecture Standards

1. **Python Standards**:
   - Target Python 3.14+.
   - Include type annotations on all function and method signatures.
   - Maintain standard entry points (`def main() -> None:` with `if __name__ == "__main__":`).
2. **I/O Efficiency**:
   - Load only the required variables from NetCDF files (e.g., `xr.open_dataset(f)[["votemper"]]`).
   - When aggregating across multiple files, concatenate along `time_counter` or preallocate memory arrays to keep memory usage bounded.
3. **Reproducibility & Metadata**:
   - NetCDF files produced by analysis scripts must preserve CF-compliant metadata (`standard_name`, `units`, `long_name`) and record provenance (source files, dates, description) in dataset attributes.
