"""Shift 2-D SalishSeaCast NetCDF data files from an 898x398 grid to a 908x398 grid.

Values are shifted +10 grid points along the ``y`` dimension. For each
2-D ``(y, x)`` spatial slice, rows ``0:10`` are filled with the slice's constant
value if the slice is spatially constant, or with ``0`` if it varies spatially.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import xarray as xr


DEFAULT_Y_SHIFT = 10
DEFAULT_SOURCE_NY = 898
DEFAULT_TARGET_NY = 908
DEFAULT_NX = 398


def _is_spatially_constant(arr_2d: np.ndarray) -> tuple[bool, np.generic | float | int]:
    """Return ``(True, constant_value)`` if all values in ``arr_2d`` are identical."""
    if arr_2d.size == 0:
        return True, 0
    first = arr_2d.flat[0]
    if np.all(arr_2d == first):
        return True, first
    return False, 0


def _shift_array_along_y(
    data: np.ndarray,
    dims: tuple[str, ...],
    y_shift: int,
    target_ny: int,
) -> np.ndarray:
    """Shift an array by ``y_shift`` along the ``y`` axis and fill ``0:y_shift``."""
    y_axis = dims.index("y")
    new_shape = list(data.shape)
    new_shape[y_axis] = target_ny
    out = np.empty(new_shape, dtype=data.dtype)

    # Copy original data into [y_shift:] along y_axis.
    dst_slice = [slice(None)] * data.ndim
    dst_slice[y_axis] = slice(y_shift, target_ny)
    out[tuple(dst_slice)] = data

    # Fill [0:y_shift] per non-(y, x) index slice so both 2-D (y, x) and
    # time-varying (time_counter, y, x) arrays are handled uniformly.
    other_axes = [i for i, d in enumerate(dims) if d not in ("y", "x")]
    if not other_axes:
        is_const, const_val = _is_spatially_constant(data)
        fill_val = const_val if is_const else data.dtype.type(0)
        fill_slice = [slice(None)] * data.ndim
        fill_slice[y_axis] = slice(0, y_shift)
        out[tuple(fill_slice)] = fill_val
    else:
        other_shape = tuple(data.shape[i] for i in other_axes)
        for idx in np.ndindex(other_shape):
            sel = [slice(None)] * data.ndim
            for ax, val in zip(other_axes, idx):
                sel[ax] = val
            sub_arr = data[tuple(sel)]
            is_const, const_val = _is_spatially_constant(sub_arr)
            fill_val = const_val if is_const else data.dtype.type(0)
            sel[y_axis] = slice(0, y_shift)
            out[tuple(sel)] = fill_val

    return out


def _clean_encoding(encoding: dict) -> dict:
    """Return a copy of variable encoding safe for writing resized arrays."""
    drop_keys = {"chunksizes", "original_shape", "source"}
    return {k: v for k, v in encoding.items() if k not in drop_keys}


def verify_grid_alignment(
    source_coords_path: Path,
    target_coords_path: Path,
    y_shift: int = DEFAULT_Y_SHIFT,
) -> None:
    """Verify that ``target_coords[y_shift:, :]`` matches ``source_coords``."""
    with (
        xr.open_dataset(source_coords_path, decode_times=False) as src_ds,
        xr.open_dataset(target_coords_path, decode_times=False) as tgt_ds,
    ):
        for coord_name in ("nav_lat", "nav_lon"):
            if coord_name in src_ds and coord_name in tgt_ds:
                src_vals = src_ds[coord_name].values
                tgt_vals = tgt_ds[coord_name].values[y_shift:, :]
                if not np.allclose(src_vals, tgt_vals, atol=1e-6):
                    max_diff = float(np.max(np.abs(src_vals - tgt_vals)))
                    raise ValueError(
                        f"Coordinate mismatch for {coord_name} after y_shift={y_shift}: "
                        f"max_diff={max_diff}"
                    )


def shift_dataset_y(
    ds: xr.Dataset,
    y_shift: int = DEFAULT_Y_SHIFT,
    source_ny: int = DEFAULT_SOURCE_NY,
    target_ny: int = DEFAULT_TARGET_NY,
    expected_nx: int = DEFAULT_NX,
) -> xr.Dataset:
    """Return a new Dataset shifted by ``y_shift`` along ``y`` onto ``target_ny``."""
    if "y" not in ds.sizes:
        raise ValueError("Input dataset does not have a 'y' dimension.")
    if ds.sizes["y"] != source_ny:
        raise ValueError(
            f"Expected 'y' dimension of size {source_ny}, got {ds.sizes['y']}."
        )
    if "x" in ds.sizes and ds.sizes["x"] != expected_nx:
        raise ValueError(
            f"Expected 'x' dimension of size {expected_nx}, got {ds.sizes['x']}."
        )
    if target_ny != source_ny + y_shift:
        raise ValueError(
            f"target_ny ({target_ny}) must equal source_ny ({source_ny}) + y_shift ({y_shift})."
        )

    new_coords: dict[str, xr.DataArray] = {}
    for name, coord in ds.coords.items():
        if name == "y" and coord.dims == ("y",):
            new_y = np.arange(target_ny, dtype=coord.dtype)
            da = xr.DataArray(new_y, dims=("y",), attrs=dict(coord.attrs))
            da.encoding = _clean_encoding(coord.encoding)
            new_coords[name] = da
        elif "y" in coord.dims:
            shifted = _shift_array_along_y(coord.values, coord.dims, y_shift, target_ny)
            da = xr.DataArray(shifted, dims=coord.dims, attrs=dict(coord.attrs))
            da.encoding = _clean_encoding(coord.encoding)
            new_coords[name] = da
        else:
            da = coord.copy(deep=True)
            da.encoding = _clean_encoding(coord.encoding)
            new_coords[name] = da

    new_data_vars: dict[str, xr.DataArray] = {}
    for name, var in ds.data_vars.items():
        if "y" in var.dims:
            shifted = _shift_array_along_y(var.values, var.dims, y_shift, target_ny)
            da = xr.DataArray(shifted, dims=var.dims, attrs=dict(var.attrs))
            da.encoding = _clean_encoding(var.encoding)
            new_data_vars[name] = da
        else:
            da = var.copy(deep=True)
            da.encoding = _clean_encoding(var.encoding)
            new_data_vars[name] = da

    new_attrs = dict(ds.attrs)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    history_note = (
        f"[{timestamp}] Shifted y-grid by +{y_shift} from {source_ny}x{expected_nx} "
        f"to {target_ny}x{expected_nx}."
    )
    existing_history = str(new_attrs.get("history", "")).strip()
    new_attrs["history"] = f"{existing_history}\n{history_note}".strip()

    return xr.Dataset(data_vars=new_data_vars, coords=new_coords, attrs=new_attrs)


def process_file(
    input_path: Path,
    output_path: Path,
    y_shift: int = DEFAULT_Y_SHIFT,
    source_ny: int = DEFAULT_SOURCE_NY,
    target_ny: int = DEFAULT_TARGET_NY,
    expected_nx: int = DEFAULT_NX,
) -> None:
    """Read ``input_path``, shift along ``y``, and write NetCDF to ``output_path``."""
    with xr.open_dataset(input_path) as ds:
        ds_shifted = shift_dataset_y(
            ds,
            y_shift=y_shift,
            source_ny=source_ny,
            target_ny=target_ny,
            expected_nx=expected_nx,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp")
    unlimited_dims = ("time_counter",) if "time_counter" in ds_shifted.sizes else None
    try:
        ds_shifted.to_netcdf(tmp_path, unlimited_dims=unlimited_dims)
        tmp_path.replace(output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Shift 2-D SalishSeaCast NetCDF files by +10 in y from 898x398 to 908x398."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Input NetCDF file(s) to process.",
    )
    output_group = parser.add_mutually_exclusive_group(required=True)
    output_group.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        help="Directory in which to write modified NetCDF files.",
    )
    output_group.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite each input file in place.",
    )
    parser.add_argument(
        "--y-shift",
        type=int,
        default=DEFAULT_Y_SHIFT,
        help=f"Grid points to shift upward in y (default: {DEFAULT_Y_SHIFT}).",
    )
    parser.add_argument(
        "--source-ny",
        type=int,
        default=DEFAULT_SOURCE_NY,
        help=f"Expected input y dimension length (default: {DEFAULT_SOURCE_NY}).",
    )
    parser.add_argument(
        "--target-ny",
        type=int,
        default=DEFAULT_TARGET_NY,
        help=f"Output y dimension length (default: {DEFAULT_TARGET_NY}).",
    )
    parser.add_argument(
        "--source-coords",
        type=Path,
        default=Path("../../../grid/coordinates_seagrid_SalishSea201702.nc"),
        help="Source grid coordinates NetCDF file for optional alignment check.",
    )
    parser.add_argument(
        "--target-coords",
        type=Path,
        default=Path("../../../grid/coordinates_SalishSeaCast_202405.nc"),
        help="Target grid coordinates NetCDF file for optional alignment check.",
    )
    parser.add_argument(
        "--no-verify-coords",
        action="store_true",
        help="Skip verifying coordinate alignment between source and target grid files.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for CLI execution."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.no_verify_coords:
        if args.source_coords.exists() and args.target_coords.exists():
            verify_grid_alignment(
                args.source_coords, args.target_coords, y_shift=args.y_shift
            )

    for input_path in args.inputs:
        if not input_path.is_file():
            raise FileNotFoundError(f"Input file not found: {input_path}")
        output_path = (
            input_path if args.in_place else args.output_dir / input_path.name
        )
        process_file(
            input_path=input_path,
            output_path=output_path,
            y_shift=args.y_shift,
            source_ny=args.source_ny,
            target_ny=args.target_ny,
        )
        print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
