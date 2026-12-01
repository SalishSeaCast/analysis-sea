from datetime import datetime, timezone
import os
from bathy_helpers import *
from bathy_readers import *
from matplotlib import path
import numpy as np
from pyproj import Proj
import rasterio
from rasterio.windows import Window
from scipy import interpolate
import sys
import xarray as xr

"""
Routines to re-grid the bathy datasets on the SalishSea grid
"""


def _save_results_nc(
    cache_nc: str,
    arrays: dict[str, np.ndarray],
    source: str,
    description: str,
) -> str:
    """Save gridded bathymetry arrays to a compressed CF-compliant NetCDF file."""
    data_vars = {}
    for name, arr in arrays.items():
        if name.endswith("count"):
            attrs = {
                "long_name": f"Number of source points per grid cell ({name})",
                "units": "1",
            }
        else:
            attrs = {
                "standard_name": "sea_floor_depth_below_sea_surface",
                "long_name": f"Gridded bathymetry depth ({name})",
                "units": "m",
            }
        data_vars[name] = (("y", "x"), arr, attrs)

    ds = xr.Dataset(
        data_vars=data_vars,
        attrs={
            "title": "Gridded bathymetry intermediate results",
            "source": source,
            "description": description,
            "history": f"{datetime.now(timezone.utc).isoformat()} Created by bathy_prepare.py",
            "Conventions": "CF-1.8",
        },
    )
    encoding = {name: {"zlib": True, "complevel": 4} for name in arrays}
    ds.to_netcdf(cache_nc, encoding=encoding)
    return cache_nc


def prepare_cascadia(cascadiafile,glamt,gphit,glamf,gphif,glamfe,gphife):
    cache_nc = cascadiafile + ".results.nc"
    if os.path.exists(cache_nc):
        print ('Got Cascadia File')
        return cache_nc
    cache_npz = cascadiafile + ".results.npz"
    if os.path.exists(cache_npz):
        with np.load(cache_npz) as data:
            return _save_results_nc(
                cache_nc,
                dict(data),
                cascadiafile,
                "Cascadia bathymetry re-gridded onto the SalishSeaCast grid.",
            )
    # Work with Cascadia data
    x,y,z,p = getcascadia(cascadiafile)

    # Convert NEMO coords to Cascadia projected coordinates
    NY, NX = glamt.shape[0], glamt.shape[1]
    Xt, Yt = p(glamt, gphit)
    Xf, Yf = p(glamf, gphif)
    Xfe, Yfe = p(glamfe, gphife)

    # There are too many points, so we filter based on minimum and maximum x,y
    idx1 = (x >= np.min(Xfe)) & (x <= np.max(Xfe))
    idx2 = (y >= np.min(Yfe)) & (y <= np.max(Yfe))
    x,y = x[idx1], y[idx2]
    z = z[idx2,:]
    z = z[:,idx1]
    X,Y = np.meshgrid(x, y, sparse=False, indexing='xy')
    X,Y,z = X.flatten(), Y.flatten(), z.flatten()

    # Further filter points not within the SalishSea domain
    poly0 = path.Path(makebox(Xfe,Yfe,0,NX,0,NY), closed=True)
    tmp = np.zeros([X.size,2]); tmp[:,0]=X; tmp[:,1]=Y;
    idx = poly0.contains_points(tmp)
    X, Y, z = X[idx], Y[idx], z[idx]

    # Construct new bathy using interpolation
    points = (X,Y)
    xi = (Xt.values.flatten(), Yt.values.flatten())
    casnearest = np.reshape(interpolate.griddata(points, z, xi, method='nearest'), Xt.shape)
    caslinear = np.reshape(interpolate.griddata(points, z, xi, method='linear'), Xt.shape)

    Xo,Yo = X-125,Y-125
    points = (Xo,Yo)
    casnearestjp = np.reshape(interpolate.griddata(points, z, xi, method='nearest'), Xt.shape)

    # Get the bin indices, apply bin methods
    boxi, boxj = getboxij(Xfe,Yfe,X,Y,cache=cascadiafile+".boxij.npz",searchmore=False)
    casmin,casmax,casmean,casmedian,cascount = binstobathy(boxi,boxj,X,Y,z,NX,NY)

    return _save_results_nc(
        cache_nc,
        {
            "casmin": casmin,
            "casmax": casmax,
            "casmean": casmean,
            "casmedian": casmedian,
            "cascount": cascount,
            "casnearest": casnearest,
            "caslinear": caslinear,
            "casnearestjp": casnearestjp,
        },
        cascadiafile,
        "Cascadia bathymetry re-gridded onto the SalishSeaCast grid.",
    )
#1239279 points in 407.3525502681732 s
#hit0 report: 466518/1239279=37.644307698266495%
#hit1 report: 768443/1239279=62.00726390102632%
#hit2 report: 0/1239279=0.0%
#hit3 report: 0/1239279=0.0%
#hit4 report: 0/1239279=0.0%
#no hit report: 4318/1239279=0.3484284007071854%
#points not in domain: 0

def prepare_chs(chsfile,glamt,gphit,glamf,gphif,glamfe,gphife):
    cache_nc = "../../../grid/chsfile.results.nc"
    if os.path.exists(cache_nc):
        print ('got the CHS file')
        return cache_nc
    cache_npz = chsfile + ".results.npz"
    if os.path.exists(cache_npz):
        with np.load(cache_npz) as data:
            return _save_results_nc(
                cache_nc,
                dict(data),
                chsfile,
                "CHS 25m bathymetry re-gridded onto the SalishSeaCast grid.",
            )
    # Work with CHS data
    x,y,z,p=getchs(chsfile)

    # Convert NEMO coords to UTM Zone 10 coordinates
    NY, NX = glamt.shape[0], glamt.shape[1]
    Xt, Yt = p(glamt, gphit)
    Xf, Yf = p(glamf, gphif)
    Xfe, Yfe = p(glamfe, gphife)

    # Get the bin indices, apply bin methods
    boxi, boxj = getboxij(Xfe,Yfe,x,y,cache=chsfile+".boxij.npz",searchmore=True)
    chsmin,chsmax,chsmean,chsmedian,chscount = binstobathy(boxi,boxj,x,y,z,NX,NY)
    return _save_results_nc(
        cache_nc,
        {
            "chsmin": chsmin,
            "chsmax": chsmax,
            "chsmean": chsmean,
            "chsmedian": chsmedian,
            "chscount": chscount,
            "chsnearest": chsnearest,
            "chslinear": chslinear,
        },
        chsfile,
        "CHS 25m bathymetry re-gridded onto the SalishSeaCast grid.",
    )
#13108913 points in 908.1155421733856 s
#hit0 report: 12013979/13108913=91.64740814131576%
#hit1 report: 969689/13108913=7.3971732057417725%
#hit2 report: 12159/13108913=0.09275368598449009%
#hit3 report: 39251/13108913=0.29942223279687646%
#hit4 report: 20135/13108913=0.15359778495745605%
#no hit report: 236/13108913=0.0018003018251780297%
#points not in domain: 53464                    
                    
             
def prepare_chs2(chs2path,glamt,gphit,glamf,gphif,glamfe,gphife):
    cache_nc = chs2path + "results.nc"
    if os.path.exists(cache_nc):
        print ('got ch2 results file')
        return cache_nc
    cache_npz = chs2path + "results.npz"
    if os.path.exists(cache_npz):
        with np.load(cache_npz) as data:
            return _save_results_nc(
                cache_nc,
                dict(data),
                chs2path,
                "CHS2 bathymetry re-gridded onto the SalishSeaCast grid.",
            )
    # Work with CHS2 data
    chs2files=['Area-A_MB-10m_CGVD28.txt','Area-A_SB_CGVD28.txt','Area-B_MB-10m_CGVD28.txt']
    chs2files+=['Area-B_SB_CGVD28.txt','Fraser_NAD83_CGVD28_all.txt','S-of-G_Data_10M_CGVD28.txt']
    x,y,z=np.zeros([0]),np.zeros([0]),np.zeros([0])
    for fn in chs2files:
        xn,yn,zn,p=getchs2(chs2path + fn)
        x=np.append(x,xn)
        y=np.append(y,yn)
        z=np.append(z,zn)

    NY, NX = glamt.shape[0], glamt.shape[1]
    Xt, Yt = glamt, gphit
    Xf, Yf = glamf, gphif
    Xfe, Yfe = glamfe, gphife

    # Construct new bathy using interpolation
    points = (x,y)
    xi = (Xt.values.flatten(), Yt.values.flatten())
    chs2nearest = np.reshape(interpolate.griddata(points, z, xi, method='nearest'), Xt.shape)
    chs2linear = np.reshape(interpolate.griddata(points, z, xi, method='linear'), Xt.shape)

    # Get the bin indices, apply bin methods
    boxi, boxj = getboxij(Xfe,Yfe,x,y,cache=chs2path+"boxij.npz",searchmore=True)
    chs2min,chs2max,chs2mean,chs2median,chs2count = binstobathy(boxi,boxj,x,y,z,NX,NY)
    return _save_results_nc(
        cache_nc,
        {
            "chs2min": chs2min,
            "chs2max": chs2max,
            "chs2mean": chs2mean,
            "chs2median": chs2median,
            "chs2count": chs2count,
            "chs2nearest": chs2nearest,
            "chs2linear": chs2linear,
        },
        chs2path,
        "CHS2 bathymetry re-gridded onto the SalishSeaCast grid.",
    )
#26676210 points in 1197.0264418125153 s
#hit0 report: 25376536/26676210=95.12796607913943%
#hit1 report: 981883/26676210=3.6807440037396617%
#hit2 report: 49917/26676210=0.18712178379162558%
#hit3 report: 91056/26676210=0.341337843719179%
#hit4 report: 2525/26676210=0.009465362583365479%
#no hit report: 2525/26676210=0.009465362583365479%
#points not in domain: 171768
             
def prepare_bc3(bc3file,glamt,gphit,glamf,gphif,glamfe,gphife):
    cache_nc = bc3file + ".results.nc"
    if os.path.exists(cache_nc):
        return cache_nc
    cache_npz = bc3file + ".results.npz"
    if os.path.exists(cache_npz):
        with np.load(cache_npz) as data:
            return _save_results_nc(
                cache_nc,
                dict(data),
                bc3file,
                "British Columbia 3-arcsec bathymetry re-gridded onto the SalishSeaCast grid.",
            )
    # Work with BC3 data
    x,y,z,p = getbc3(bc3file)

    NY, NX = glamt.shape[0], glamt.shape[1]

    # There are too many points, so we filter based on minimum and maximum x,y
    idx1 = (x >= np.min(glamfe)) & (x <= np.max(glamfe))
    idx2 = (y >= np.min(gphife)) & (y <= np.max(gphife))
    x,y = x[idx1], y[idx2]
    z = z[idx2,:]
    z = z[:,idx1]
    X,Y = np.meshgrid(x, y, sparse=False, indexing='xy')
    X,Y,z = X.flatten(), Y.flatten(), z.flatten()

    # Further filter points not within the SalishSea domain
    poly0 = path.Path(makebox(glamfe,gphife,0,NX,0,NY), closed=True)
    tmp = np.zeros([X.size,2]); tmp[:,0]=X; tmp[:,1]=Y;
    idx = poly0.contains_points(tmp)
    X, Y, z = X[idx], Y[idx], z[idx]

    # Construct new bathy using interpolation
    points = (X,Y)
    xi = (glamt.values.flatten(), gphit.values.flatten())
    bc3nearest = np.reshape(interpolate.griddata(points, z, xi, method='nearest'), glamt.shape)
    bc3linear = np.reshape(interpolate.griddata(points, z, xi, method='linear'), glamt.shape)

    # Get the bin indices, apply bin methods
    boxi, boxj = getboxij(glamfe,gphife,X,Y,cache=bc3file+".boxij.npz",searchmore=False)   # takes 15-20 mins
    bc3min,bc3max,bc3mean,bc3median,bc3count = binstobathy(boxi,boxj,X,Y,z,NX,NY)

    return _save_results_nc(
        cache_nc,
        {
            "bc3min": bc3min,
            "bc3max": bc3max,
            "bc3mean": bc3mean,
            "bc3median": bc3median,
            "bc3count": bc3count,
            "bc3nearest": bc3nearest,
            "bc3linear": bc3linear,
        },
        bc3file,
        "British Columbia 3-arcsec bathymetry re-gridded onto the SalishSeaCast grid.",
    )


def _sample_coned_point(
    z: np.ndarray,
    valid: np.ndarray,
    win_transform: rasterio.Affine,
    xt: float,
    yt: float,
) -> tuple[float, float]:
    """Sample nearest and bilinear-interpolated depth at (xt, yt) from a raster window."""
    col_f, row_f = ~win_transform * (xt, yt)
    cf = col_f - 0.5
    rf = row_f - 0.5
    nrows, ncols = z.shape

    nearest = np.nan
    r_near = int(np.rint(rf))
    c_near = int(np.rint(cf))
    if 0 <= r_near < nrows and 0 <= c_near < ncols and valid[r_near, c_near]:
        nearest = float(z[r_near, c_near])

    linear = np.nan
    r0 = int(np.floor(rf))
    c0 = int(np.floor(cf))
    r1, c1 = r0 + 1, c0 + 1
    if 0 <= r0 and r1 < nrows and 0 <= c0 and c1 < ncols:
        if valid[r0, c0] and valid[r0, c1] and valid[r1, c0] and valid[r1, c1]:
            dr = rf - r0
            dc = cf - c0
            linear = float(
                z[r0, c0] * (1.0 - dr) * (1.0 - dc)
                + z[r0, c1] * (1.0 - dr) * dc
                + z[r1, c0] * dr * (1.0 - dc)
                + z[r1, c1] * dr * dc
            )

    return nearest, linear


def prepare_coned(
    conedfile: str,
    glamt: xr.DataArray,
    gphit: xr.DataArray,
    glamf: xr.DataArray,
    gphif: xr.DataArray,
    glamfe: np.ndarray,
    gphife: np.ndarray,
    block_size: int = 20,
) -> str:
    """Re-grid Puget Sound CoNED 1m GeoTIFF bathymetry onto the SalishSeaCast grid."""
    cache_nc = conedfile + ".results.nc"
    if os.path.exists(cache_nc):
        print("got CoNED results file")
        return cache_nc

    NY, NX = glamt.shape[0], glamt.shape[1]
    conedmin = np.zeros((NY, NX), dtype=np.float64)
    conedmax = np.zeros((NY, NX), dtype=np.float64)
    conedmean = np.zeros((NY, NX), dtype=np.float64)
    conedmedian = np.zeros((NY, NX), dtype=np.float64)
    conedcount = np.zeros((NY, NX), dtype=np.int32)
    conednearest = np.full((NY, NX), np.nan, dtype=np.float64)
    conedlinear = np.full((NY, NX), np.nan, dtype=np.float64)

    with rasterio.open(conedfile) as src:
        # CoNED uses UTM Zone 10N (NAD83 2011), same UTM Zone 10 projection as CHS
        p = Proj(src.crs) if src.crs is not None else Proj("+proj=utm +zone=10 +north")
        Xt, Yt = p(glamt.values, gphit.values)
        Xfe, Yfe = p(glamfe, gphife)
        nodata = src.nodata

        for j0 in range(0, NY, block_size):
            j1 = min(NY, j0 + block_size)
            for i0 in range(0, NX, block_size):
                i1 = min(NX, i0 + block_size)

                bx_min = float(np.min(Xfe[j0 : j1 + 1, i0 : i1 + 1]))
                bx_max = float(np.max(Xfe[j0 : j1 + 1, i0 : i1 + 1]))
                by_min = float(np.min(Yfe[j0 : j1 + 1, i0 : i1 + 1]))
                by_max = float(np.max(Yfe[j0 : j1 + 1, i0 : i1 + 1]))

                ix_min = max(bx_min, src.bounds.left)
                ix_max = min(bx_max, src.bounds.right)
                iy_min = max(by_min, src.bounds.bottom)
                iy_max = min(by_max, src.bounds.top)
                if ix_min >= ix_max or iy_min >= iy_max:
                    continue

                win = rasterio.windows.from_bounds(
                    ix_min, iy_min, ix_max, iy_max, transform=src.transform
                )
                col_off = max(0, int(np.floor(win.col_off)) - 1)
                row_off = max(0, int(np.floor(win.row_off)) - 1)
                col_end = min(src.width, int(np.ceil(win.col_off + win.width)) + 1)
                row_end = min(src.height, int(np.ceil(win.row_off + win.height)) + 1)
                ncols = col_end - col_off
                nrows = row_end - row_off
                if ncols <= 0 or nrows <= 0:
                    continue

                read_win = Window(col_off, row_off, ncols, nrows)
                win_transform = src.window_transform(read_win)
                data = src.read(1, window=read_win).astype(np.float32)

                valid = np.isfinite(data) & (data > -1e30)
                if nodata is not None:
                    valid &= data != nodata
                if not np.any(valid):
                    continue

                # CoNED stores elevation (positive up); convert to depth (positive down)
                z_grid = -data.astype(np.float64)

                vr, vc = np.nonzero(valid)
                X, Y = win_transform * (vc + 0.5, vr + 0.5)
                X = np.asarray(X, dtype=np.float64)
                Y = np.asarray(Y, dtype=np.float64)
                z_valid = z_grid[vr, vc]

                for j in range(j0, j1):
                    for i in range(i0, i1):
                        conednearest[j, i], conedlinear[j, i] = _sample_coned_point(
                            z_grid, valid, win_transform, Xt[j, i], Yt[j, i]
                        )

                        cx_min = float(np.min(Xfe[j : j + 2, i : i + 2]))
                        cx_max = float(np.max(Xfe[j : j + 2, i : i + 2]))
                        cy_min = float(np.min(Yfe[j : j + 2, i : i + 2]))
                        cy_max = float(np.max(Yfe[j : j + 2, i : i + 2]))
                        in_box = (
                            (X >= cx_min)
                            & (X <= cx_max)
                            & (Y >= cy_min)
                            & (Y <= cy_max)
                        )
                        if not np.any(in_box):
                            continue

                        pts = np.column_stack((X[in_box], Y[in_box]))
                        poly = path.Path(
                            makebox(Xfe, Yfe, i, i + 1, j, j + 1), closed=True
                        )
                        inside = poly.contains_points(pts)
                        if not np.any(inside):
                            continue

                        d1 = z_valid[in_box][inside]
                        nnz = np.count_nonzero(d1)
                        nz = len(d1) - nnz
                        if nnz > nz:
                            d = d1[np.nonzero(d1)]
                            conedmin[j, i] = np.min(d)
                            conedmax[j, i] = np.max(d)
                            conedmean[j, i] = np.mean(d)
                            conedmedian[j, i] = np.median(d)
                            conedcount[j, i] = nnz

    return _save_results_nc(
        cache_nc,
        {
            "conedmin": conedmin,
            "conedmax": conedmax,
            "conedmean": conedmean,
            "conedmedian": conedmedian,
            "conedcount": conedcount,
            "conednearest": conednearest,
            "conedlinear": conedlinear,
        },
        conedfile,
        "Puget Sound CoNED 1m topobathymetric DEM re-gridded onto the SalishSeaCast grid.",
    )
#10309989 points in 1063.4851875305176 s
#hit0 report: 8509929/10309989=82.54062152733626%
#hit1 report: 1790466/10309989=17.366323087250628%
#hit2 report: 0/10309989=0.0%
#hit3 report: 0/10309989=0.0%
#hit4 report: 0/10309989=0.0%
#no hit report: 9594/10309989=0.09305538541311732%
#points not in domain: 0
    
    
    
    
## Feb 14 rerun with coordinates4
#cascadiafile = '/home/mdunphy/MEOPAR/Bathy/Cascadia/cascadia.bil'
#cache=prepare_cascadia(cascadiafile,glamt,gphit,glamf,gphif,glamfe,gphife)
#locals().update(np.load(cache))
#
#1239279 points in 406.56440019607544 s
#hit0 report: 466528/1239279=37.64511461906479%
#hit1 report: 768433/1239279=62.00645698022802%
#hit2 report: 0/1239279=0.0%
#hit3 report: 0/1239279=0.0%
#hit4 report: 0/1239279=0.0%
#no hit report: 4318/1239279=0.3484284007071854%
#points not in domain: 0
#
#chsfile = '/home/mdunphy/MEOPAR/Bathy/CHS/Salish Sea 25m Grid.txt'
#cache=prepare_chs(chsfile,glamt,gphit,glamf,gphif,glamfe,gphife)
#locals().update(np.load(cache))
#
#13108913 points in 834.6945581436157 s
#hit0 report: 12013971/13108913=91.64734711413524%
#hit1 report: 969681/13108913=7.397112178561258%
#hit2 report: 12161/13108913=0.09276894277961872%
#hit3 report: 39265/13108913=0.29952903036277684%
#hit4 report: 20135/13108913=0.15359778495745605%
#no hit report: 236/13108913=0.0018003018251780297%
#points not in domain: 53464
#
#chs2path='/home/mdunphy/MEOPAR/Bathy/Data_From_Mitchell_CHS/'
#cache=prepare_chs2(chs2path,glamt,gphit,glamf,gphif,glamfe,gphife)
#locals().update(np.load(cache))
#
#26676210 points in 1270.055364370346 s
#hit0 report: 25370822/26676210=95.10654624476265%
#hit1 report: 988041/26676210=3.703828242467727%
#hit2 report: 49749/26676210=0.1864920091722175%
#hit3 report: 90778/26676210=0.3402957166703966%
#hit4 report: 2527/26676210=0.009472859900263194%
#no hit report: 2525/26676210=0.009465362583365479%
#points not in domain: 171768
#
#bc3file = '/home/mdunphy/MEOPAR/Bathy/BC3/british_columbia_3sec.asc'
#cache=prepare_bc3(bc3file,glamt,gphit,glamf,gphif,glamfe,gphife)
#locals().update(np.load(cache))
#
#10309989 points in 1094.212818622589 s
#hit0 report: 8509821/10309989=82.5395739995455%
#hit1 report: 1790574/10309989=17.367370615041395%
#hit2 report: 0/10309989=0.0%
#hit3 report: 0/10309989=0.0%
#hit4 report: 0/10309989=0.0%
#no hit report: 9594/10309989=0.09305538541311732%
#points not in domain: 0
