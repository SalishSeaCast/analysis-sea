import argparse
from datetime import datetime, timezone

import numpy as np
import scipy.io as sio
import xarray as xr

import bathy_helpers as bhelp
import bathy_prepare as bprep

# Original SalishSea grid
with xr.open_dataset('../../../grid/coordinates_SalishSeaCast_202405.nc') as cnc:
    glamf = cnc['glamf'][0,...]; gphif = cnc['gphif'][0,...]
    glamt = cnc['glamt'][0,...]; gphit = cnc['gphit'][0,...]
NY, NX = glamt.shape[0], glamt.shape[1]
glamfe, gphife = bhelp.expandf(glamf, gphif)

# Coastline files
mfile = sio.loadmat('../../../grid/PNW.mat')
ncst = mfile['ncst']
mfile = sio.loadmat('../../../grid/PNWrivers.mat')
ncstr = mfile['ncst']

cascadiafile = '../../../grid/cascadia.bil'
cache = bprep.prepare_cascadia(cascadiafile, glamt, gphit, glamf, gphif, glamfe, gphife)
with xr.open_dataset(cache) as ds:
    casmin = ds['casmin'].values
    casmax = ds['casmax'].values
    casmean = ds['casmean'].values
    casmedian = ds['casmedian'].values
    cascount = ds['cascount'].values
    casnearest = ds['casnearest'].values
    caslinear = ds['caslinear'].values
    casnearestjp = ds['casnearestjp'].values

chsfile = '../../../grid/Salish Sea 25m Grid.txt'
cache = bprep.prepare_chs(chsfile,glamt,gphit,glamf,gphif,glamfe,gphife)
with xr.open_dataset(cache) as ds:
    chsmin = ds['chsmin'].values
    chsmax = ds['chsmax'].values
    chsmean = ds['chsmean'].values
    chsmedian = ds['chsmedian'].values
    chscount = ds['chscount'].values
    chsnearest = ds['chsnearest'].values
    chslinear = ds['chslinear'].values

chs2path='../../../grid/'
cache=bprep.prepare_chs2(chs2path,glamt,gphit,glamf,gphif,glamfe,gphife)
with xr.open_dataset(cache) as ds:
    chs2min = ds['chs2min'].values
    chs2max = ds['chs2max'].values
    chs2mean = ds['chs2mean'].values
    chs2median = ds['chs2median'].values
    chs2count = ds['chs2count'].values
    chs2nearest = ds['chs2nearest'].values
    chs2linear = ds['chs2linear'].values

conedfile = '../../../grid/Puget_Sound_CoNED_Topobathy_DEM_1m.tif'
cache = bprep.prepare_coned(conedfile, glamt, gphit, glamf, gphif, glamfe, gphife)
with xr.open_dataset(cache) as ds:
    conedmin = ds['conedmin'].values
    conedmax = ds['conedmax'].values
    conedmean = ds['conedmean'].values
    conedmedian = ds['conedmedian'].values
    conedcount = ds['conedcount'].values
    conednearest = ds['conednearest'].values
    conedlinear = ds['conedlinear'].values

bc3file = '../../../grid/british_columbia_3sec.asc'
cache = bprep.prepare_bc3(bc3file, glamt, gphit, glamf, gphif, glamfe, gphife)
with xr.open_dataset(cache) as ds:
    bc3min = ds['bc3min'].values
    bc3max = ds['bc3max'].values
    bc3mean = ds['bc3mean'].values
    bc3median = ds['bc3median'].values
    bc3count = ds['bc3count'].values
    bc3nearest = ds['bc3nearest'].values
    bc3linear = ds['bc3linear'].values

# Synthesize a new bathy by a weighted sum (Cascadia, BC3 and new CHS)
md0 = bhelp.bathyblend(casmean, bc3median, chs2median, conedmedian, 1, 5, 10, 10)

# for pieces of the Fraser River, take chs2max to maintain river max depth
imin, imax = 410-5+10, 470+2+10  # add 10 for the new coordinates
jmin, jmax = 280, 398
for i in range(imin, imax):
    for j in range(jmin, jmax):
        if not (j > jmin+46 and i > imin+50) and not (j > jmin+100 and i > imin+40):
            if md0[i, j] < 25 and md0[i, j] < chs2mean[i, j]:
                if chs2max[i, j] - md0[i, j] < 10:
                    md0[i, j] = 0.8 * chs2max[i, j] + 0.2 * chs2mean[i, j]
                else:
                    factor = 0.8* np.exp(-((chs2max[i, j] - md0[i, j])/10. - 1.))
                    md0[i, j] = factor * chs2max[i, j] + (1-factor) * chs2mean[i, j]

parser = argparse.ArgumentParser(description="Generate SalishSeaCast 2027 bathymetry.")
parser.add_argument(
    "isobath_of_coast",
    nargs="?",
    type=float,
    default=2.0,
    help="Coastline isobath threshold in metres (default: 2.0)",
)
args = parser.parse_args()

# Clip depth of water points to [4,428]
isobath_of_coast: float = args.isobath_of_coast
md1 = np.copy(md0)
md1[(md1 > isobath_of_coast) & (md1 < 4)] = 4
md1[(md1 > 0) & (md1 < isobath_of_coast)] = 0
md1[md1 > 428] = 428

# Truncate Vancouver Harbour
zeroA = [(338, 450+10), (339,450+10), (343,456+10), (344,456+10), (344,457+10), (344,458+10)]

# Truncate Fraser river at south
i0, i1 = 378, 396
j0 = 413+10
zeroB = [(i, j0) for i in range(i0, i1)]

# Truncate Fraser river north extension at west
i0 = 395
j0, j1 = 414+10, 500+10
zeroC = [(i0, j) for j in range(j0, j1)]

# Truncate Fraser river north extension at east
i0 = 393
j0, j1 = 416+10, 500+10
zeroD = [(i0, j) for j in range(j0, j1)]

# Set those points to zero depth (the lake filler will remove the excised parts)
for i, j in zeroA+zeroB+zeroC+zeroD:
    md1[j,i]=0

# Extend fraser river north
i0 = 394
j0, j1 = 414+10, 500+10
for j in range(j0, j1+1):
    md1[j,i0]=10           # 10m depth for now
    
# Fill in lakes
mdL = bhelp.lakefill( md1 )

# Write bathymetry to NetCDF with CF-compliant metadata
outfile = f"../../../grid/bathy_meter_SalishSeaCast_2027_i{isobath_of_coast}.nc"
ds_out = xr.Dataset(
    data_vars={
        "Bathymetry": (
            ("y", "x"),
            np.asarray(mdL, dtype=np.float64),
            {
                "standard_name": "sea_floor_depth_below_mean_sea_level",
                "long_name": "Sea floor depth",
                "units": "m",
                "positive": "down",
            },
        ),
    },
    coords={
        "nav_lon": (
            ("y", "x"),
            np.asarray(glamt.values, dtype=np.float32),
            {
                "standard_name": "longitude",
                "long_name": "Longitude",
                "units": "degrees_east",
            },
        ),
        "nav_lat": (
            ("y", "x"),
            np.asarray(gphit.values, dtype=np.float32),
            {
                "standard_name": "latitude",
                "long_name": "Latitude",
                "units": "degrees_north",
            },
        ),
    },
    attrs={
        "Conventions": "CF-1.8",
        "title": "SalishSeaCast 2027 Bathymetry",
        "institution": "UBC EOAS / SalishSeaCast (MOAD)",
        "creator_name": "Susan Allen",
        "creator_email": "sallen@eoas.ubc.ca",
        "acknowledgement": (
            "Based on a script written by M. Dunphy; "
            "code modified with the help of Gemini 4 Hydrogen medium"
        ),
        "source": (
            "coordinates_SalishSeaCast_202405.nc, cascadia.bil, "
            "Salish Sea 25m Grid.txt, CHS2, "
            "Puget_Sound_CoNED_Topobathy_DEM_1m.tif, british_columbia_3sec.asc"
        ),
        "history": f"{datetime.now(timezone.utc).isoformat()}: Created by bathymetry-2027.py",
        "comment": (
            f"isobath at coast is {isobath_of_coast} m. "
            "Blended bathymetry clipped to [4, 428] m, Vancouver Harbour / Fraser River edits, and lake-filled."
        ),
    },
)
encoding = {
    "Bathymetry": {"zlib": True, "complevel": 4, "_FillValue": 0.0},
    "nav_lon": {"zlib": True, "complevel": 4},
    "nav_lat": {"zlib": True, "complevel": 4},
}
ds_out.to_netcdf(outfile, encoding=encoding)

