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
