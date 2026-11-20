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
locals().update(np.load(cache))