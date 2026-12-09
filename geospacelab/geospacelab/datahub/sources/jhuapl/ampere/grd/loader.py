# Licensed under the BSD 3-Clause License
# Copyright (C) 2021 GeospaceLAB (geospacelab)
# Author: Lei Cai, Space Physics and Astronomy, University of Oulu

from importlib_metadata import metadata
import netCDF4
import datetime
import tarfile
import zipfile
import re

import numpy as np
import geospacelab.toolbox.utilities.pydatetime as dttool

variable_name_dict = {
    # 'DATETIME_0': 'start_time',     # Segment start time in fractional hours of day.
    # 'DATETIME': 'time',             # Time of the grid in fractional hours of day.
    # 'GRID_MLAT': 'cLat_deg',         # Co-latitude in AACGM coordinates in degrees.
    'GRID_MLT': 'mlt_hr',           # AACGM Magnetic Local Time (MLT) in hours.
    'GRID_j_R': 'j_R',             # Radial current density in microampere per square meter. Positive upward (radially outward).
    'GRID_j_FA': 'j_par',         # Field-aligned current density derived from j_R and magnetic inclination (Br/|B|) in microampere per square meter. Positive along the magnetic field (direction of B).
    'dB_GEO_E': 'db_P',         # Magnetic field perturbation parallel to GEO eastward direction in units of nano-Tesla.
    'dB_GEO_N': 'db_T',         # Magnetic field perturbation parallel to GEO northward direction in units of nano-Tesla.
    'dB_GEO': 'db_geo',         # Magnetic field perturbation in GEO coordinates in units of nano-Tesla.
    'GEO_R': 'R',             # Radius from center of the Earth in kilometers.
    'GEO_POS': 'pos_geo',         # Vehicle position in GEO coordinates in units of kilometers.
    'dB_AACGM_E': 'db_Ph_Ph',         # Magnetic field perturbation parallel to AACGM-v2 eastward direction in nano-Tesla.
    'dB_AACGM_PE': 'db_Th_Ph',         # Magnetic field perturbation perpendicular to AACGM-v2 eastward direction in nano-Tesla.
    'dB_GEO_N_SIGMA': 'del_db_T',         # Uncertainty of magnetic field perturbation parallel to GEO northward direction in units of nano-Tesla.
    'dB_GEO_E_SIGMA': 'del_db_P',         # Uncertainty of magnetic field perturbation parallel to GEO eastward direction in units of nano-Tesla.
    'dB_GEO_SIGMA': 'del_db_geo',         # Uncertainty of magnetic field perturbation in GEO coordinates in units of nano-Tesla.
    'dB_AACGM_E_SIGMA': 'del_db_Ph_Ph',         # Uncertainty of magnetic field perturbation parallel to AACGM-v2 eastward direction in nano-Tesla.
    'dB_AACGM_PE_SIGMA': 'del_db_Th_Ph',         # Uncertainty of magnetic field perturbation perpendicular to AACGM-v2 eastward direction in nano-Tesla.
    'GRID_j_R_SIGMA': 'del_J_r',         # Uncertainty of radial current density in microampere per square meter.
    'FIT_SOLVER_CODE': 'fit_solver_code',         # Code indicating the solver used for the spherical harmonic fit. 0: SVD solver, 1: Non-negative least squares solver, 2: Lasso regression solver.
}

cdf_var_names = ['year', 'doy', 'start_time', 'time', 'cLat_deg', 'mlt_hr', 'geo_cLat_deg', 
           'geo_lon_deg', 'R', 'pos_geo', 'db_T', 'db_P', 'db_geo', 'j_R', 'j_par', 
           'db_Th_Ph', 'db_Ph_Ph', 'del_db_T', 'del_db_P', 'del_db_geo', 'del_J_r', 
           'fit_solver_code', 'del_db_Th_Ph', 'del_db_Ph_Ph']

class Loader(object):

    def __init__(self, file_path, file_type='grd', pole='N', file_ext='.nc', dt_fr=None, dt_to=None):

        self.variables = {}
        self.metadata = {}
        self.file_path = file_path
        self.file_type = file_type
        self.variable_name_dict = variable_name_dict
        self.pole = pole
        self.file_ext = file_ext
        self.dt_fr = dt_fr
        self.dt_to = dt_to
        self._in_memory = {}

        self.variables = self.load_data()

    def load_data(self):
        if self.file_ext == '.nc':
            return self.load_data_from_nc()
        elif self.file_ext == '.tar.gz':
            return self.load_data_from_tar_gz()
        elif self.file_ext == '.tar':
            return self.load_data_from_tar()
        elif self.file_ext == '.zip':
            return self.load_data_from_zip()
        else:
            raise ValueError(f"Unsupported file extension: {self.file_ext}")
    
    def load_data_from_tar_gz(self):
        if self.dt_fr is None or self.dt_to is None:
            raise ValueError("Both dt_fr and dt_to must be specified for .tar.gz files.")
        file_path_tar = self.file_path.with_suffix('').with_suffix('').with_suffix('.tar')
        if file_path_tar.exists():
            file_path_tar.unlink()
        with tarfile.open(self.file_path, 'r:gz') as f:
            with tarfile.open(file_path_tar, 'w:') as f_tar:
                for member in f.getmembers():
                    f_tar.addfile(member, f.extractfile(member))
        self.file_path.unlink()
        self.file_path = file_path_tar
        return self.load_data_from_tar()
            
    def load_data_from_zip(self):
        if self.dt_fr is None or self.dt_to is None:
            raise ValueError("Both dt_fr and dt_to must be specified for .zip files.")
        with zipfile.ZipFile(self.file_path, 'r') as zip_ref:
            for member in zip_ref.namelist():
                res = self._check_member(member) 
                if res is None:
                    continue
                with zip_ref.open(member) as f:
                    self._in_memory[member] = f.read()
        keys = list(self._in_memory.keys())
        inds = np.argsort(keys)
        variables = {}
        for i in inds:
            data_seg = self.load_data_from_nc(in_memory=True, in_memory_data=self._in_memory[keys[i]])
            for key, value in data_seg.items():
                if key not in variables:
                    variables[key] = value
                else:
                    variables[key] = np.concatenate((variables[key], value), axis=0)
        return variables

    def load_data_from_tar(self):
        if self.dt_fr is None or self.dt_to is None:
            raise ValueError("Both dt_fr and dt_to must be specified for .tar files.")
        with tarfile.open(self.file_path, 'r:') as tar:
            for member in tar.getmembers():
                res = self._check_member(member.name)
                if res is None:
                    continue
                if member.isfile():
                    f = tar.extractfile(member)
                    if f is not None:
                        self._in_memory[res] = f.read()
        keys = list(self._in_memory.keys())
        inds = np.argsort(keys)
        variables = {}
        for i in inds:
            data_seg = self.load_data_from_nc(in_memory=True, in_memory_data=self._in_memory[keys[i]])
            for key, value in data_seg.items():
                if key not in variables:
                    variables[key] = value
                else:
                    variables[key] = np.concatenate((variables[key], value), axis=0)
        return variables
    
    def _check_member(self, member):
        rc = re.compile(r'ampere\.(\d{8})\.')
        res = rc.search(member)
        if res is None:
            return None
        dt_c = datetime.datetime.strptime(res.group(1), "%Y%m%d")
        if dt_c < self.dt_fr or dt_c > self.dt_to:
            return None
        return dt_c
    
    def load_data_from_nc(self, in_memory=False, in_memory_data=None):
        if in_memory:
            dataset = netCDF4.Dataset('in_memory.nc', memory=in_memory_data)
        else:
            dataset = netCDF4.Dataset(self.file_path)
        variables = {}
        try:
            self.metadata['chaos_model'] = {
                'call': dataset.chaos_call,
                'components': dataset.chaos_components,
                'ionosphere_included': dataset.chaos_ionosphere_included,
                'model_file': dataset.chaos_model_file,
                'model_path': dataset.chaos_model_path,
                'rc_index_file': dataset.chaos_rc_index_file,
                'rc_index_path': dataset.chaos_rc_index_path,
                'version': dataset.chaos_version
            }
        except AttributeError:
            print("Unknown attribute in chaos model metadata")
        self.metadata['variables'] = {}
        variables_nc = {}
        for key in dataset.variables.keys():
            var_nc = dataset.variables[key]
            self.metadata['variables'][key] = {
                'fill_value': getattr(var_nc, '_FillValue', None),
                'dimensions': var_nc.shape,
                'dtype': var_nc.dtype,
                'comment': getattr(var_nc, 'comment', ''),
            }
            # check the fill value if exists, and replace the fill value with np.nan
            if hasattr(var_nc, '_FillValue'):
                fill_value = var_nc._FillValue
                var_nc = np.where(var_nc[::] == fill_value, np.nan, var_nc[::])
            variables_nc[key] = var_nc[::]
            
        for var_name, var_name_nc in self.variable_name_dict.items():
            variables[var_name] = variables_nc[var_name_nc]
        
        dts_init = dttool.convert_doy_to_datetime(doys=variables_nc['doy'], year=variables_nc['year'],)
        dts_0 = np.empty_like(dts_init)
        dts = np.empty_like(dts_init)
        variables_nc['start_time'] = variables_nc['start_time'].flatten() * 3600
        variables_nc['start_time'] = variables_nc['start_time'].astype(np.int64)
        variables_nc['time'] = variables_nc['time'].flatten() * 3600
        variables_nc['time'] = variables_nc['time'].astype(np.int64)
        for i, dt_i in enumerate(dts_init):
            dts_0[i] = dt_i + datetime.timedelta(seconds=int(variables_nc['start_time'][i]))
            dts[i] = dt_i + datetime.timedelta(seconds=int(variables_nc['time'][i]))
        dts_1 = dts + (dts - dts_0)
        variables['DATETIME_0'] = dts_0[:, np.newaxis]
        variables['DATETIME'] = dts[:, np.newaxis]
        variables['DATETIME_1'] = dts_1[:, np.newaxis]

        variables['DATETIME'] = dts[:, np.newaxis]

        variables['GRID_MLAT'] = np.array(90. - variables_nc['cLat_deg'])
        
        if self.pole == 'N':
            variables['GRID_j_FA'] = -variables['GRID_j_FA']

        dataset.close()

        return variables

if __name__ == "__main__":
    import pathlib
    # fp = "/mnt/lcai/data3/JHUAPL/AMPERE/GRD/2024/20240502/ampere.20240502.k060_m08.north.grd.nc"
    # fp = "/mnt/lcai/data3/JHUAPL/AMPERE/GRD/20110402/ampere.20110402.k060_m08.north.grd.nc"
    # loader = Loader(file_path=fp)

    # fp = pathlib.Path("/mnt/lcai/data3/JHUAPL/AMPERE/GRD/ampere-GRD-20250101_20250630-20261030_104931.tar")
    # loader = Loader(file_path=fp, file_ext='.tar', dt_fr=datetime.datetime(2025, 2, 1), dt_to=datetime.datetime(2025, 2, 3))
    
    fp = pathlib.Path("/mnt/lcai/data3/JHUAPL/AMPERE/GRD/ampere-GRD-20240601_20240630-20261015_084117.zip")
    loader = Loader(file_path=fp, file_ext='.zip', dt_fr=datetime.datetime(2024, 6, 1), dt_to=datetime.datetime(2024, 6, 3))

