# Licensed under the BSD 3-Clause License
# Copyright (C) 2021 GeospaceLab (geospacelab)
# Author: Lei Cai, Space Physics and Astronomy, University of Oulu

import numpy as np
import datetime
import copy

import geospacelab.datahub as datahub
from geospacelab.datahub import DatabaseModel, FacilityModel, InstrumentModel, ProductModel
from geospacelab.datahub.sources.esa_eo import esaeo_database
from geospacelab.datahub.sources.esa_eo.swarm import grace_facility
from geospacelab.config import prf
import geospacelab.toolbox.utilities.pybasic as basic
import geospacelab.toolbox.utilities.pylogging as mylog
import geospacelab.toolbox.utilities.pydatetime as dttool
from geospacelab.datahub.sources.esa_eo.swarm.multimission.grace.wnd_acc.loader import Loader as default_Loader
from geospacelab.datahub.sources.esa_eo.swarm.multimission.grace.wnd_acc.downloader import Downloader as default_Downloader
import geospacelab.datahub.sources.esa_eo.swarm.multimission.grace.wnd_acc.variable_config as var_config
from geospacelab.datahub.sources.esa_eo.swarm.dataset import Dataset as SwarmDataset



default_dataset_attrs = {
    'database': esaeo_database,
    'facility': grace_facility,
    'instrument': 'ACC',
    'product': 'WND_ACC',
    'sat_id': '1',
    'data_file_ext': '.cdf',
    'product_version': 'latest',
    'data_root_dir': prf.datahub_data_root_dir / 'ESA' / 'Swarm' / 'Multimission' / 'GRACE' / 'WND_ACC',
    'allow_load': True,
    'allow_download': True,
    'force_download': False,
    'data_search_recursive': False,
    'add_AACGM': False,
    'add_APEX': False,
    'add_GEO_LST': False,
    'quality_control': False,
    'calib_control': False,
    'label_fields': ['database', 'facility', 'instrument', 'product'],
    'load_mode': 'AUTO',
    'time_clip': True,
}

default_variable_names = [
    'SC_DATETIME',
    'SC_GEO_LAT',
    'SC_GEO_LON',
    'SC_GEO_ALT',
    'SC_GEO_LST',
    'SC_GEO_r',
    'u_CROSS',
    'u_CROSS_N',
    'u_CROSS_E',
    'u_CROSS_D',
    'UNIT_VECTOR_N',
    'UNIT_VECTOR_E',
    'UNIT_VECTOR_D',
    'FLAG',
    ]
# default_data_search_recursive = True

default_attrs_required = ['sat_id']


class Dataset(SwarmDataset):
    _default_variable_names = default_variable_names
    _default_dataset_attrs = default_dataset_attrs
    _default_downloader = default_Downloader
    _default_loader = default_Loader
    _default_variable_config = var_config
    
    def __init__(self, **kwargs):
        kwargs = basic.dict_set_default(kwargs, **Dataset._default_dataset_attrs)

        super().__init__(**kwargs)
    
    def search_data_files(self, file_patterns=None, file_name_by_day=True, archive_yearly=True, **kwargs):
        if self.sat_id.upper() == 'A':
            sat_id_ = '1'
        elif self.sat_id.upper() == 'B':
            sat_id_ = '2'
        else:
            raise ValueError('Invalid sat_id: {}'.format(self.sat_id))
        file_patterns = ['WND' + sat_id_, 'ACC']
        return super().search_data_files(
            file_patterns=file_patterns, 
            file_name_by_day=file_name_by_day, 
            archive_yearly=archive_yearly, 
            **kwargs)
    
    def time_filter_by_range(self, **kwargs):
        kwargs.update({'var_datetime_name': 'SC_DATETIME'})
        super().time_filter_by_range(**kwargs)
    
    def calc_GEO_LST(self, var_name_datetime='SC_DATETIME', var_name_glon='SC_GEO_LON'):
        return super().calc_GEO_LST(var_name_datetime, var_name_glon)
    
    def convert_to_APEX(self, var_name_glat='SC_GEO_LAT', var_name_glon='SC_GEO_LON', var_name_gr='SC_GEO_r', var_name_datetime='SC_DATETIME'):
        return super().convert_to_APEX(var_name_glat, var_name_glon, var_name_gr, var_name_datetime)
    
    def convert_to_AACGM(self, var_name_glat='SC_GEO_LAT', var_name_glon='SC_GEO_LON', var_name_gr='SC_GEO_r', var_name_datetime='SC_DATETIME'):
        return super().convert_to_AACGM(var_name_glat, var_name_glon, var_name_gr, var_name_datetime)
    
    def load_data(self, **kwargs):
        super().load_data(**kwargs)
        self._add_u_CT()
    
    def _add_u_CT(self):
        from geospacelab.observatory.orbit.utilities import LEOToolbox
        ds_leo = LEOToolbox(self.dt_fr, self.dt_to)
        ds_leo.clone_variables(self)

        wind_unit_vector = np.concatenate(
            (
                self['UNIT_VECTOR_N'].value,
                self['UNIT_VECTOR_E'].value,
                self['UNIT_VECTOR_D'].value
            ),
        axis=1
        )
        orbit_unit_vector = ds_leo.trajectory_local_unit_vector()
        cp = np.cross(orbit_unit_vector, wind_unit_vector)
        u_CT = -np.sign(cp[:, 2]) * (
            (self['u_CROSS'].value.flatten() * self['UNIT_VECTOR_N'].flatten())**2 + 
            (self['u_CROSS'].value.flatten() * self['UNIT_VECTOR_E'].flatten())**2)**0.5
        u_VCT = self['u_CROSS'].value.flatten() * self['UNIT_VECTOR_D'].flatten()

        var = self['u_CROSS'].clone()
        var.name = 'u_CT'
        var.label = r'$u_{CT}$'
        var.visual.axis[1].lim = [None, None]
        var.value = u_CT[:, np.newaxis]
        self['u_CT'] = var
        
        var = self['u_CROSS'].clone()
        var.name = 'u_VCT'
        var.label = r'$u_{VCT}$'
        var.visual.axis[1].lim = [None, None]
        var.value = u_VCT[:, np.newaxis]
        self['u_VCT'] = var
