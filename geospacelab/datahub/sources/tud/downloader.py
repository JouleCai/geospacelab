# Licensed under the BSD 3-Clause License
# Copyright (C) 2021 GeospaceLab (geospacelab)
# Author: Lei Cai, Space Physics and Astronomy, University of Oulu

__author__ = "Lei Cai"
__copyright__ = "Copyright 2021, GeospaceLab"
__license__ = "BSD-3-Clause License"
__email__ = "lei.cai@oulu.fi"
__docformat__ = "reStructureText"


import datetime
import numpy as np
import requests
import bs4
import pathlib
import re
import zipfile
import ftplib
from contextlib import closing

from geospacelab.datahub.__dataset_base__ import DownloaderBase
import geospacelab.toolbox.utilities.pydatetime as dttool
import geospacelab.toolbox.utilities.pylogging as mylog
from geospacelab.config import prf

from geospacelab.datahub.sources.cdaweb.downloader import DownloaderFromHTTPBase as DownloaderBase


class TUDownloader(DownloaderBase):
    
    root_dir_remote = 'data'
    
    def __init__(
        self, 
        dt_fr, dt_to, 
        mission='SWARM',
        sat_id=None,
        product='DNS-POD',
        version='v02',
        root_dir_local=None, 
        direct_download=True,
        force_download=False, dry_run=False, 
        **kwargs):
        
        base_url = 'http://thermosphere.tudelft.nl'
        if root_dir_local is None:
            root_dir_local = prf.datahub_data_root_dir / 'TUD'
            
        self.mission = mission
        self.sat_id = sat_id
        self.product = product
        self.version = version
        
        self._validate_mission_name()
        self._validate_sat_id()
        self._validate_product()
        self._validate_version()
        super().__init__(
            dt_fr, dt_to, 
            base_url=base_url, 
            root_dir_local=root_dir_local, 
            direct_download=direct_download, 
            force_download=force_download, 
            dry_run=dry_run, **kwargs)
    
    def search_from_http(self, subdirs = None, file_name_patterns = None, **kwargs):

        diff_months = dttool.get_diff_months(self.dt_fr, self.dt_to)
        file_paths_remote = []
        for nm in range(diff_months + 1):
            this_month = dttool.get_next_n_months(self.dt_fr, nm)
            
            subdirs = [version_dict[self.version[:3]]]
            subdirs.append(mission_dict[self.mission] + '_data')

            file_name_patterns = [
                self.mission[0] + self.sat_id,
                self.product.replace('-', '_'),
                this_month.strftime('%Y'),
                this_month.strftime('%m'),
                self.version
            ]
            paths = super().search_from_http(subdirs, file_name_patterns, **kwargs)
            if len(paths) > 1:
                mylog.StreamLogger.warning(
                    f"Multiple versions found for {this_month.strftime('%Y-%m')}. All versions will be downloaded.")
            file_paths_remote.extend(paths)
        return file_paths_remote
    
    def save_files_from_http(self, file_paths_local=None, root_dir_remote=None):
        
        file_paths_local = []
        for fp_remote in self.file_paths_remote:
            fn_remote = fp_remote.split('/')[-1]
            
            rc = re.compile(r'_(v[\w]+)')
            rm = rc.search(fn_remote)
            if rm is None:
                raise ValueError(f"Cannot extract version info from file name {fn_remote}.")
            version_in_fn = rm.groups()[0]
            
            replacement = '/'.join([s.strip('/') for s in [
                self.base_url, 
                self.root_dir_remote,
                version_dict[version_in_fn[:3]], 
                mission_dict[self.mission] + '_data'
            ]]) + '/'
            fp_local = self.root_dir_local / self.mission.upper() / self.product.upper() / version_in_fn
            for p in fp_remote.replace(replacement, '').split('/'):
                fp_local = fp_local / p
            file_paths_local.append(fp_local)
        super().save_files_from_http(file_paths_local, root_dir_remote)  
        
        for i, (done, file_path) in enumerate(zip(self.done, self.file_paths_local)):
            if not done:
                continue
            else:
                if not file_path.exists():
                    continue
                mylog.simpleinfo.info(f"Uncompressing the file: {file_path} ...")
                with zipfile.ZipFile(file_path, 'r') as zip_ref:
                    zip_ref.extractall(file_path.parent.resolve())
                    file_path.unlink()
                    mylog.simpleinfo.info("Done. The zip file has been removed.")
                    self.file_paths_local[i] = file_path.with_suffix('.txt') # Update to unzipped file path
        return 
    
    def _to_download(self, file_path, with_suffix='.txt'):
        return super()._to_download(file_path, with_suffix=with_suffix)
    
    def _validate_mission_name(self):
        if self.mission.lower() == 'swarm':
            self.mission = 'Swarm'
        elif self.mission.lower() in ['champ', 'grace', 'goce', 'grace-fo']:
            self.mission = self.mission.upper()
        else:
            raise NotImplementedError(f"Mission {self.mission} is not supported.")
        
    def _validate_product(self):
        if self.mission == 'Swarm' and self.sat_id in ['A', 'B', 'C']:
            valid_products = ['DNS-POD', 'DNS-ACC']
            assert self.product in valid_products, f"Invalid product {self.product}. Valid products are {valid_products}."
        elif self.mission in ['CHAMP', 'GRACE', 'GOCE', 'GRACE-FO']:
            valid_products = ['DNS-ACC', 'WND-ACC']
            assert self.product in valid_products, f"Invalid product {self.product}. Valid products are {valid_products}."
        else:
            raise NotImplementedError(f"Mission {self.mission} with sat_id {self.sat_id} is not supported.")
        return
            
        
    def _validate_sat_id(self):
        
        if self.mission.upper() == 'SWARM':
            valid_sat_ids = ['A', 'B', 'C']
            assert self.sat_id in valid_sat_ids, f"Invalid sat_id {self.sat_id}. Valid sat_ids are {valid_sat_ids}."
        elif self.mission.upper() == 'CHAMP':
            valid_sat_ids = ['']
            assert self.sat_id in valid_sat_ids, f"Invalid sat_id {self.sat_id}. Valid sat_ids are {valid_sat_ids}."
        elif self.mission.upper() == 'GRACE':
            valid_sat_ids = ['A', 'B']
            assert self.sat_id in valid_sat_ids, f"Invalid sat_id {self.sat_id}. Valid sat_ids are {valid_sat_ids}."
        elif self.mission.upper() == 'GOCE':
            valid_sat_ids = ['']
            assert self.sat_id in valid_sat_ids, f"Invalid sat_id {self.sat_id}. Valid sat_ids are {valid_sat_ids}."
        elif self.mission.upper() == 'GRACE-FO':
            valid_sat_ids = ['FO1', '1', 'C']
            assert self.sat_id in valid_sat_ids, f"Invalid sat_id {self.sat_id}. Valid sat_ids are {valid_sat_ids}."
            self.sat_id = 'C'  # Standardize to 'C' for GRACE-FO
        else:
            raise NotImplementedError(f"Mission {self.mission} is not supported.")
        return

    def _validate_version(self):
        if self.mission.upper() in ['SWARM', 'CHAMP', 'GOCE', 'GRACE']:
            valid_versions = ['v01', 'v02']
            assert any(v in self.version for v in valid_versions), f"Invalid version {self.version}. Valid versions are {valid_versions}."
        elif self.mission.upper() == 'GRACE-FO':
            valid_versions = ['v02']
            assert any(v in self.version for v in valid_versions), f"Invalid version {self.version}. Valid versions are {valid_versions}."
        else:
            raise NotImplementedError(f"Mission {self.mission} is not supported.")
        return

version_dict = {
    'v01': 'version_01',
    'v02': 'version_02',
}

mission_dict = {
    'SWARM': 'Swarm',
    'GRACE-FO': 'GRACE_FO',
    'CHAMP': 'CHAMP',
    'GOCE': 'GOCE',
    'GRACE': 'GRACE',
}
        
