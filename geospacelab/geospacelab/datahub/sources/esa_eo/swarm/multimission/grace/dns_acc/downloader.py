# Licensed under the BSD 3-Clause License
# Copyright (C) 2021 GeospaceLab (geospacelab)
# Author: Lei Cai, Space Physics and Astronomy, University of Oulu

__author__ = "Lei Cai"
__copyright__ = "Copyright 2021, GeospaceLab"
__license__ = "BSD-3-Clause License"
__email__ = "lei.cai@oulu.fi"
__docformat__ = "reStructureText"

import copy
import pathlib

import datetime

from traitlets import Union
from geospacelab.config import prf
import geospacelab.toolbox.utilities.pylogging as mylog

from geospacelab.datahub.sources.esa_eo.swarm.downloader import DownloaderSwarm


class Downloader(DownloaderSwarm):
    
    def __init__(
        self,
        dt_fr, dt_to,
        sat_id='A',
        product='DNS_ACC',
        product_version='latest',
        file_extension='.cdf',
        data_file_root_dir=None,
        force_indexing = False,
        query_mode='off',
        direct_download=True, force_download=False, dry_run=False,
    ):

        mission = 'GRACE'
        file_class = 'OPER'
        product_level = '2'
        
        if sat_id == 'A':
            sat_id_ = '1'
        elif sat_id == 'B':
            sat_id_ = '2'
        else:
            raise ValueError('Invalid sat_id: {}'.format(sat_id))
        
        root_dir_remote = '/Multimission/GRACE/DNS/' + f"Sat_{sat_id_}"
        
        if data_file_root_dir is None:
            data_file_root_dir = prf.datahub_data_root_dir / "ESA" / "SWARM" / "Multimission" / "GRACE" / "DNS_ACC"
        root_dir_local = data_file_root_dir
        
        self._default_sub_dirs_remote = {
            # 'latest': ['Latest_baselines', 'DNS', 'ACC'],
            # 'Older_baselines': ['Older_baselines', 'DNS', 'ACC'], 
            'FIXED': []
        }
        
        super(Downloader, self).__init__(
            dt_fr=dt_fr, dt_to=dt_to,
            mission=mission,
            sat_id=sat_id_,
            file_class=file_class,
            file_extension=file_extension,
            product=product,
            product_patterns=None,
            product_level=product_level,
            product_version=product_version,
            root_dir_local=root_dir_local,
            root_dir_remote=root_dir_remote,
            sub_dirs_remote=None,
            sub_dirs_local=None,
            force_indexing = force_indexing,
            query_mode=query_mode,
            direct_download=direct_download, force_download=force_download, dry_run=dry_run,
        )
        

if __name__ == "__main__":
    downloader = Downloader(
        dt_fr=datetime.datetime(2016, 3, 14, 0, 0),
        dt_to=datetime.datetime(2016, 3, 16, 0, 0),
        sat_id='A'
    )
        