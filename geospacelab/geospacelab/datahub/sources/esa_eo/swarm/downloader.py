# Licensed under the BSD 3-Clause License
# Copyright (C) 2021 GeospaceLab (geospacelab)
# Author: Lei Cai, Space Physics and Astronomy, University of Oulu

__author__ = "Lei Cai"
__copyright__ = "Copyright 2021, GeospaceLab"
__license__ = "BSD-3-Clause License"
__email__ = "lei.cai@oulu.fi"
__docformat__ = "reStructureText"


import pickle
from typing import Union, Tuple, List
import copy
import datetime
import numpy as np
import requests
import bs4
import pathlib
import re
import zipfile
import ftplib
import pandas as pd

from geospacelab.datahub.__dataset_base__ import DownloaderBase
from geospacelab.datahub.sources.cdaweb.downloader import DownloaderFromFTPBase
import geospacelab.toolbox.utilities.pydatetime as dttool
import geospacelab.toolbox.utilities.pylogging as mylog
import geospacelab.datahub.sources.esa_eo.swarm as swarm



FILE_RECORD_REMOTE_MODEL = {
    'id': np.empty((0, ), dtype=int),
    'file_path': np.empty((0, ), dtype=object),
    'file_name': np.empty((0, ), dtype=object),
    'product_version': np.empty((0, ), dtype=object),
    'product_name': np.empty((0, ), dtype=object),
    'product_level': np.empty((0, ), dtype=object),
    'mission': np.empty((0, ), dtype=object),
    'sat_id': np.empty((0, ), dtype=object),
    'datetime_fr': np.empty((0, ), dtype=object),
    'datetime_to': np.empty((0, ), dtype=object),
}


class DownloaderSwarm(DownloaderFromFTPBase):
    _default_sub_dirs_remote = None
    
    def __init__(
        self,
        dt_fr=None, dt_to=None,
        mission=None,
        sat_id=None,
        file_class=None,
        file_extension=None,
        product=None,
        product_patterns=None,
        product_level=None,
        product_version=None,
        ftp_host=None, ftp_port=21,
        username=swarm.eo_username, password=swarm.eo_password, 
        root_dir_local=None,
        root_dir_remote=None,
        sub_dirs_remote=None,
        sub_dirs_local=None,
        force_indexing = False,
        query_mode = 'off',
        direct_download=True, force_download=False, dry_run=False,
        **kwargs
        ):
        if ftp_host is None:
            ftp_host = "swarm-diss.eo.esa.int"
        if root_dir_remote is None:
            root_dir_remote = "/"
        if root_dir_local is None:
            root_dir_local = pathlib.Path.cwd() / 'data'
        
        self.mission = mission.upper() if mission is not None else None
        self.sat_id = sat_id.upper() if sat_id is not None else None
        self.file_class = file_class
        self.file_extension = file_extension
        self.product = product
        if product_patterns is None:
            product_patterns = product.split('_')
        self.product_patterns = product_patterns
        self.product_level = product_level
        self.product_version = product_version
        self._files_record_remote = None
        if sub_dirs_remote is None:
            sub_dirs_remote = self._default_sub_dirs_remote
        self.sub_dirs_remote = sub_dirs_remote
        if sub_dirs_local is None:
            sub_dirs_local = []
        self.sub_dirs_local = sub_dirs_local
        
        self.force_indexing = force_indexing
        self.query_mode = query_mode
        self._file_dir_indexing = None
        self._from_indexing_record = True
        self._indexing = False
        self._files_record_remote = copy.deepcopy(FILE_RECORD_REMOTE_MODEL)
        
        dt_fr = dttool.get_start_of_the_day(dt_fr) if dt_fr is not None else None
        dt_to = dttool.get_end_of_the_day(dt_to) if dt_to is not None else None 
        super().__init__(
            dt_fr, dt_to,
            ftp_host=ftp_host, ftp_port=ftp_port,
            username=username, password=password,
            root_dir_local=root_dir_local,
            root_dir_remote=root_dir_remote,
            direct_download=False, force_download=force_download, dry_run=dry_run,
            **kwargs
        )
        
        self._validate()
        
        if self.query_mode == 'on':
            direct_download = False    
        if direct_download:
            self.direct_download = True
            self.download(with_TLS=True, subdirs=self.sub_dirs_remote, file_name_patterns=self.product_patterns, **kwargs)
    
    def _validate(self):
        if self._file_dir_indexing is None:
            self._file_dir_indexing = self.root_dir_local
        if self.sat_id not in ['', None]:
            file_name_indexing = f'{self.mission}_remote_indexing_{self.product}_Sat-{self.sat_id.upper()}.pickle'
        else:
            file_name_indexing = f'{self.mission}_remote_indexing_{self.product}.pickle'
        file_path_indexing = self._file_dir_indexing / file_name_indexing
        
        if not file_path_indexing.is_file():
            self._indexing = True
        else:
            if self.force_indexing:
                self._indexing = True
            else:
                mtime = datetime.datetime.fromtimestamp(file_path_indexing.stat().st_mtime, tz=datetime.timezone.utc)
                if (datetime.datetime.now(tz=datetime.timezone.utc) - mtime).total_seconds() > 86400:  # 1 day
                    self._indexing = True
        if self._indexing:
            mylog.StreamLogger.info(f"Indexing the files for the product {self.product} of the satellite {self.sat_id} ...")
            self._from_indexing_record = False
            self.download(
                with_TLS=True, subdirs=self.sub_dirs_remote, file_name_patterns=self.product_patterns,
            )
            if self._files_record_remote['file_path'].size == 0:
                raise LookupError("Error during indexing the files.")
            self._indexing_record = copy.deepcopy(self._files_record_remote)
            self._files_record_remote = copy.deepcopy(FILE_RECORD_REMOTE_MODEL)
            self._save_indexing_result(file_path_indexing)
            self._from_indexing_record = True
            self._indexing = False
        self._load_indexing_result(file_path_indexing)
    
    def _save_indexing_result(self, file_path):
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, 'wb') as f:
            pickle.dump(self._indexing_record, f, protocol=pickle.HIGHEST_PROTOCOL)
        
    def _load_indexing_result(self, file_path):
        with open(file_path, 'rb') as f:
            self._indexing_record = pickle.load(f)  
        
    def download(self, with_TLS=True, subdirs = None, file_name_patterns = None, **kwargs):
        
        return super().download(with_TLS, subdirs, file_name_patterns, **kwargs)
    
    def search_from_ftp(
        self, ftp, subdirs: Union[list, dict] = None, file_name_patterns = None, 
        search_recursive=True,
        **kwargs
        ):
        if file_name_patterns is None:
            file_name_patterns = self.product_patterns
        if self._indexing:
            dt_fr = datetime.datetime(1900, 1, 1)
            dt_to = datetime.datetime(2100, 1, 1)
        else:
            dt_fr = self.dt_fr
            dt_to = self.dt_to
            
        if subdirs is None:
            subdirs = self._default_sub_dirs_remote
        if isinstance(subdirs, list):
            subdirs = {0: subdirs}
                
        if self._from_indexing_record:
            files_record = copy.deepcopy(self._indexing_record)
        else:
            file_paths_remote = []
            for k, subdirs_k in subdirs.items():
                pwd_ = ftp.pwd()

                try:
                    if k == 'FIXED':
                        subdirs_ = subdirs_k
                    else:
                        subdirs_ = subdirs_k + ['Sat_{}'.format(self.sat_id.upper())]
                    file_paths_remote_ = super().search_from_ftp(
                        ftp, subdirs_, file_name_patterns, 
                        search_recursive=search_recursive,
                        **kwargs
                    )
                except Exception as e:
                    # mylog.StreamLogger.warning(
                    #     f"Failed to search from FTP: {e}. Current subdirs: {subdirs_}. \n" + 
                    #     "Try to search in another subdir.\n" + 
                    #     "This is typically caused by permission issues. \n" +
                    #     "Please check the subdir via a FTP client and the permission of the account used for FTP connection. \n" +
                    #     "Perhaps your account can only access the latest data but not the older baselines."
                    #     )
                    if k in ['latest']:
                        subdirs_ = ['Sat_{}'.format(self.sat_id.upper())]
                        file_paths_remote_ = super().search_from_ftp(
                            ftp, subdirs_, 
                            file_name_patterns, 
                            search_recursive=search_recursive,
                            **kwargs)
                    elif k in ['Older_baselines', 'Entire_mission']:
                        pass
                    else:
                        mylog.StreamLogger.warning(f"Unknown subdir key {k}. Skip searching in this subdir.")
                        pass
                    
                ftp.cwd(pwd_)
                
                if not list(file_paths_remote_):
                    continue
                file_paths_remote.extend(file_paths_remote_)

            files_record = self._parse_searched_files(file_paths_remote, **kwargs)
        if self.product in ['AEJ_PBL', 'AEJ_PBS', 'AOB_FAC']:
            files_record = self._filtering_files_by_same_start_time(files_record)
        if not self._indexing:
            files_record = self._filtering_files_by_time(files_record, dt_fr=dt_fr, dt_to=dt_to)
            files_record = self._filtering_files_by_version(files_record, version=self.product_version)
            if files_record['file_path'].size == 0:
                mylog.StreamLogger.warning("No matching files found on the ftp after filtering by time and version.")
        self._files_record_remote = files_record
        file_paths_remote = files_record['file_path']
        return file_paths_remote
    
    def _filtering_files_by_same_start_time(self, files_record):
        dts_fr = files_record['datetime_fr']
        versions = files_record['product_version']
        dts_to = files_record['datetime_to']
        
        dt_fr_unique, inds_dt_fr_unique, inds_dt_fr_inverse = np.unique(dts_fr, return_index=True, return_inverse=True)
        records = []
        for ind_dt_fr_u, dt_fr_u in enumerate(dt_fr_unique):
            ii = np.where(inds_dt_fr_inverse == ind_dt_fr_u)[0]
            versions_u = versions[ii]

            ver_unique, inds_v_unique, inds_v_inverse = np.unique(versions_u, return_index=True, return_inverse=True)
            for ind_v_u, ver_u in enumerate(ver_unique):
                ii_v = np.where(inds_v_inverse == ind_v_u)[0]
                records.append(
                    {
                        'datetime_fr': dts_fr[ii][ii_v],
                        'version': versions_u[ii_v],
                        'datetime_to': dts_to[ii][ii_v],
                        'index': ii[ii_v],
                    }
                )
        inds = []
        for record in records:
            ii = np.argmax(record['datetime_to'])
            ind_to_keep = record['index'][ii]
            inds.append(ind_to_keep)
        files_record = {key: files_record[key][inds] for key in files_record.keys()}
        return files_record
    
    def _filtering_files_by_time(self, files_record, dt_fr=None, dt_to=None):
        dts_fr = files_record['datetime_fr']
        dts_to = files_record['datetime_to']
        inds_t_invalid = np.where((dt_to < dts_fr) | (dt_fr > dts_to))[0]
        inds_t = np.array([i for i in range(len(dts_fr)) if i not in inds_t_invalid])
        if not list(inds_t):
            mylog.StreamLogger.warning("No matching files found on the ftp after filtering by time.")
            return copy.deepcopy(FILE_RECORD_REMOTE_MODEL)
        files_record_filtered = {key: files_record[key][inds_t] for key in files_record.keys()}
        return files_record_filtered
    
    def _filtering_files_by_version(self, files_record, version=None):
        if version is None:
            version = self.product_version
        files_with_versions = self._check_file_versions(files_record)

        inds_f = []
        for file_with_version in files_with_versions:
            versions = file_with_version['version']
            if version == 'latest':
                version_latest = max(versions)
                version = version_latest
            ii_v = np.where(versions == version)[0]
            if not list(ii_v):
                mylog.StreamLogger.warning(f"No file with the version {version} found for the file name pattern {file_with_version['file_names'][0]}.")
                continue
            inds_f.append(file_with_version['index'][ii_v][0])
        files_record_filtered = {key: files_record[key][inds_f] for key in files_record.keys()}
        return files_record_filtered

    def _check_file_versions(self, files_record, ):
        versions = files_record['product_version']
        dts_fr = files_record['datetime_fr']
        dts_fr_unique, inds_dt_fr_unique, inds_dt_fr_inverse = np.unique(dts_fr, return_index=True, return_inverse=True)
        records = []
        for ind_dt_fr_u, dt_fr_u in enumerate(dts_fr_unique):
            ii = np.where(inds_dt_fr_inverse == ind_dt_fr_u)[0]
            versions_u = versions[ii]

            records.append(
                {
                    'datetime_fr': dts_fr[ii],
                    'file_names': files_record['file_name'][ii],
                    'file_path': files_record['file_path'][ii],
                    'version': versions_u,
                    'index': ii,
                }
            )

        return records
    
    def save_files_from_ftp(self, ftp, file_paths_local=None, root_dir_remote=None, dry_run=None, **kwargs):
        if self._indexing:
            return
        dts_fr = self._files_record_remote['datetime_fr']
        dts_to = self._files_record_remote['datetime_to']
        file_names = self._files_record_remote['file_name']
        file_versions = self._files_record_remote['product_version']
        if file_paths_local is None:
            file_paths_local = []
        for dt_fr, dt_to, file_name, file_version in zip(dts_fr, dts_to, file_names, file_versions):
            if file_version == '':
                fp_local_ = self.root_dir_local
            else:
                fp_local_ = self.root_dir_local / file_version
            if self.sat_id not in ['', None]:
                fp_local_ = fp_local_ / 'Sat_{}'.format(self.sat_id.upper())
            if dt_fr.year == dt_to.year:
                fp_local = fp_local_ / dt_fr.strftime("%Y") / file_name
            else:
                fp_local = fp_local_ / file_name
            file_paths_local.append(fp_local)
        
        super().save_files_from_ftp(ftp, file_paths_local=file_paths_local, root_dir_remote=root_dir_remote, dry_run=dry_run, **kwargs)
        
        if not dry_run:
            self.uncompress_files()
        return
    
    def uncompress_files(self, remove_compressed_file=True):
        file_paths_local = self.file_paths_local
        
        for file_path_local in file_paths_local:
            if not file_path_local.is_file():
                continue
            if zipfile.is_zipfile(file_path_local):
                mylog.simpleinfo.info(f"Uncompressing the file {file_path_local} ...")
                with zipfile.ZipFile(file_path_local, 'r') as zip_ref:
                    zip_ref.extractall(file_path_local.parent.resolve())
                mylog.simpleinfo.info(f"Done. The zip file has been uncompressed.")
                if remove_compressed_file:
                    try:
                        file_path_local.unlink()
                        mylog.simpleinfo.info(f"The zip file has been removed.")
                    except Exception as e:
                        mylog.StreamLogger.warning(f"The zip file cannot be removed. Please check the file and remove it manually if it is not needed. Error message: {e}")
            else:
                mylog.StreamLogger.warning(f"The file {file_path_local} is not a zip file. It cannot be uncompressed."  )
    
    def _to_download(self, file_path, with_suffix=None):
        # Avoid the file name of cdf is different from the zip file, e.g., L1B data files.
        with_suffix = with_suffix if with_suffix is not None else self.file_extension
        dt_fr, dt_to, version = self._parse_file_name(file_path.name)
        search_pattern = f"*{dt_fr.strftime('%Y%m%dT%H%M%S')}*{dt_to.strftime('%Y%m%dT%H%M%S')}*{version}*{with_suffix}"
        file_path = list(file_path.parent.glob(search_pattern))
        if not list(file_path):
            return True
        else:
            mylog.simpleinfo.info(f"The file {file_path} already exists: skip downloading.")
            return False
        # return super()._to_download(file_path, with_suffix)
    
    def _parse_file_name(self, file_name, rc_pattern=None):
        if rc_pattern is None:
            rc_pattern = r'(\d{8}T\d{6})_(\d{8}T\d{6})_(\d+)[\._]+'
        rc = re.compile(rc_pattern)
        rm = rc.findall(file_name)
        if not list(rm):
            raise ValueError(f"Cannot parse the file name {file_name} with the regex pattern {rc_pattern}.")
        dt_fr = datetime.datetime.strptime(rm[0][0], '%Y%m%dT%H%M%S')
        dt_to = datetime.datetime.strptime(rm[0][1], '%Y%m%dT%H%M%S')
        version = rm[0][2]
        return dt_fr, dt_to, version

    def _parse_searched_files(self, file_paths_remote, rc_pattern=None, ):
        
        records = copy.deepcopy(FILE_RECORD_REMOTE_MODEL)
        for i, file_path in enumerate(file_paths_remote):
            file_name = pathlib.Path(file_path).name
            dt_fr, dt_to, version = self._parse_file_name(file_name, rc_pattern)
            
            records['id'] = np.concatenate((records['id'], [i]))
            records['file_path'] = np.concatenate((records['file_path'], [file_path]))
            records['file_name'] = np.concatenate((records['file_name'], [file_name]))
            records['product_version'] = np.concatenate((records['product_version'], [version]))
            records['product_name'] = np.concatenate((records['product_name'], [self.product]))
            records['product_level'] = np.concatenate((records['product_level'], [self.product_level if self.product_level is not None else '']))
            records['mission'] = np.concatenate((records['mission'], [self.mission if self.mission is not None else '']))
            records['sat_id'] = np.concatenate((records['sat_id'], [self.sat_id if self.sat_id is not None else '']))
            records['datetime_fr'] = np.concatenate((records['datetime_fr'], [dt_fr]))
            records['datetime_to'] = np.concatenate((records['datetime_to'], [dt_to]))
        
        return records