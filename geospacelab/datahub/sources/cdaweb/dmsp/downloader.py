import numpy as np
import re


from geospacelab.datahub.sources.cdaweb.downloader import Downloader as DownloaderBase


class Downloader(DownloaderBase):
    
    def __init__(
        dt_fr=None, dt_to=None, 
        direct_download=True, force_download=False, dry_run=False
        ):
        
        super().__init__(dt_fr, dt_to, direct_download=direct_download,force_download=force_download,dry_run=dry_run)
        
        
        
