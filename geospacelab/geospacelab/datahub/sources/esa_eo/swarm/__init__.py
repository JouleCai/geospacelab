# Licensed under the BSD 3-Clause License
# Copyright (C) 2021 GeospaceLab (geospacelab)
# Author: Lei Cai, Space Physics and Astronomy, University of Oulu


from geospacelab.config import pref
import geospacelab.toolbox.utilities.pylogging as mylog

from geospacelab.datahub import FacilityModel
from geospacelab.datahub.sources.esa_eo import eo_username, eo_password


class SWARMFacility(FacilityModel):
    def __new__(cls, str_in, **kwargs):
        obj = super().__new__(cls, str_in, **kwargs)
        return obj


swarm_facility = SWARMFacility('SWARM')
swarm_facility.url = 'https://earth.esa.int/eogateway/missions/swarm/data'
swarm_facility.category = 'Swarm Dissemination Server'
swarm_facility.Notes = ''

grace_facility = SWARMFacility('GRACE')
grace_facility.url = 'https://earth.esa.int/eogateway/missions/swarm/data'
grace_facility.category = 'GRACE data in Swarm Dissemination Server'
grace_facility.Notes = ''

gracefo_facility = SWARMFacility('GRACE-FO')
gracefo_facility.url = 'https://earth.esa.int/eogateway/missions/swarm/data'
gracefo_facility.category = 'GRACE-FO data in Swarm Dissemination Server'
gracefo_facility.Notes = ''

goce_facility = SWARMFacility('GOCE')
goce_facility.url = 'https://earth.esa.int/eogateway/missions/swarm/data'
goce_facility.category = 'GOCE data in Swarm Dissemination Server'
goce_facility.Notes = ''

champ_facility = SWARMFacility('CHAMP')
champ_facility.url = 'https://earth.esa.int/eogateway/missions/swarm/data'
champ_facility.category = 'CHAMP data in Swarm Dissemination Server'
champ_facility.Notes = ''
