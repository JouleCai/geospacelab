import datetime
import matplotlib.pyplot as plt
import numpy as np
import pathlib

import geospacelab.visualization.mpl.dashboards as dashboards

cwd = pathlib.Path(__file__).parent.resolve()
file_dir_figure = cwd / 'figures'
file_dir_figure.mkdir(parents=True, exist_ok=True)

def test_swarm_DNS_ACC_overview():
    """Test Swarm DNS/ACC data product
    
    """
    dt_fr = datetime.datetime(2024, 5, 10, 12, 0)
    dt_to = datetime.datetime(2024, 5, 11, 12, 0)

    db = dashboards.TSDashboard(
        dt_fr=dt_fr, dt_to=dt_to, figure_config={'figsize': (8, 8)},
        )

    ds = db.dock(
        datasource_contents=['esa_eo', 'swarm', 'l2daily', 'dns_acc'], 
        sat_id='C',
        product_version='0201', 
        add_APEX=True, add_AACGM=True)
    
    panel_layouts = [
        [ds['rho_n']],
        [ds['SC_GEO_LAT']],
        [ds['SC_GEO_LON']],
        [ds['SC_GEO_LST']],
    ]

    db.set_layout(panel_layouts=panel_layouts)
    db.draw()
    db.add_title(title='Swarm-{} DNS/ACC Overview'.format(ds.sat_id), fontsize='medium', append_time=True)

    db.save_figure(file_dir=file_dir_figure, file_name='example_DNS_ACC_Swarm-{}_overview'.format(ds.sat_id), dpi=100, append_time=False)
    db.show()
    
def test_swarm_DNS_ACC_zoom():
    """Test Swarm DNS/ACC data product
    
    """
    dt_fr = datetime.datetime(2024, 5, 10, 20, 30)
    dt_to = datetime.datetime(2024, 5, 10, 21, 0)

    db = dashboards.TSDashboard(
        dt_fr=dt_fr, dt_to=dt_to, figure_config={'figsize': (8, 8)},
        timeline_extra_labels=['GEO_LAT', 'GEO_LON', 'AACGM_LAT', 'AACGM_LON', 'AACGM_MLT',] 
        )

    ds = db.dock(datasource_contents=['esa_eo', 'swarm', 'l2daily', 'dns_acc'], sat_id='C', add_APEX=True, add_AACGM=True)

    panel_layouts = [
        [ds['rho_n']],
        [ds['SC_GEO_LAT']],
        [ds['SC_GEO_LON']],
        [ds['SC_GEO_LST']],
    ]

    db.set_layout(panel_layouts=panel_layouts)
    db.draw()
    db.add_title(title='Swarm-{} DNS/ACC Zoom'.format(ds.sat_id), fontsize='medium', append_time=True)
    
    db.save_figure(file_dir=file_dir_figure, file_name='example_DNS_ACC_Swarm-{}_zoom'.format(ds.sat_id), dpi=100, append_time=False)
    db.show()


if __name__ == "__main__":
    test_swarm_DNS_ACC_overview()
    test_swarm_DNS_ACC_zoom()
