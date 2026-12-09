import datetime
import matplotlib.pyplot as plt
import numpy as np
import pathlib

import geospacelab.visualization.mpl.dashboards as dashboards

cwd = pathlib.Path(__file__).parent.resolve()
file_dir_figure = cwd / 'figures'
file_dir_figure.mkdir(parents=True, exist_ok=True)

def test_champ_DNS_ACC_overview():
    """Test CHAMP DNS/ACC data product
    
    """
    dt_fr = datetime.datetime(2006, 5, 10, 12, 0)
    dt_to = datetime.datetime(2006, 5, 11, 12, 0)

    db = dashboards.TSDashboard(
        dt_fr=dt_fr, dt_to=dt_to, figure_config={'figsize': (8, 8)},
        )

    ds = db.dock(
        datasource_contents=[
            'esa_eo', 'swarm', 'multimission', 'champ', 
            'dns_acc'                 
        ], 
        product_version='latest',  # Default: "latest", or specify a version like "0201" 
        add_APEX=True, add_AACGM=True)
    
    panel_layouts = [
        [ds['rho_n'], ds['rho_n_ORBITMEAN']],
        [ds['SC_GEO_LAT']],
        [ds['SC_GEO_LON']],
        [ds['SC_GEO_LST']],
        [ds['FLAG']]
    ]

    db.set_layout(panel_layouts=panel_layouts)
    db.draw()
    db.add_title(title='CHAMP DNS/ACC Overview', fontsize='medium', append_time=True)

    db.save_figure(file_dir=file_dir_figure, file_name='example_DNS_ACC_CHAMP_overview', dpi=100, append_time=False)
    db.show()
    
def test_champ_DNS_ACC_zoom():
    """Test CHAMP DNS/ACC data product
    
    """
    dt_fr = datetime.datetime(2006, 5, 10, 20, 30)
    dt_to = datetime.datetime(2006, 5, 10, 21, 0)

    db = dashboards.TSDashboard(
        dt_fr=dt_fr, dt_to=dt_to, figure_config={'figsize': (8, 8)},
        timeline_extra_labels=['GEO_LAT', 'GEO_LON', 'APEX_LAT', 'APEX_LON', 'APEX_MLT',] 
        )

    ds = db.dock(datasource_contents=[
        'esa_eo', 'swarm', 'multimission', 'champ', 'dns_acc'], add_APEX=True, add_AACGM=True)

    panel_layouts = [
        [ds['rho_n']],
        [ds['SC_GEO_LAT']],
        [ds['SC_GEO_LON']],
        [ds['SC_GEO_LST']],
        [ds['FLAG']]
    ]

    db.set_layout(panel_layouts=panel_layouts)
    db.draw()
    db.add_title(title='CHAMP DNS/ACC Zoom', fontsize='medium', append_time=True)
    
    db.save_figure(file_dir=file_dir_figure, file_name='example_DNS_ACC_CHAMP_zoom', dpi=100, append_time=False)
    db.show()
    

def test_champ_WND_ACC_overview():
    """Test CHAMP WND/ACC data product
    
    """
    dt_fr = datetime.datetime(2006, 5, 10, 12, 0)
    dt_to = datetime.datetime(2006, 5, 11, 12, 0)

    db = dashboards.TSDashboard(
        dt_fr=dt_fr, dt_to=dt_to, figure_config={'figsize': (8, 8)},
        )

    ds = db.dock(
        datasource_contents=[
            'esa_eo', 'swarm', 'multimission', 'champ', 
            'wnd_acc'                 
        ], 
        sat_id='1',
        product_version='latest',  # Default: "latest", or specify a version like "0201" 
        add_APEX=True, add_AACGM=True)
    
    panel_layouts = [
        [ds['u_CT']],
        [ds['SC_GEO_LAT']],
        [ds['SC_GEO_LON']],
        [ds['SC_GEO_LST']],
        [ds['FLAG']]
    ]

    db.set_layout(panel_layouts=panel_layouts)
    db.draw()
    db.add_title(title='CHAMP WND/ACC Overview', fontsize='medium', append_time=True)

    db.save_figure(file_dir=file_dir_figure, file_name='example_WND_ACC_CHAMP_overview', dpi=100, append_time=False)
    db.show()
    
def test_champ_WND_ACC_zoom():
    """Test CHAMP WND/ACC data product
    
    """
    dt_fr = datetime.datetime(2006, 5, 10, 20, 30)
    dt_to = datetime.datetime(2006, 5, 10, 21, 0)

    db = dashboards.TSDashboard(
        dt_fr=dt_fr, dt_to=dt_to, figure_config={'figsize': (8, 8)},
        timeline_extra_labels=['GEO_LAT', 'GEO_LON', 'APEX_LAT', 'APEX_LON', 'APEX_MLT',] 
        )

    ds = db.dock(datasource_contents=[
        'esa_eo', 'swarm', 'multimission', 'champ', 'wnd_acc'], product_version='latest', add_APEX=True, add_AACGM=True)
    panel_layouts = [
        [ds['u_CT']],
        [ds['SC_GEO_LAT']],
        [ds['SC_GEO_LON']],
        [ds['SC_GEO_LST']],
        [ds['FLAG']]
    ]

    db.set_layout(panel_layouts=panel_layouts)
    db.draw()
    db.add_title(title='CHAMP WND/ACC Zoom', fontsize='medium', append_time=True)
    
    db.save_figure(file_dir=file_dir_figure, file_name='example_WND_ACC_CHAMP_zoom', dpi=100, append_time=False)
    db.show()
    
    
    
if __name__ == "__main__":
    # test_champ_DNS_ACC_overview()
    # test_champ_DNS_ACC_zoom()
    # test_champ_WND_ACC_overview()
    test_champ_WND_ACC_zoom()
