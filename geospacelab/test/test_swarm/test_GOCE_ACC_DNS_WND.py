import datetime
import matplotlib.pyplot as plt
import numpy as np
import pathlib

import geospacelab.visualization.mpl.dashboards as dashboards

cwd = pathlib.Path(__file__).parent.resolve()
file_dir_figure = cwd / 'figures'
file_dir_figure.mkdir(parents=True, exist_ok=True)

def test_goce_DNS_ACC_overview():
    """Test GOCE DNS/ACC data product
    
    """
    dt_fr = datetime.datetime(2012, 5, 10, 12, 0)
    dt_to = datetime.datetime(2012, 5, 11, 12, 0)

    db = dashboards.TSDashboard(
        dt_fr=dt_fr, dt_to=dt_to, figure_config={'figsize': (8, 8)},
        )

    ds = db.dock(
        datasource_contents=[
            'esa_eo', 'swarm', 'multimission', 'goce', 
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
    db.add_title(title='GOCE DNS/ACC Overview', fontsize='medium', append_time=True)

    db.save_figure(file_dir=file_dir_figure, file_name='example_DNS_ACC_GOCE_overview', dpi=100, append_time=False)
    db.show()
    
def test_goce_DNS_ACC_zoom():
    """Test GOCE DNS/ACC data product
    
    """
    dt_fr = datetime.datetime(2012, 5, 10, 20, 30)
    dt_to = datetime.datetime(2012, 5, 10, 21, 0)

    db = dashboards.TSDashboard(
        dt_fr=dt_fr, dt_to=dt_to, figure_config={'figsize': (8, 8)},
        timeline_extra_labels=['GEO_LAT', 'GEO_LON', 'APEX_LAT', 'APEX_LON', 'APEX_MLT',] 
        )

    ds = db.dock(datasource_contents=[
        'esa_eo', 'swarm', 'multimission', 'goce', 'dns_acc'], add_APEX=True, add_AACGM=True)

    panel_layouts = [
        [ds['rho_n']],
        [ds['SC_GEO_LAT']],
        [ds['SC_GEO_LON']],
        [ds['SC_GEO_LST']],
        [ds['FLAG']]
    ]

    db.set_layout(panel_layouts=panel_layouts)
    db.draw()
    db.add_title(title='GOCE DNS/ACC Zoom', fontsize='medium', append_time=True)
    
    db.save_figure(file_dir=file_dir_figure, file_name='example_DNS_ACC_GOCE_zoom', dpi=100, append_time=False)
    db.show()
    

def test_goce_WND_ACC_overview():
    """Test GOCE WND/ACC data product
    
    """
    dt_fr = datetime.datetime(2012, 5, 10, 12, 0)
    dt_to = datetime.datetime(2012, 5, 11, 12, 0)

    db = dashboards.TSDashboard(
        dt_fr=dt_fr, dt_to=dt_to, figure_config={'figsize': (8, 8)},
        )

    ds = db.dock(
        datasource_contents=[
            'esa_eo', 'swarm', 'multimission', 'goce', 
            'wnd_acc'                 
        ], 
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
    db.add_title(title='GOCE WND/ACC Overview', fontsize='medium', append_time=True)

    db.save_figure(file_dir=file_dir_figure, file_name='example_WND_ACC_GOCE_overview', dpi=100, append_time=False)
    db.show()
    
def test_goce_WND_ACC_zoom():
    """Test GOCE WND/ACC data product
    
    """
    dt_fr = datetime.datetime(2012, 5, 10, 20, 30)
    dt_to = datetime.datetime(2012, 5, 10, 21, 0)

    db = dashboards.TSDashboard(
        dt_fr=dt_fr, dt_to=dt_to, figure_config={'figsize': (8, 8)},
        timeline_extra_labels=['GEO_LAT', 'GEO_LON', 'APEX_LAT', 'APEX_LON', 'APEX_MLT',] 
        )

    ds = db.dock(datasource_contents=[
        'esa_eo', 'swarm', 'multimission', 'goce', 'wnd_acc'], add_APEX=True, add_AACGM=True)

    panel_layouts = [
        [ds['u_CT']],
        [ds['SC_GEO_LAT']],
        [ds['SC_GEO_LON']],
        [ds['SC_GEO_LST']],
        [ds['FLAG']]
    ]

    db.set_layout(panel_layouts=panel_layouts)
    db.draw()
    db.add_title(title='GOCE WND/ACC Zoom', fontsize='medium', append_time=True)
    
    db.save_figure(file_dir=file_dir_figure, file_name='example_WND_ACC_GOCE_zoom', dpi=100, append_time=False)
    db.show()
    
    
    
if __name__ == "__main__":
    # test_goce_DNS_ACC_overview()
    # test_goce_DNS_ACC_zoom()
    test_goce_WND_ACC_overview()
    test_goce_WND_ACC_zoom()
