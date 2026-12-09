import datetime
import matplotlib.pyplot as plt
import numpy as np
import pathlib

import geospacelab.visualization.mpl.dashboards as dashboards

cwd = pathlib.Path(__file__).parent.resolve()
file_dir_figure = cwd / 'figures'
file_dir_figure.mkdir(parents=True, exist_ok=True)

def test_grace_DNS_ACC_overview():
    """Test GRACE DNS/ACC data product
    
    """
    dt_fr = datetime.datetime(2016, 3, 12, 0)
    dt_to = datetime.datetime(2016, 3, 18, 0)

    db = dashboards.TSDashboard(
        dt_fr=dt_fr, dt_to=dt_to, figure_config={'figsize': (8, 8)},
        )

    ds = db.dock(
        datasource_contents=[
            'esa_eo', 'swarm', 'multimission', 'grace', 
            'dns_acc'                 
        ], 
        sat_id='A',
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
    db.add_title(title='GRACE-{} DNS/ACC Overview'.format(ds.sat_id), fontsize='medium', append_time=True)

    db.save_figure(file_dir=file_dir_figure, file_name='example_DNS_ACC_GRACE-{}_overview'.format(ds.sat_id), dpi=100, append_time=False)
    db.show()
    
def test_grace_DNS_ACC_zoom():
    """Test GRACE DNS/ACC data product
    
    """
    dt_fr = datetime.datetime(2016, 3, 14, 20, 30)
    dt_to = datetime.datetime(2016, 3, 14, 21, 0)

    db = dashboards.TSDashboard(
        dt_fr=dt_fr, dt_to=dt_to, figure_config={'figsize': (8, 8)},
        timeline_extra_labels=['GEO_LAT', 'GEO_LON', 'APEX_LAT', 'APEX_LON', 'APEX_MLT',] 
        )

    ds = db.dock(datasource_contents=[
        'esa_eo', 'swarm', 'multimission', 'grace', 'dns_acc'], sat_id='A', add_APEX=True, add_AACGM=True)

    panel_layouts = [
        [ds['rho_n']],
        [ds['SC_GEO_LAT']],
        [ds['SC_GEO_LON']],
        [ds['SC_GEO_LST']],
        [ds['FLAG']]
    ]

    db.set_layout(panel_layouts=panel_layouts)
    db.draw()
    db.add_title(title='GRACE-{} DNS/ACC Zoom'.format(ds.sat_id), fontsize='medium', append_time=True)
    
    db.save_figure(file_dir=file_dir_figure, file_name='example_DNS_ACC_GRACE-{}_zoom'.format(ds.sat_id), dpi=100, append_time=False)
    db.show()
    

def test_grace_WND_ACC_overview():
    """Test GRACE WND/ACC data product
    
    """
    dt_fr = datetime.datetime(2016, 3, 12, 0)
    dt_to = datetime.datetime(2016, 3, 18, 0)

    db = dashboards.TSDashboard(
        dt_fr=dt_fr, dt_to=dt_to, figure_config={'figsize': (8, 8)},
        )

    ds = db.dock(
        datasource_contents=[
            'esa_eo', 'swarm', 'multimission', 'grace', 
            'wnd_acc'                 
        ], 
        sat_id='A',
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
    db.add_title(title='GRACE-{} WND/ACC Overview'.format(ds.sat_id), fontsize='medium', append_time=True)

    db.save_figure(file_dir=file_dir_figure, file_name='example_WND_ACC_GRACE-{}_overview'.format(ds.sat_id), dpi=100, append_time=False)
    db.show()
    
def test_grace_WND_ACC_zoom():
    """Test GRACE WND/ACC data product
    
    """
    dt_fr = datetime.datetime(2016, 3, 14, 20, 30)
    dt_to = datetime.datetime(2016, 3, 14, 21, 0)

    db = dashboards.TSDashboard(
        dt_fr=dt_fr, dt_to=dt_to, figure_config={'figsize': (8, 8)},
        timeline_extra_labels=['GEO_LAT', 'GEO_LON', 'APEX_LAT', 'APEX_LON', 'APEX_MLT',] 
        )

    ds = db.dock(datasource_contents=[
        'esa_eo', 'swarm', 'multimission', 'grace', 'wnd_acc'], sat_id='A', add_APEX=True, add_AACGM=True)

    panel_layouts = [
        [ds['u_CT']],
        [ds['SC_GEO_LAT']],
        [ds['SC_GEO_LON']],
        [ds['SC_GEO_LST']],
        [ds['FLAG']]
    ]

    db.set_layout(panel_layouts=panel_layouts)
    db.draw()
    db.add_title(title='GRACE-{} WND/ACC Zoom'.format(ds.sat_id), fontsize='medium', append_time=True)
    
    db.save_figure(file_dir=file_dir_figure, file_name='example_WND_ACC_GRACE-{}_zoom'.format(ds.sat_id), dpi=100, append_time=False)
    db.show()
    
    
    
if __name__ == "__main__":
    # test_grace_DNS_ACC_overview()
    # test_grace_DNS_ACC_zoom()
    # test_grace_WND_ACC_overview()
    test_grace_WND_ACC_zoom()
