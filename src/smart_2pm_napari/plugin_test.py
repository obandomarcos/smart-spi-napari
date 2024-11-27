import napari
from widget._acquisition_widget import AcquisitionWidget, MainWidget

if __name__ == '__main__':
   
    viewer = napari.Viewer()

    acquisition_widget = MainWidget(viewer)

    viewer.window.add_dock_widget(acquisition_widget, name = 'smart-2pm-napari')

    napari.run()