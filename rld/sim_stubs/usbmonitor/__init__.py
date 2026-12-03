"""
Simulated stand-in for `usbmonitor`, used in --simulate / RLD_SIMULATE=1
mode so USBWatcher (usb_watcher.py, unmodified) can run without needing to
enumerate real USB devices.

Reports one simulated Arduino controller and one simulated XIMEA camera as
present from the start. No USB hot-plug events are simulated (start_monitoring
just returns), which is fine for a functional test run of the GUI/pipeline.
"""

from .attributes import ID_VENDOR_ID, ID_MODEL, ID_MODEL_ID, ID_SERIAL

# Must match SIM_SERIAL_NUMBER in sim_stubs/serial/tools/list_ports.py, so
# USBWatcher._add_serial_port_to_USB_info() can "find" the matching port.
SIM_SERIAL_NUMBER = "SIMULATED_SERIAL_0001"


class USBMonitor:
    def __init__(self, filter_devices=None):
        self._devices = {
            "sim-controller-0": {
                ID_VENDOR_ID: "2341",  # matches USBWatcher.ARDUINO_VID
                ID_MODEL: "Simulated Arduino Uno",
                ID_MODEL_ID: "0043",
                ID_SERIAL: SIM_SERIAL_NUMBER,
            },
            "sim-camera-0": {
                ID_VENDOR_ID: "20F7",  # matches USBWatcher.XIMEA_VID
                ID_MODEL: "Simulated XIMEA Camera",
                ID_MODEL_ID: "0000",
                ID_SERIAL: "SIMULATED_CAM_0001",
            },
        }

    def get_available_devices(self):
        return dict(self._devices)

    def start_monitoring(self, on_connect=None, on_disconnect=None):
        # No hot-plug simulation: the simulated devices are already present
        # from __init__, so there is nothing to watch for.
        pass

    def stop_monitoring(self):
        pass
