"""Stand-in for serial.tools.list_ports, used by usb_watcher.py to match a
USB device to its serial port. Reports one simulated Arduino RLD controller
so USBWatcher._add_serial_port_to_USB_info() finds a "match" the same way it
would for a real device."""

SIM_SERIAL_NUMBER = "SIMULATED_SERIAL_0001"
SIM_PORT_DEVICE = "SIM0"


class _FakePortInfo:
    def __init__(self, device, description, hwid, serial_number):
        self.device = device
        self.description = description
        self.hwid = hwid
        self.serial_number = serial_number


def comports():
    return [
        _FakePortInfo(
            device=SIM_PORT_DEVICE,
            description="Simulated Arduino Uno (RLD controller)",
            hwid="SIM",
            serial_number=SIM_SERIAL_NUMBER,
        )
    ]
