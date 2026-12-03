"""
Simulated stand-in for `pyserial`, used in --simulate / RLD_SIMULATE=1 mode
so the RLD software can be exercised without a real Arduino RLD controller
attached.

Only the small subset actually used by main.py / RLD_manager.py is
implemented: opening a "port", writing the settings/acquire command bytes
(which the simulated camera in sim_stubs/ximea/xiapi.py ignores, since it
generates data on its own), and closing the connection.
"""


class SerialException(Exception):
    """Stand-in for serial.SerialException."""
    pass


class SerialTimeoutException(SerialException):
    """Stand-in for serial.SerialTimeoutException."""
    pass


class Serial:
    """Stand-in for serial.Serial.

    Pretends to be an always-open connection to the Arduino RLD controller.
    Writes (settings string, "A\\n" acquire command) are accepted and
    discarded - the simulated camera fabricates frames on its own timeline,
    so no reply protocol needs to be emulated.
    """

    def __init__(self, port=None, baudrate=9600, timeout=None, *args, **kwargs):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.is_open = True

    def write(self, data):
        return len(data) if data else 0

    def read(self, size=1):
        return b""

    def readline(self):
        return b""

    @property
    def in_waiting(self):
        return 0

    def flush(self):
        pass

    def close(self):
        self.is_open = False
