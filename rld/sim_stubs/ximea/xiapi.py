"""
Simulated stand-in for `ximea.xiapi`, used in --simulate / RLD_SIMULATE=1
mode so the RLD software can be exercised without a real XIMEA camera or
its (proprietary, hardware-locked) xiAPI SDK installed.

Only the small subset of the real API actually used by RLD_manager.py and
main.py is implemented. `Camera.get_image()` fabricates a synthetic frame
each call, cycling through "window1", "window2", "dark" in the same order
`RLD.acquire_images()` requests them, so that the real
`RLD.calculate_average_lifetime()` (unmodified, in RLD_manager.py) produces
a plausible-looking lifetime image - similar in spirit to the O2 sensor
particle decays described in Schwendt & Kuhl, Analyst 2026
(https://doi.org/10.1039/D6AN00122J).

This is a physically-inspired stand-in for demo/testing purposes only, not
a calibrated instrument model.
"""

import time
import numpy as np

# --- synthetic sample -------------------------------------------------------
# A small, fixed "sample" with a spatially varying apparent lifetime (us) and
# excitation intensity, loosely mimicking an unevenly illuminated sensor
# particle dispersion / biofilm patch.
_H, _W = 300, 412
_DARK_LEVEL = 40.0  # constant background/offset counts (actinic light + dark counts) - kept well under 100

# Assumed timing (us) used only to generate believable synthetic counts.
# Matches the default settings.conf (delay_window1_us=2.5, delay_window2_us=22.5).
# If the user changes the delay sliders in the GUI, the *real* lifetime
# calculation in RLD_manager.py will use the new values, so the resulting
# simulated lifetime image will scale accordingly (it just won't be
# perfectly self-consistent with these fixed generator delays - fine for a
# functional test run, not meant to be a calibrated simulation).
_SIM_DELAY1_US = 2.5
_SIM_DELAY2_US = 22.5

# Optional override used by PRTLS (in --simulate mode) to make the whole
# frame track a single target lifetime instead of the default spatial map -
# see set_target_tau() below.
_TARGET_TAU = None


def set_target_tau(value):
    """None -> use the default spatially-varying sample. A number -> every
    pixel's lifetime is centred on that value (with a little texture/noise
    still layered on top so it doesn't look like a flat, obviously-fake
    image). Called by PRTLController in --simulate mode to drive the
    dark/light-cycle lifetime pattern described in its own code."""
    global _TARGET_TAU
    _TARGET_TAU = value


def _current_tau_map():
    if _TARGET_TAU is None:
        return _TAU_MAP
    yy, xx = np.mgrid[0:_H, 0:_W]
    texture = 1.5 * np.sin(xx / 22.0) * np.cos(yy / 22.0)
    return np.clip(_TARGET_TAU + texture, 1.0, 200.0)


def _build_maps():
    yy, xx = np.mgrid[0:_H, 0:_W]
    cx, cy = _W / 2.0, _H / 2.0
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    r_norm = r / r.max()
    # apparent lifetime map: ~12-62 us (leaves a little headroom inside the
    # requested 10-65 us so shot-noise-driven scatter in the derived
    # lifetime - inherent to keeping raw counts this low - only rarely
    # pushes past those bounds, rather than routinely)
    tau_map = 20 + 35 * (1 - r_norm) + 3 * np.sin(xx / 22.0) * np.cos(yy / 22.0)
    tau_map = np.clip(tau_map, 12, 62)
    # excitation intensity map: brighter in the middle, vignetted at edges -
    # scaled so the raw window1/window2 counts stay comfortably under 4000
    intensity_map = 3400 * np.exp(-1.6 * r_norm ** 2) + 100
    return tau_map, intensity_map


_TAU_MAP, _I0_MAP = _build_maps()
_RNG = np.random.default_rng()


class XI_Error(Exception):
    """Stand-in for ximea.xiapi.Xi_error."""
    pass


class Image:
    """Stand-in for ximea.xiapi.Image."""

    def __init__(self):
        self._data = np.zeros((_H, _W), dtype=np.uint16)

    def get_image_data_numpy(self, invert_rgb_order=False):
        return self._data.copy()


class Camera:
    """Stand-in for ximea.xiapi.Camera.

    Pretends exactly one camera is always available/connected, and fabricates
    synthetic window1/window2/dark frames on each get_image() call instead of
    talking to real hardware.
    """

    def __init__(self, dev_id=0):
        self.CAM_OPEN = False
        self._exposure_us = 20
        self._exposures_per_frame = 20
        self._frame_counter = 0
        self._is_color = False  # simulate a monochrome camera (simpler path)

    # --- device lifecycle ----------------------------------------------
    def get_number_devices(self):
        return 1  # a simulated camera is always "present"

    def open_device(self):
        time.sleep(0.3)  # mimic the small real-world delay of opening a device
        self.CAM_OPEN = True

    def open_device_by_SN(self, serial_number):
        self.open_device()

    def close_device(self):
        self.CAM_OPEN = False

    def is_isexist(self):
        return self.CAM_OPEN

    # --- settings (recorded where useful, otherwise no-ops) --------------
    def set_imgdataformat(self, fmt):
        self._img_format = fmt

    def set_exposure(self, us):
        self._exposure_us = us

    def get_exposure(self):
        return self._exposure_us

    def enable_bpc(self):
        pass

    def disable_bpc(self):
        pass

    def disable_aeag(self):
        pass

    def set_gammaY(self, value):
        pass

    def set_gammaC(self, value):
        pass

    def set_gpi_selector(self, value):
        pass

    def set_gpi_mode(self, value):
        pass

    def set_trigger_source(self, value):
        pass

    def set_trigger_selector(self, value):
        pass

    def set_exposure_burst_count(self, n):
        self._exposures_per_frame = n

    def set_gpo_selector(self, value):
        pass

    def set_gpo_mode(self, value):
        pass

    def is_iscolor(self):
        return self._is_color

    def disable_auto_wb(self):
        pass

    def set_binning_vertical_mode(self, value):
        pass

    def set_binning_horizontal_mode(self, value):
        pass

    def set_binning_vertical(self, value):
        pass

    def set_binning_horizontal(self, value):
        pass

    def get_device_name(self, buffer_size=256):
        return b"SIMULATED-XIMEA-CAM"

    def get_sensor_model_id(self):
        return 0

    # --- acquisition -----------------------------------------------------
    def start_acquisition(self):
        self._frame_counter = 0

    def stop_acquisition(self):
        pass

    def get_image(self, img, timeout=5000):
        """Fill `img` with a synthetic frame. Cycles window1 -> window2 ->
        dark -> window1 -> ... matching the order RLD.acquire_images() reads
        self.image_dict keys in."""
        channel = self._frame_counter % 3
        self._frame_counter += 1
        tau_map = _current_tau_map()

        if channel == 0:  # window1
            signal = _I0_MAP * np.exp(-_SIM_DELAY1_US / tau_map)
            frame = _DARK_LEVEL + signal
        elif channel == 1:  # window2
            signal = _I0_MAP * np.exp(-_SIM_DELAY2_US / tau_map)
            frame = _DARK_LEVEL + signal
        else:  # dark (no excitation pulse -> background only)
            frame = np.full((_H, _W), _DARK_LEVEL, dtype=np.float64)

        # shot noise + a little read noise for a realistic look
        noisy = _RNG.poisson(np.clip(frame, 0, None)).astype(np.float64)
        noisy += _RNG.normal(0, 2, frame.shape)
        img._data = np.clip(noisy, 0, 65535).astype(np.uint16)

        time.sleep(0.01)  # small delay so the GUI doesn't feel instantaneous

    def get_timestamp(self):
        return time.time_ns()
