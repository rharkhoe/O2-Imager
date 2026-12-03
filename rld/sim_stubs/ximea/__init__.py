"""Fake 'ximea' package used only in --simulate mode.

This shadows the real `ximea` python wrapper (and the XIMEA xiAPI SDK it
needs) so the app can run with no camera driver installed at all. See
xiapi.py for the simulated Camera/Image classes.
"""
