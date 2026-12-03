# O2 Imager

**A graphical user interface for quantitative O2 imaging with the time-gated luminescence lifetime camera system of Schwendt & Kühl (based on Rousseau et al.), extended with lifetime-to-O2 calibration, timelapse imaging with actinic light control, and analysis of O2 rates, photosynthesis and respiration.**

The system consists of a XIMEA camera, an Arduino timing unit and a pulsed excitation light source. O2 Imager takes the data from raw camera frames to quantified O2 dynamics: acquisition of lifetime images, conversion of lifetime images to O2 images, timelapse imaging during light and dark cycles, and analysis of O2 rates. The imaging method (rapid lifetime determination with a dark frame for background subtraction) is described in Rousseau et al. and Schwendt & Kühl.

O2 Imager builds on the [software released with Schwendt & Kühl](https://github.com/MicroEnvironment/Lifetime-imaging-in-actinic-light), which is itself based on the original script of Rousseau et al. That software provides the graphical user interface for image acquisition and precise control of timings, including overlapping trigger pulses for camera and light source (e.g. for frame-straddling).

## Features

The program has four tabs:

| Tab | Purpose |
|---|---|
| **Image Acquisition** | Acquire single lifetime measurements with the time-gating settings below. Shows the two time-gated windows, the dark frame and the decay time (lifetime) image, with adjustable contrast; measurements can be saved (optionally with the O2 image and calibration) and loaded again. |
| **O2 Calibration** | Import or enter calibration data (lifetime versus O2), fit the two-site model (or enter its parameters directly), and convert lifetime images into O2 concentration images. |
| **Timelapse Imaging** | Run automated sequences of lifetime/O2 imaging with dark and light cycles and actinic light control. Shows lifetime/O2 and rate images, lets you draw ROIs and plots their mean values and rates live. Previously saved images can be imported for processing (e.g. adding an O2 calibration afterwards). |
| **Timelapse Analysis** | Import saved timelapse data and quantify O2 dynamics (slopes, finite-difference rates, means, integrals) in selected windows, with bootstrapped uncertainties. |

In short, O2 Imager can

- control image acquisition with the camera, Arduino timing unit and the excitation light intensity,
- fit a calibration using the two-site model and use that to convert lifetime images to O2 concentration images,
- acquire timelapse series with user-defined dark and light cycles and control the actinic light source (currently supporting Schott KL2500),
- display and save rate images (the difference between two selected images divided by the time between them),
- draw ROIs (rectangle, ellipse, polygon or freehand) in the Timelapse Imaging tab, or import ROIs as mask images (e.g. exported from Fiji), and plot their mean lifetime/O2 and rates over time,
- extract O2 activity rates (the O2 rate in a light phase and in a dark phase, e.g. net photosynthesis and respiration), mean O2 concentration and cumulative O2 exposure from the O2 versus time profiles of the ROIs, with uncertainties estimated by bootstrapping.

## Requirements

Note: most code should be OS cross-platform compatible (Windows, Linux, macOS), but this is not fully tested yet. The underlying acquisition software was tested and works on Windows 11 and PiOS 64 bit on a Raspberry Pi 5 (make sure that `/sys/module/usbcore/parameters/usbfs_memory_mb` is set to 0).

### Hardware

- XIMEA xiC USB camera supporting the "multiple exposures in one frame" mode (currently implemented and tested: MC124MG-SY, MC050CG-SY)
- Arduino Uno rev 3
- Computer
- Sufficiently fast excitation light source that accepts TTL trigger signals. The wavelength depends on the indicator used. A 0-5 V analog modulation input is optional, to control the light intensity.
- Schott KL2500 LED (only for actinic light)
- DAC module (optional; DFRobot Gravity: I2C 12-Bit DAC Module used here)
- Cables (camera sync cable, USB, ...)

### Software

- This repository
- Python 3.10 or higher and the packages in `requirements.txt` (creating a virtual environment is recommended)
- XIMEA Python API
- Arduino IDE with the `digitalWriteFast` and `DFRobot_MCP4725` libraries

## Installation

1. Install the required software.
2. Flash `rld_controller.ino` onto the Arduino Uno Rev3 using the Arduino IDE.
3. Confirm that the XIMEA camera works with the XIMEA CamTool.
4. Install the Python packages: `pip install -r requirements.txt`

### Hardware connections

1. Connect GND of the XIMEA camera and GND of the excitation light source trigger input to any of the GND pins on the Arduino Uno Rev3.
2. Connect pin 9 of the Arduino Uno Rev3 to non-isolated GPIO 1 of the XIMEA camera.
3. Connect pin 10 of the Arduino Uno Rev3 to the trigger input of the excitation light source.
4. (Optional, for control of the excitation light intensity) Connect the DAC module to the Arduino board according to the manufacturer's instructions and set the address switch to 0x60.
5. (Optional, for actinic light control) Connect the Schott KL2500 to the PC via USB.

## User guide

### Start

1. Close all software that is connected to the camera or the microcontroller board.
2. Run `main.py` to start the program.
3. In the **Image Acquisition** tab, click the "Image τ" button to start an acquisition.

### Connection status

- ✅ Device connected and ready to use
- 🔌 Device found (connected to USB) but not connected to the imaging software
- ❌ Device not found

### Image Acquisition

Clicking **Image τ** runs one acquisition and shows Window 1, Window 2, the Dark Frame (background, subtracted from both windows) and the Decay Time image. The display range (contrast) of each window can be adjusted with sliders. Measurements are listed in the Measurements panel and can be saved (**Save Measurement**, optionally with **Auto save** and **Save O2 image**), loaded again (**Load Measurement**) or cleared. The decay time (lifetime) image can also be saved on its own, and the settings can be saved to and loaded from a file. ROIs are not drawn in this tab; they are drawn in the Timelapse Imaging tab.

A saved measurement contains the windows and dark images of every set, `lifetime_image.tif`, `timestamps.txt` and the settings used. If an O2 calibration is active and **Save O2 image** is ticked, `O2_image.tif` and `calibration_info.json` are saved as well.

### O2 Calibration

1. Enter the calibration data by hand, import a file with **Import File** (`.csv`, `.txt`, `.tsv` or `.dat`; the delimiter and an optional header row are detected automatically), or paste the data from a spreadsheet into the table. Rows can be added and removed.
2. Assign which column is the lifetime and which is the O2 value with the double-headed arrow between the column labels, and choose the O2 unit (% air saturation, µmol/L or hPa) by clicking the unit label.
3. Click **Fit Data** to fit the calibration model (τ0, K<sub>SV1</sub>, f<sub>1</sub>, K<sub>SV2</sub>) with a bounded non-linear least-squares fit (SciPy `curve_fit`). The fitted parameters and R² are shown and the Stern-Volmer plot shows data and fit. Alternatively, enter the parameters directly and click **Fit Parameters** to use them without any calibration data (no R² is then available).
4. The O2 Concentration Image shows the selected measurement converted pixel by pixel with the active calibration (the unit can be changed by clicking the unit label) and can be saved with **Save O2 image**.

The calibration model is the two-site Stern-Volmer model: τ/τ0 = f<sub>1</sub> / (1 + K<sub>SV1</sub>·[O2]) + f<sub>2</sub> / (1 + K<sub>SV2</sub>·[O2]), with f<sub>1</sub> + f<sub>2</sub> = 1, where site 1 is the dominant site (large f<sub>1</sub>) and site 2 the minor fraction. Entering K<sub>SV2</sub> = 0 with **Fit Parameters** gives a single-site-like quenching of the second fraction. The calibration used (formula, parameters, R²) is saved in `calibration_info.json`, and the calibration data points in `calibration_data.csv`, together with saved measurements and timelapse runs.

### Timelapse Imaging

1. Click **Add Measurement** to define a measurement: the order of the cycles (dark → light or light → dark, swapped by clicking the cycle labels), whether each cycle is used, the actinic light intensity of the light cycle, and for each cycle the interval (seconds, minutes or hours) and the number of acquisitions. Several measurements can be queued, and the whole sequence can be repeated several times.
2. Connect the actinic light source (Schott KL2500, via a serial port) in the **Actinic light source** panel; the light can also be switched on manually at a chosen level.
3. Choose a save folder and what to save: lifetime/O2 images, ROIs, plot data (tables and figures), and image stacks. Click **Start Sequence**. A countdown shows the time to the next acquisition, and while a light cycle is running the light bulb symbol is lit. Acquisitions can be added to or removed from a running sequence with the **+** and **-** buttons.
4. The Images panel shows the latest measurement as a lifetime or O2 image, next to a rate image (the difference between two selected measurements divided by the time between them). Sliders browse all acquisitions. ROIs (rectangle, ellipse, polygon or freehand) can be drawn on the images during or after a run, and the Plots panel shows for each ROI the mean lifetime/O2 and the rate for each measurement (the **Settings** button switches error bars (standard deviation) on or off, toggles the x-axis between time and measurement number, and sets the axis limits).
5. **Import for Processing** loads previously saved images (one sequence folder, or a folder with several) for browsing, ROI analysis and re-processing, for example to add an O2 calibration that was not available during the run. ROIs saved by the software (`roi_N_mask.tif`) or a binary mask image (e.g. `mask.tif`, as exported from Fiji) are imported with the images. The processed results can be saved again.

The actinic light intensity is set in permille (‰) of the maximum output of the lamp (0-1000 ‰; 500 ‰ is half of the maximum). It is a relative setting and is not calibrated to photon irradiance. The actinic light source is controlled via the USB connection to the computer (i.e. not through the microcontroller), which results in some timing jitter (tens of ms).

### Timelapse Analysis

1. Click **Import** and select the main folder of a saved timelapse run. The data of the whole run is loaded as "All Measurements" and the data of each individual measurement (a light or dark cycle) is loaded separately; choose a dataset in the **Measurement Data** dropdown to plot it (one trace per ROI) in the Mean Lifetime/O2 Plot.
2. Add draggable **windows** on the plot (for example one per light or dark phase) and calculate in each window the mean O2 concentration, the O2 activity rate (slope of O2 versus time, e.g. net photosynthesis in the light and respiration in the dark), the finite-difference O2 activity rate (rate of change at every data point) and the cumulative O2 exposure (area under the curve). Collect the results with **Add to O2 Activity Data**.
3. **Plot O2 Activity Data** shows the collected values for the different ROIs, windows and measurements in the O2 Activity Plot. Error bars, axis limits and, for this plot only, the x-axis label can be edited with **Settings**. **Save O2 Activity Data** writes the collected values (plotted and/or all) to tables.

Uncertainties are estimated by a block bootstrap over spatial blocks of the ROI, using the per-block values written by Timelapse Imaging (`lifetime_o2_blocks.csv`); they reflect how much a result depends on which parts of the ROI are included. They do not include the uncertainty of the calibration or the choice of window. Gross photosynthesis is not calculated in the software; it can be derived from the O2 activity data, e.g. as P<sub>gross</sub> = |net rate in light| + |respiration rate in dark|.

### Output files

| File | Content |
|---|---|
| `timestamps.txt` | Start and end time of each measurement (in every measurement folder). |
| `lifetime_image.tif`, `O2_image.tif` | Lifetime and (optional) O2 image of a measurement. |
| `lifetime_rate_image.tif`, `o2_rate_image.tif` | Rate images, in the measurement subfolders (timelapse). |
| `lifetime_stack.tif`, `o2_stack.tif`, `lifetime_rate_stack.tif`, `o2_rate_stack.tif` | Optional stacks of all images of a sequence (in the main folder) or of one measurement (in its subfolder). |
| `roi_N_mask.tif`, `roi_N.roi` | Mask and Fiji/ImageJ-compatible ROI file of each drawn ROI. |
| `calibration_info.json`, `calibration_data.csv` | The calibration used (model, parameters, R², data points). |
| `lifetime_vs_time_data.csv`, `o2_vs_time_data.csv`, plus `.png` plots | Mean and standard deviation of the lifetime/O2 of each ROI versus time. |
| `lifetime_o2_rate_plot_data.csv` | Lifetime/O2 and rate values of the ROIs (one row per ROI and measurement). |
| `lifetime_o2_blocks.csv` | Per-block ROI means used for the bootstrap uncertainties in Timelapse Analysis. |
| O2 activity data tables | Written by **Save O2 Activity Data** in Timelapse Analysis. |

### Simulation mode (no hardware)

To try the software without a camera or Arduino, start it with `python main.py --simulate` (or set `RLD_SIMULATE=1`). Simulated frames with plausible lifetimes are generated, so that the full acquisition, calibration and timelapse functions can be tested.

## Citation

If you use this software in your publication, please cite the O2 Imager publication (to be added) and the publication on which the imaging system is based:

Schwendt, G.; Kühl, M. Time-Domain Luminescence Lifetime Imaging with Oxygen Sensor Particles in the Presence of Actinic Light. *Analyst* **2026**, [VOLUME, PAGES, DOI].

The imaging method is described in:

Rousseau, G.; Pons, M.; Adelerhof, H.; Pellerin, N.; Giesbergen, M.; Carde, B.; Wolff, M.; Blanckaert, K.; Borisov, S. M.; Fond, B. Low-Cost CMOS-Based Luminescence Lifetime Imaging with Oxygen, Temperature and pH Sensors. *Sens. Actuators, B* **2026**, [VOLUME, PAGES, DOI].

## Third-party software

O2 Imager is built on the following open-source packages (see `requirements.txt` for the versions used). If you use O2 Imager in a publication, please also cite the packages that matter for your results, in particular NumPy, SciPy and Matplotlib.

| Package | Used for | License | Please cite |
|---|---|---|---|
| [PySide6](https://doc.qt.io/qtforpython-6/) (Qt for Python) | Graphical user interface | LGPLv3 / GPLv3 / commercial | – |
| [NumPy](https://numpy.org) | Array and image calculations | BSD-3-Clause | Harris, C. R. et al. Array Programming with NumPy. *Nature* **2020**, *585*, 357–362. https://doi.org/10.1038/s41586-020-2649-2 |
| [SciPy](https://scipy.org) | Non-linear least-squares fitting | BSD-3-Clause | Virtanen, P. et al. SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python. *Nat. Methods* **2020**, *17*, 261–272. https://doi.org/10.1038/s41592-019-0686-2 |
| [Matplotlib](https://matplotlib.org) | Plots and image display | Matplotlib license (PSF-based) | Hunter, J. D. Matplotlib: A 2D Graphics Environment. *Comput. Sci. Eng.* **2007**, *9* (3), 90–95. https://doi.org/10.1109/MCSE.2007.55 |
| [OpenCV](https://opencv.org) (`opencv-python`) | Image processing | Apache-2.0 (OpenCV), MIT (packaging) | Bradski, G. The OpenCV Library. *Dr. Dobb's Journal of Software Tools* **2000**. |
| [tifffile](https://github.com/cgohlke/tifffile) | Reading and writing TIFF images and stacks | BSD-3-Clause | – |
| [roifile](https://github.com/cgohlke/roifile) | Saving ROIs | BSD-3-Clause | – |
| [pyserial](https://github.com/pyserial/pyserial) | Communication with the Arduino | BSD-3-Clause | – |
| [usb-monitor](https://pypi.org/project/usb-monitor/) | Detecting USB devices | see package | – |
| XIMEA xiAPI | Camera control | Proprietary (XIMEA); not included in this repository | – |

The Arduino firmware uses the `digitalWriteFast` and `DFRobot_MCP4725` libraries, which are distributed under their own licenses.

## Use of AI assistance

Large parts of the O2 Imager graphical user interface (calibration, timelapse imaging and timelapse analysis tabs, and the simulation mode) were developed with the assistance of [Claude](https://www.anthropic.com/claude) (Anthropic), which wrote and revised code under the direction of the authors. The authors designed the functionality, tested the software, and are responsible for the code and its use.

## Contact

[Name, institution, e-mail]
