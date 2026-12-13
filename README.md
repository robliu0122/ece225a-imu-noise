# Testing the Noise Assumptions of Inertial Navigation on 111 Hours of Static IMU Data

ECE 225A (Probability and Statistics for Data Science), UC San Diego, Fall 2026. Zhen Hao Liu.

Kalman filters for inertial navigation assume that IMU noise is zero mean, Gaussian, white and
stationary, with a slowly wandering bias. This project tests each assumption on 111 hours of static
BMI160 data from the TUM VI benchmark, measures the Allan deviation, and checks whether the fitted
noise model predicts how fast a resting gyroscope's integrated angle drifts.

- Report: [`paper/main.pdf`](paper/main.pdf) (source `paper/main.tex`, bibliography `paper/refs.bib`)
- Code: [`code/IMU_noise_analysis.ipynb`](code/IMU_noise_analysis.ipynb), executed with all outputs.
  The same code is in `code/imu_noise_analysis.py`; `code/build_notebook.py` turns the script into the notebook.

## Folder layout
| Path | What it is |
|---|---|
| `code/download_tumvi_static.py` | Downloads the TUM VI static IMU file (5.1 GB) in chunks, checks its MD5, stores a compact copy |
| `code/imu_noise_analysis.py` | All analysis: segment tests, distribution shape, Allan deviation, drift check, EuRoC check |
| `code/IMU_noise_analysis.ipynb` | The notebook version, executed end to end |
| `figures/` | The four figures used in the paper (PDF) |
| `results/` | `results.json` with every number in the paper, LaTeX table rows, cached Allan deviation |
| `paper/` | LaTeX source and compiled PDF |
| `data/` | Not in the repository (about 2.8 GB). Created by the steps below |

## Reproduce
1. Python 3.12 with numpy, scipy, pandas, matplotlib, statsmodels, requests, nbformat, nbconvert.
2. `python code/download_tumvi_static.py` downloads the TUM VI file into `data/tumvi_static/`
   (about 2 minutes on a fast connection, needs about 3 GB of disk).
3. Optional, only for the EuRoC check in Section II-B: from the EuRoC record on the ETH Research
   Collection (link below), get `V1_02_medium.zip`, `V2_01_easy.zip` and `MH_01_easy.zip`
   (inside `vicon_room1.zip`, `vicon_room2.zip` and `machine_hall.zip`). For each sequence, copy
   `mav0/imu0/data.csv`, `mav0/imu0/sensor.yaml` and `mav0/state_groundtruth_estimate0/data.csv` to
   `data/euroc_probe/<sequence>/imu0_data.csv`, `imu0_sensor.yaml` and `groundtruth_data.csv`.
   Without these files the notebook skips that one cell.
4. Run `code/IMU_noise_analysis.ipynb` top to bottom (about 5 minutes, needs about 6 GB of RAM).
5. Compile `paper/main.tex` with pdflatex, bibtex, pdflatex, pdflatex.

## Data sources
- TUM VI benchmark, `dataset-calib-imu-static2`, https://cdn2.vision.in.tum.de/tumvi/imu_static/ (CC BY 4.0).
  D. Schubert et al., "The TUM VI Benchmark for Evaluating Visual-Inertial Odometry," IROS 2018.
- EuRoC MAV dataset, ETH Research Collection, https://doi.org/10.3929/ethz-b-000690084.
  M. Burri et al., "The EuRoC micro aerial vehicle datasets," IJRR 2016.
