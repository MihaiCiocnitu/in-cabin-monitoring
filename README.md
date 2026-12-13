# In-cabin monitoring: RGB + NIR + depth fusion

Master's thesis project (IDATA Master's programme, Politehnica University of Timișoara) and course project for Deep Neural Networks (RNP).

## Goal
Classify the occupant of each seat in a vehicle by comparing RGB, infrared (IR) and depth images, both individually and fused.

## Data
- SVIRO (synthetic, rear bench): https://sviro.kl.dfki.de
- TICaM (real, front seats): https://vizta-tof.kl.dfki.de

The data is not included in this repository (`data/` is listed in `.gitignore`).

## Structure
- `data/`: raw and processed data (local only)
- `notebooks/`: exploration and experiments
- `src/`: code (dataset, models, training)
