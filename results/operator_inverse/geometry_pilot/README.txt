Inverse magnetic design from target geometry
Source https://github.com/mohrezsayeh90-ai/Master_Magnetic/tree/639906f53a11934b3058fbbdb246e34a1dd001fd
From the repository root, install the repository dependencies and use the
original results/operator/checkpoint.pt. To rerun one case in a separate folder:
    PYTHONPATH=. python results/operator_inverse/geometry_pilot/geometric_pilot.py constant_left --output /tmp/master10-geometry-rerun
To check the archived independent replays with a finer integration step:
    PYTHONPATH=. python results/operator_inverse/geometry_pilot/verify_geo.py
Original cases: constant_left, source_switch, alternating, short_pulse.
New cases: constant_right, opposed_gaussian, frequency_sweep, triangular_drive,
prescribed_curve. The first four new target geometries come from independent
DOP853 integrations of distinct source commands. The prescribed curve is
given analytically in space and has no generating command. The same frozen
operator, two starting points, 85-iteration limit per start, and nominal
physical parameters apply. The .75 µm maximum-error threshold is the one
used in the original pilot.
Each NPZ contains shared axial grid z (dimensionless Z=z/D), x_target/x_nn/x_replay
(dimensionless X=x/R), replay and predicted_path ([X,Z]), time in tau=t/TS,
piecewise-linear control knot times in tau and controls [a_L,a_R], tau_hit (target
first arrival), and B_T (two components in tesla along the independent replay).
Time/field arrays extend to the fitting safety horizon. Crop to tau_hit to show
only the designed traversal. The target clock and source commands are excluded
from the optimizer inputs. The JSON files capture numerical metrics and termination.

Thesis figures and numerical cross-check
From the repository root, run:
    python results/operator_inverse/geometry_pilot/render.py  # original figures
    python results/operator_inverse/geometry_pilot/render_expanded.py  # nine cases
The axes use the dimensionless X=x/R, Z=z/D and tau=t/TS.
The field panels use Bx/BS and Bz/BS along the independent replay.
The summary CSV converts X and tau to micrometres and seconds, respectively.
The expanded plot uses transverse displacement and signed error in µm.
The companion command plot shows the two recovered dimensionless drive
amplitudes through first arrival. expanded_summary.csv includes the nine
cases, with errors, arrival times and optimizer termination. Plotting checks
the archived arrays and metrics without running the optimizer.
Frozen checkpoint SHA-256:
080b7e5dd76c98a75fca7f92cc4ec314907a7f7340c809b739b1e2eabc0e3133
