# Operational Space Control

I implemented torque-level control for the end effector of a simulated seven-joint Forte arm. Adding a secondary posture objective kept the arm away from its joint limits and held maximum position error to **0.62 mm** during a 12-second circular tracking test.

[![The simulated arm tracks a circular path with null-space posture control](media/preview.gif)](media/null-space-posture-control.mp4)

## Run the standalone demo

The runnable demo includes an original seven-axis [MuJoCo model](assets/portfolio_arm.xml) and [analytic arm geometry](arm.py). It lets you run torque control with several compensation terms enabled or disabled. The benchmark farther down reports the earlier Forte runs.

From the repository root, create and activate a Python virtual environment, then install the dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

```bash
python control.py --task circle
python control.py --task circle --frequency 1.5 \
  --controllers full task-only no-velocity-bias no-feedforward no-gravity \
  --output runs/fast-tracking
python control.py --task hold --output runs/hold
```

The [control CLI](control.py) writes the reference and achieved tool poses, tracking errors, torque saturation, and joint-limit margin to a CSV. It also plots tracking error and the tool path. Use `--gain` and `--control-every` to test gain and update rate. MuJoCo advances the model at 2 ms per physics step.

## What I built

- Used inverse kinematics and joint-space proportional–derivative (PD) control as a baseline. Measured the steady-state position error with and without gravity compensation.
- Obtained joint-space inertia, gravity and velocity-dependent bias from MuJoCo. Built the task-space inertia and bias terms and used them with pose/velocity feedback and acceleration feedforward. Mapped the resulting wrench to joint torques with the Jacobian transpose.
- Applied secondary bias compensation and posture control using a dynamically consistent null-space projection. Checked that the projected torque produced negligible task-space acceleration in separate numerical tests.
- Compared controllers by tracking error, orientation error, peak torque, saturation and joint-limit margin. Tested damping ratio, control update rate, and the consequences of increasing gains at a slower update rate.

![Diagram of reference motion, feedback and feedforward, task-space wrench, and joint torque](media/method.png)

## Results

| Controller on a 12 s circular path | Median position error | Peak position error | Minimum joint-limit margin |
| --- | ---: | ---: | ---: |
| Task control only | 32.437 mm | 91.47 mm | −0.012 rad |
| Task control with null-space bias compensation | 0.614 mm | 44.13 mm | −0.014 rad |
| Task control with bias and posture control | 0.614 mm | **0.62 mm** | **+0.041 rad** |

The baseline joint PD controller settled **38.9 mm** from the stationary target. With gravity compensation, its final error rounded to **0.000 mm**. At a 0.5 Hz path frequency, omitting task-space gravity compensation increased median tracking error from 0.614 to 30.612 mm. With Jacobian-transpose PD alone, the median error was 424.325 mm and the torque command saturated on 99.9% of updates.

| Path frequency | Full control | Without velocity bias | Without acceleration feedforward |
| --- | ---: | ---: | ---: |
| 0.25 Hz | 0.310 mm | 0.320 mm | 0.665 mm |
| 0.50 Hz | 0.614 mm | 0.697 mm | 2.391 mm |
| 1.00 Hz | 1.192 mm | 1.782 mm | 8.725 mm |
| 2.00 Hz | 2.150 mm | 5.642 mm | 27.535 mm |

The frequency table shows median position error. At the selected gain, critical damping settled in about **0.286 s** without measurable overshoot in the step test. Raising gains at 25 Hz led to unstable tracking earlier than at 500 Hz. Across 20 random states, a separate finite-difference check of the Jacobian rate term had a maximum discrepancy of 6.37 × 10⁻¹⁰.

![Position error versus path frequency, and peak error across the posture ablation](media/benchmark.png)

![Measured overshoot and 2% settling time versus damping ratio](media/step-response.png)

[Tracking sweep (CSV)](tracking-sweep.csv) · [Posture ablation (CSV)](posture-ablation.csv) · [Step response (CSV)](step-response.csv) · [Gain and control-rate sweep (CSV)](control-rate-sweep.csv)

## Simulation gallery

![Forte arm in joint-space PD, posture-assisted tracking and a feedforward ablation](media/simulation-frames.png)

| Comparison | Replays |
| --- | --- |
| Fixed target | [Joint PD](media/joint-pd.mp4) · [Joint PD with gravity compensation](media/joint-pd-with-gravity-compensation.mp4) |
| Null-space control | [Early tracking without null-space control](media/early-tracking-without-null-space.mp4) · [Task control only](media/task-control-only.mp4) · [Bias compensation](media/null-space-bias-compensation.mp4) · [Posture control](media/null-space-posture-control.mp4) |
| Model terms at 0.5 Hz | [Full controller](media/full-control-half-hz.mp4) · [No task gravity compensation](media/no-task-gravity-half-hz.mp4) · [Jacobian-transpose PD](media/jacobian-transpose-pd-half-hz.mp4) |
| Motion terms at 2 Hz | [Full controller](media/full-control-two-hz.mp4) · [No velocity bias](media/no-velocity-bias-two-hz.mp4) · [No acceleration feedforward](media/no-acceleration-feedforward-two-hz.mp4) |

## Skills and tools

| Area | Demonstrated |
| --- | --- |
| Programming and simulation | Python, NumPy, MuJoCo, MJCF model integration, Jupyter/IPython, Matplotlib |
| Robot dynamics | Joint-space mass matrix, gravity and velocity-dependent bias, task-space inertia, Jacobian rate compensation, wrench-to-torque mapping |
| Feedback and control | IK + joint PD, operational-space control, acceleration feedforward, dynamically consistent null-space torque, posture regulation, torque and joint limits |
| Controls analysis | Damping ratio, overshoot, 2% settling time, update-rate effects, condition numbers, independent finite-difference checks |

I used the supplied Forte model and simulation infrastructure. The tracking and stability figures are measured for the simulator, paths and controller settings described above.

## Résumé summary

Implemented operational-space torque control and dynamically consistent posture control for a simulated seven-DOF arm, achieving **0.62 mm peak position error over 12 seconds** and benchmarking gravity, velocity and acceleration compensation.

## Related robotics projects

[Jacobians and Numerical Inverse Kinematics](https://github.com/ping58972/jacobians-and-numerical-inverse-kinematics) · [Dynamics Simulator](https://github.com/ping58972/dynamics-simulator)
