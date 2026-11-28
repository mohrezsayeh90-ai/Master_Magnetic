"""Plot the nine geometry-design tests and audit the archived error metrics."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from render import PRED, REPLAY, R_UM, ROOT, TARGET, TIME_SCALE, check

CASES = (
    ("constant_left", "Constant left source"),
    ("source_switch", "Smooth source switch"),
    ("alternating", "Alternating sources"),
    ("short_pulse", "Short pulse"),
    ("constant_right", "Constant right source"),
    ("opposed_gaussian", "Gaussian pulse with bias"),
    ("frequency_sweep", "Frequency sweep"),
    ("triangular_drive", "Triangular drive"),
    ("prescribed_curve", "Prescribed spatial curve"),
)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(10, 9.6))
    grid = fig.add_gridspec(3, 3, left=.08, right=.98, bottom=.083, top=.88,
                           wspace=.40, hspace=.46)
    command_fig, command_axes = plt.subplots(3, 3, figsize=(9.2, 6.8), sharey=True,
                                             layout="constrained")
    command_fig.get_layout_engine().set(rect=(0, 0, 1, .89))
    rows = []
    for index, (case, title) in enumerate(CASES):
        record = json.loads((ROOT / "out" / f"{case}.json").read_text())
        with np.load(ROOT / "out" / f"{case}.npz", allow_pickle=False) as data:
            check(record, data)
            z = data["z"]
            target, prediction, replay = [R_UM * data[key] for key in
                                           ("x_target", "x_nn", "x_replay")]
            assert data["B_T"].shape == data["replay"].shape
            assert np.isfinite(data["B_T"]).all()
            hit = float(data["tau_hit"])
            knots = data["knots"]
            stop = np.r_[knots[knots < hit], hit]
            command_ax = command_axes.flat[index]
            for side, color in enumerate((PRED, REPLAY)):
                drive = np.interp(stop, knots, data["controls"][:, side])
                command_ax.plot(TIME_SCALE * stop, drive, color=color, lw=1.5)
            command_ax.axhline(0, color=".6", linewidth=.6)
            command_ax.grid(alpha=.2)
            command_ax.set_title(f"{chr(65 + index)}   {title}", loc="left", fontsize=10)
            command_ax.set_ylim(-.735, .735)
            command_ax.set_xlim(0, TIME_SCALE * hit)
        cell = grid[index // 3, index % 3].subgridspec(2, 1, height_ratios=[2, 1], hspace=.20)
        path = fig.add_subplot(cell[0])
        error = fig.add_subplot(cell[1], sharex=path)
        path.set_title(f"{chr(65 + index)}   {title}", loc="left", fontsize=10, weight="semibold")
        path.plot(z, target, color=TARGET, linewidth=2.1, alpha=.78)
        path.plot(z, prediction, color=PRED, linestyle="--", linewidth=1.1)
        path.plot(z, replay, color=REPLAY, linestyle=":", linewidth=1.35)
        path.tick_params(bottom=False, labelbottom=False)
        error.axhline(0, color=".55", linewidth=.65)
        error.plot(z, prediction - target, color=PRED, linestyle="--", linewidth=1.0)
        error.plot(z, replay - target, color=REPLAY, linewidth=1.0)
        error.set_xlim(z[0], z[-1])
        for axis in (path, error):
            axis.spines[["top", "right"]].set_visible(False)
            axis.yaxis.set_major_locator(MaxNLocator(3))
            axis.xaxis.set_major_locator(MaxNLocator(4))
            axis.ticklabel_format(axis="y", style="plain", useOffset=False)
            axis.grid(color="#ccd4dc", alpha=.50, linewidth=.6)
            axis.set_axisbelow(True)
        if index % 3 == 0:
            path.set_ylabel("Transverse x (µm)")
            error.set_ylabel("Error (µm)")
        maximum = R_UM * record["replay"]["max_X"]
        rows.append({
            "case": case, "target": title,
            "target_span_um": R_UM * record["transverse_span_X"],
            "prediction_rmse_um": R_UM * record["model"]["rmse_X"],
            "replay_rmse_um": R_UM * record["replay"]["rmse_X"],
            "replay_max_um": maximum,
            "arrival_s": record["time_s"],
            "peak_total_amplitude": record["peak_total_amplitude"],
            "within_0_75_um": record["pilot_pass"],
            "iterations": record["iterations"],
            "optimizer_converged": record["optimizer_converged"],
        })
        error.set_title(f"Max replay error {maximum:.3g} µm", loc="right", fontsize=7.5,
                        color=REPLAY, pad=1.5)
    fig.suptitle("Inverse magnetic design from nine target paths", x=.08, y=.982,
                 ha="left", weight="semibold", fontsize=17)
    fig.legend(handles=[
        Line2D([], [], color=TARGET, lw=2.1, label="Target geometry"),
        Line2D([], [], color=PRED, ls="--", label="Operator prediction"),
        Line2D([], [], color=REPLAY, ls=":", lw=1.7, label="Independent replay"),
    ], loc="upper left", bbox_to_anchor=(.073, .947), ncol=3, frameon=False)
    fig.supxlabel("Axial coordinate Z = z/D", y=.026)
    stem = ROOT / "figures" / "inverse-magnetic-nine-targets"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=420)
    plt.close(fig)
    command_fig.suptitle("Designed magnetic commands during independent replay", y=.985)
    command_fig.supxlabel("Time (s)")
    command_fig.supylabel("Dimensionless drive amplitude")
    command_fig.legend(handles=[
        Line2D([], [], color=PRED, label="Left source"),
        Line2D([], [], color=REPLAY, label="Right source"),
    ], loc="upper center", bbox_to_anchor=(.5, .951), ncol=2, frameon=False)
    command_fig.savefig(stem.with_name("inverse-magnetic-nine-commands.pdf"))
    plt.close(command_fig)
    with (ROOT / "expanded_summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
