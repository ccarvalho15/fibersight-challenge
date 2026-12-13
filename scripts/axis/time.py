from matplotlib import pyplot as plt
import numpy as np  # operações numéricas sobre arrays
import pandas as pd


def status(ok):
    return "TRUE" if ok else "WARNING"


def axis_time(tp, tt, et):
    # Intervalos de amostragem consecutivos, usados nas verificações de completude abaixo.

    dt = np.diff(tt)
    print(
        "Sampling interval (dt):\n"
        f"  min:    {dt.min():.3f} s\n"
        f"  median: {np.median(dt):.3f} s\n"
        f"  mean:   {dt.mean():.3f} s\n"
        f"  max:    {dt.max():.3f} s\n"
        f"  std:    {dt.std():.3f} s"
    )
    print(f"Strictly increasing timestamps: [{status(np.all(dt > 0))}]")
    print(
        f"No duplicate timestamps: [{status(len(np.unique(tt)) == len(tt))}]\n"
        f"  unique: {len(np.unique(tt))} of {len(tt)}"
    )
    print(
        f"No NaN counts: [{status(not np.isnan(tt).any() and not np.isnan(et).any())}]"
    )
    print(f"Trace and Electrical time base match: [{status(np.array_equal(tt, et))}]")
    print(f"Cube axis 1 matches timestamps: [{status(tp.shape[1] == len(tt))}]")

    # Um gap é qualquer intervalo superior a 1,5 vezes o intervalo mediano.
    print(f"Large gaps (dt > 1.5x median): {int(np.sum(dt > 1.5 * np.median(dt)))}")
    print(
        "Time range (Europe/Lisbon):\n"
        f"  start:    {pd.to_datetime(tt[0], unit='s', utc=True).tz_convert('Europe/Lisbon')}\n"
        f"  end:      {pd.to_datetime(tt[-1], unit='s', utc=True).tz_convert("Europe/Lisbon")}\n"
        f"  duration: {(tt[-1] - tt[0]) / 3600:.2f} h"
    )

    # Um bin do histograma por cada segundo inteiro no intervalo observado.
    bins = np.arange(np.floor(dt.min()) - 0.5, np.ceil(dt.max()) + 0.5 + 1, 1)
    fig, ax = plt.subplots(figsize=(13 / 2, 4.5))
    fig.suptitle(
        "Axis 1 - Time: sampling interval distribution", fontsize=13, fontweight="bold"
    )
    ax.hist(dt, bins=bins, color="tab:blue", edgecolor="black")
    ax.axvline(
        dt.mean(), color="tab:red", ls="--", lw=1.2, label=f"mean = {dt.mean():.1f} s"
    )
    ax.set_xlabel("Interval between consecutive samples, Δt (s)")
    ax.set_ylabel("Number of intervals")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plt.savefig("figures/axis_time.png", dpi=300, bbox_inches="tight")
    plt.show()
