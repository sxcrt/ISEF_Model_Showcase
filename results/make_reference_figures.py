"""Generate the showcase figures from the archived reference outputs.

These figures only re-plot stored reference results; they do not run new
scientific calculations. Run from anywhere:

    python results/make_reference_figures.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "examples" / "outputs"
VALIDATION = ROOT / "results" / "validation"
FIGURES = ROOT / "results" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "figure.dpi": 160,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
    }
)

COLOURS = {
    "I": "#1f2937",
    "Q": "#1d4ed8",
    "U": "#047857",
    "V": "#b91c1c",
    "zero": "#6b7280",
    "critical": "#b45309",
}


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def figure_slab_stokes() -> None:
    result = _load(INPUTS / "end_to_end_result.json")
    syn = result["synthesis_result"]
    wave = np.asarray(syn["wavelength"]["values"], dtype=float)
    stokes = syn["stokes"]["values"]
    I = np.asarray(stokes["I"], dtype=float)
    Q = np.asarray(stokes["Q"], dtype=float)
    U = np.asarray(stokes["U"], dtype=float)
    V = np.asarray(stokes["V"], dtype=float)
    boundary_I = float(result["input_configuration"]["boundary_stokes"][0])

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(7.4, 6.0),
        sharex=True,
        gridspec_kw={"height_ratios": [1.15, 1.0]},
    )
    ax1.plot(wave, I / boundary_I, color=COLOURS["I"], lw=1.6)
    ax1.set_ylabel(r"Stokes $I / I_{\rm boundary}$")
    ax1.set_title("He I 10830 Å homogeneous-slab reference calculation (synthetic)")
    ax1.set_ylim(0.55, 1.03)

    for name, arr in [("Q", Q), ("U", U), ("V", V)]:
        ax2.plot(wave, 100.0 * arr / I, color=COLOURS[name], lw=1.3, label=name)
    ax2.axhline(0.0, color="#9ca3af", lw=0.8)
    ax2.set_xlabel("Vacuum wavelength (nm)")
    ax2.set_ylabel(r"Fractional polarization $S/I$ (%)")
    ax2.legend(ncol=3, loc="upper right")
    ax2.set_xlim(wave.min(), wave.max())

    fig.text(
        0.01,
        -0.01,
        "Reference slab: collimated unpolarized beam, B = 50 G along z, "
        "LOS = (60°, 0°), τ = 0.5, Doppler width 12 km s⁻¹, collision-free.",
        fontsize=8.5,
        color="#374151",
    )
    fig.savefig(FIGURES / "fig1_slab_stokes_spectrum.png")
    plt.close(fig)


def figure_hanle() -> None:
    p5 = _load(INPUTS / "radiation_alignment_reference.json")
    p6 = _load(INPUTS / "magnetic_collision_reference.json")
    cases = p5["results"]["hanle_field_scan"]["cases"]
    fields_G = np.asarray([c["B_G"] for c in cases], dtype=float)
    alignment = np.asarray([c["lower_alignment_K2_norm"] for c in cases], dtype=float)

    critical = None
    for item in p6["examples"]["hanle_field_strength_scan"][
        "critical_hanle_fields_reference_case"
    ]:
        if (
            item["term_key"] == "lower"
            and float(item["J"]) == 1.0
            and int(item["K"]) == 2
            and int(item["Q_abs"]) == 2
        ):
            critical = float(item["B_H_G"])

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(
        fields_G,
        alignment,
        marker="o",
        ms=6,
        lw=1.5,
        color="#1d4ed8",
        label=r"Lower-term $K=2$ alignment norm",
    )
    ax.axhline(
        alignment[0],
        color=COLOURS["zero"],
        ls="--",
        lw=1.0,
        label="Zero-field alignment (B = 0)",
    )
    if critical is not None:
        ax.axvline(
            critical,
            color=COLOURS["critical"],
            ls=":",
            lw=1.2,
            label=rf"Lower-level $K=2,Q=2$ critical field $B_H={critical:.2e}$ G",
        )
    ax.set_xscale("symlog", linthresh=1e-4)
    ax.set_xlim(-1.5e-5, 2500.0)
    ax.set_xlabel("Magnetic field magnitude |B| (G)")
    ax.set_ylabel(r"Atomic alignment $\|\rho^2_0\|$ (lower term)")
    ax.set_title("Hanle depolarization of the lower-term atomic alignment")
    ax.legend(loc="upper right", fontsize=8.5)
    fig.text(
        0.01,
        -0.02,
        "Collimated anisotropic beam at moderate field sweep; points are stored "
        "reference-suite results. Horizontal axis is symmetric-log.",
        fontsize=8.5,
        color="#374151",
    )
    fig.savefig(FIGURES / "fig2_hanle_alignment_vs_field.png")
    plt.close(fig)


def figure_zeeman() -> None:
    p6 = _load(INPUTS / "magnetic_collision_reference.json")
    zeeman = p6["examples"]["zeeman_weak_and_strong"]["cases"]

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.6))
    panels = [
        ("B_5e-05_T", "Weak-field regime: B = 0.5 G", axes[0]),
        ("B_0.1_T", "Strong-field regime: B = 1000 G", axes[1]),
    ]
    colour = {
        "sigma_minus": "#1d4ed8",
        "pi": "#374151",
        "sigma_plus": "#b91c1c",
    }
    label_text = {
        "sigma_minus": r"$\sigma^-$",
        "pi": r"$\pi$",
        "sigma_plus": r"$\sigma^+$",
    }
    for key, title, ax in panels:
        case = zeeman[key]
        aggregated: dict[tuple[float, str], float] = defaultdict(float)
        for comp in case["components"]:
            shift = round(float(comp["shift_exact_from_zero_field_transition_MHz"]), 3)
            aggregated[(shift, comp["component_label"])] += float(
                comp["line_strength_upper_sublevel_normalized"]
            )
        for (shift, pol), strength in aggregated.items():
            ax.vlines(
                shift,
                0.0,
                strength,
                color=colour[pol],
                lw=1.4,
                alpha=0.9,
            )
        ax.set_xlabel(
            "Exact field-dressed frequency shift from zero-field transition (MHz)"
        )
        ax.set_ylabel("Relative line strength")
        ax.set_title(title)
        ax.set_ylim(0.0, 1.28)
        handles = [
            plt.Line2D([0], [0], color=colour[k], lw=1.8, label=label_text[k])
            for k in ("sigma_minus", "pi", "sigma_plus")
        ]
        ax.legend(handles=handles, loc="upper right", ncol=3, fontsize=8.5)

    fig.suptitle(
        "Exact within-term field-dressed Zeeman components (He I 10830 Å)", y=1.01
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_zeeman_components.png")
    plt.close(fig)


def figure_hazel_benchmark() -> None:
    hazel = _load(VALIDATION / "hazel_comparison_stokes_synthesis.json")
    profiles = hazel["profiles"]
    wave = np.asarray(profiles["wavelength_air_nm"], dtype=float)
    ours = {k: np.asarray(v, dtype=float) for k, v in profiles["ours_SI"].items()}
    ref = {
        k: np.asarray(v, dtype=float) for k, v in profiles["hazel_converted_SI"].items()
    }
    peak = float(hazel["matched_synthesis_comparison"]["reference_peak_I"])
    components = hazel["matched_synthesis_comparison"]["components"]

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.8), sharex=True)
    for ax, name in zip(axes.ravel(), ["I", "Q", "U", "V"]):
        if name == "I":
            yscale, ylabel = 1.0, r"Stokes $I / I_{\rm peak}$"
        else:
            yscale = 1.0e3
            ylabel = rf"Stokes ${name} / I_{{\rm peak}}$ ($\times 10^{{-3}}$)"
        ax.plot(
            wave,
            ours[name] / peak * yscale,
            color=COLOURS[name],
            lw=1.4,
            label="This engine",
        )
        ax.plot(
            wave,
            ref[name] / peak * yscale,
            color=COLOURS[name],
            lw=1.0,
            ls="--",
            alpha=0.85,
            label="HAZEL 2.0 (matched)",
        )
        ax.set_title(
            rf"{name}  (max diff / peak $I$ = {components[name]['max_abs_difference_over_peak_I']:.2e})",
            fontsize=10,
        )
        ax.set_ylabel(ylabel)
        ax.ticklabel_format(axis="y", useOffset=False)
    axes[1, 0].set_xlabel("Air wavelength (nm)")
    axes[1, 1].set_xlabel("Air wavelength (nm)")
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle(
        "Matched effective two-term HAZEL benchmark (synthetic; not an exoplanet validation)",
        y=1.0,
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_hazel_matched_benchmark.png")
    plt.close(fig)


def main() -> None:
    figure_slab_stokes()
    figure_hanle()
    figure_zeeman()
    figure_hazel_benchmark()
    print(f"Wrote figures to {FIGURES}")


if __name__ == "__main__":
    main()
