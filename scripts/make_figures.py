"""Figures for the README and the Methods page (docs/figures/*.png, each with its numbers as CSV beside it).

Reads what the benchmark scripts wrote (docs/validation, data/cache/ctx_loo.npz), the catalogue's tiles
for the example tile, and the web example for the HiRISE figure:

    python scripts/make_figures.py --catalogue data/cache/mcc
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from PIL import Image  # noqa: E402

from marscrater.chronology import poisson_age  # noqa: E402
from marscrater.detect import detect_craters  # noqa: E402
from marscrater.features import candidate_features  # noqa: E402
from marscrater.render import Sun  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
VAL = ROOT / "docs" / "validation"
plt.rcParams.update(
    {
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "font.size": 11,
        "axes.titleweight": "bold",
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def save(fig: plt.Figure, name: str, header: list[str], rows: list[list]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    with (OUT / f"{name}.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote {name}.png")


def table1() -> None:
    rows = list(
        csv.DictReader(
            line
            for line in (ROOT / "data/reference/morgan2025_table1.csv").open()
            if not line.startswith("#")
        )
    )
    pub, ours, err, lo, hi = [], [], [], [], []
    for r in rows:
        a = poisson_age(int(r["n"]), float(r["d_min_m"]), float(r["d_max_m"]), float(r["area_km2"]))
        pub.append(float(r["age_ma"]))
        err.append(float(r["err_ma"]))
        ours.append(a.median_ma)
        lo.append(a.median_ma - a.lower_ma)
        hi.append(a.upper_ma - a.median_ma)
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.errorbar(
        pub,
        ours,
        xerr=err,
        yerr=[lo, hi],
        fmt="o",
        color="#c0562b",
        ecolor="#999",
        label="22 fits of Table 1",
    )
    ax.plot([1, 2000], [1, 2000], "k--", lw=1, label="1:1")
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Published model age (Ma)",
        ylabel="This package's Poisson age (Ma)",
        title="Morgan et al. (2025) Table 1: ages recomputed from the counts",
    )
    worst = max(abs(o / p - 1) for o, p in zip(ours, pub, strict=True))
    ax.text(0.04, 0.94, f"largest difference {100 * worst:.1f} %", transform=ax.transAxes)
    ax.legend(loc="lower right")
    save(
        fig,
        "table1_ages",
        ["region", "landform", "population", "fit", "published_ma", "ours_ma"],
        [
            [r["region"], r["landform"], r["population"], r["fit"], p, round(o, 3)]
            for r, p, o in zip(rows, pub, ours, strict=True)
        ],
    )


def ctx_pr(bench: dict) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    out = []
    for kind, c in (("clustered", "#1f6fb2"), ("expert", "#c0562b")):
        f = VAL / f"ctx/pr_stage2_{kind}.csv"
        a = np.loadtxt(f, delimiter=",", skiprows=1)
        ax.plot(
            a[:, 2],
            a[:, 1],
            color=c,
            lw=2,
            label=f"{kind} labels (n = {bench['totals'][kind][next(k for k in bench['totals'][kind] if k.startswith('n_ref'))]})",
        )
        p5 = bench["totals"][kind]["stage2_by_threshold"]["0.5"]
        ax.plot(p5["recall"], p5["precision"], "o", color=c, ms=9)
        out.append(
            [
                kind,
                p5["precision"],
                p5["recall"],
                bench["totals"][kind]["stage2_best_f1"],
                bench["totals"][kind]["stage1_only_best_f1"],
            ]
        )
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Recall",
        ylabel="Precision",
        title="CTX craters ≥ 100 m, each tile scored by a model that never saw it",
    )
    ax.plot([], [], "ko", label="probability 0.5")
    ax.legend(loc="lower left")
    save(
        fig,
        "ctx_precision_recall",
        ["labels", "precision_at_0.5", "recall_at_0.5", "best_f1", "stage1_only_best_f1"],
        out,
    )


def ctx_calibration(bench: dict) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    rows = []
    for kind, c, dx in (("clustered", "#1f6fb2", -0.02), ("expert", "#c0562b", 0.02)):
        cal = bench["totals"][kind]["calibration"]
        mid = [np.mean([float(x) for x in b["bin"].split("-")]) for b in cal]
        frac = [b["true_fraction"] for b in cal]
        ax.plot(np.array(mid) + dx, frac, "o-", color=c, label=kind)
        rows += [[kind, b["bin"], b["n"], b["true_fraction"]] for b in cal]
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Classifier probability (bin centre)",
        ylabel="Fraction that are craters",
        title="Calibration of the crater probability (leave one tile out)",
    )
    ax.legend()
    save(fig, "ctx_calibration", ["labels", "bin", "n", "true_fraction"], rows)


def ctx_counts(bench: dict) -> None:
    comp = bench["completeness"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    rows = []
    for ax, key in zip(axes, ("100-400 m", "200-800 m"), strict=True):
        t = comp["tiles"][key]
        h = np.array([v["human"] for v in t.values()])
        raw = np.array([v["auto_sum_p"] for v in t.values()])
        cor = np.array([v["auto_corrected"] for v in t.values()])
        ax.plot(
            h,
            raw,
            "o",
            mfc="none",
            color="#777",
            label=f"sum of probabilities (median {comp[key]['median_raw_over_human']:.2f} × human)",
        )
        ax.plot(
            h,
            cor,
            "o",
            color="#c0562b",
            label=f"corrected for completeness (median {comp[key]['median_corrected_over_human']:.2f} ×)",
        )
        lim = [min(h.min(), raw.min()) * 0.7, max(h.max(), cor.max()) * 1.4]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set(
            xscale="log",
            yscale="log",
            xlim=lim,
            ylim=lim,
            xlabel="Human count (six annotators, clustered)",
            ylabel="Automatic count",
            title=f"Craters {key} per 25 km tile",
        )
        ax.legend(loc="upper left", fontsize=9)
        rows += [[key, n, v["human"], v["auto_sum_p"], v["auto_corrected"]] for n, v in t.items()]
    fig.suptitle(
        "Automatic against human crater counts on CTX tiles the model never saw", fontweight="bold"
    )
    save(fig, "ctx_counts", ["range", "tile", "human", "auto_sum_p", "auto_corrected"], rows)


def humans() -> None:
    path = VAL / "ctx/humans.json"
    if not path.exists():
        return
    h = json.loads(path.read_text())
    fig, ax = plt.subplots(figsize=(10, 6.5))
    rows = []
    for i, (t, v) in enumerate(h["tiles"].items()):
        ann = [x["f1"] for k, x in v.items() if k.startswith("annotator")]
        ax.plot(
            [i] * len(ann),
            ann,
            "o",
            color="#1f6fb2",
            mfc="none",
            ms=9,
            label="one annotator" if i == 0 else None,
        )
        ax.plot(
            i,
            v["classifier, p >= 0.5"]["f1"],
            "*",
            color="#c0562b",
            ms=16,
            label="classifier, p ≥ 0.5" if i == 0 else None,
        )
        ax.plot(
            i,
            v["clustered (six annotators)"]["f1"],
            "s",
            color="#444",
            ms=8,
            label="six annotators clustered" if i == 0 else None,
        )
        rows += [[t, k, x.get("f1", ""), x["count_ratio"]] for k, x in v.items()]
    ax.set_xticks(range(len(h["tiles"])), list(h["tiles"]))
    ax.set(
        ylim=(0, 1),
        ylabel="F1 against the expert's marks",
        xlabel="CTX tile",
        title=f"Matching an expert: annotators and the classifier, craters ≥ {h['d_eval_m']:g} m",
    )
    ax.legend(loc="lower left")
    save(fig, "ctx_vs_annotators", ["tile", "who", "f1", "count_over_expert"], rows)


def ctx_tile(catalogue: Path, tile: str = "MC11E-L") -> None:
    loo = np.load(ROOT / "data/cache/ctx_loo.npz")
    img = np.asarray(Image.open(catalogue / "data/tifs" / f"{tile}.tif"), dtype=float)
    img = np.where(img == -32768, np.nan, img)
    sys_path = __import__("sys").path
    sys_path.insert(0, str(ROOT / "scripts"))
    from ctx_benchmark import read_boxes  # noqa: PLC0415

    ref = read_boxes(catalogue / "data/annotations/expert" / f"{tile}.xml")
    r0, c0, n = 600, 600, 800
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.8))
    lo, hi = np.nanpercentile(img, [1, 99])
    rows = []
    for ax, title in zip(
        axes,
        ("Expert's marks (D ≥ 100 m)", "Classifier, leave one tile out (p ≥ 0.5)"),
        strict=True,
    ):
        ax.imshow(img[r0 : r0 + n, c0 : c0 + n], cmap="gray", vmin=lo, vmax=hi)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    for r, c, d in zip(ref.row, ref.col, ref.diameter_m, strict=True):
        if d >= 100 and r0 <= r < r0 + n and c0 <= c < c0 + n:
            axes[0].add_patch(
                Circle((c - c0, r - r0), d / 2 / 12.5, fill=False, color="#4ade80", lw=1.3)
            )
            rows.append(["expert", r, c, d, ""])
    d, p, rr, cc = (loo[f"{tile}__{k}"] for k in ("d", "p", "row", "col"))
    for r, c, dm, q in zip(rr, cc, d, p, strict=True):
        if q >= 0.5 and dm >= 100 and r0 <= r < r0 + n and c0 <= c < c0 + n:
            axes[1].add_patch(
                Circle(
                    (c - c0, r - r0), dm / 2 / 12.5, fill=False, color=plt.cm.autumn(1 - q), lw=1.3
                )
            )
            rows.append(["classifier", r, c, dm, round(float(q), 3)])
    fig.suptitle(
        f"CTX tile {tile} (12.5 m/pixel, 10 × 10 km shown; Francis et al. 2020)", fontweight="bold"
    )
    save(fig, "ctx_example_tile", ["who", "row", "col", "diameter_m", "probability"], rows)


def hirise_depth() -> None:
    fig, ax = plt.subplots(figsize=(8.5, 8))
    rows = []
    for obs, c in (("PSP_001410_2210", "#1f6fb2"), ("ESP_016287_2205", "#c0562b")):
        f = VAL / f"hirise/{obs}_RED_detections.csv"
        if not f.exists():
            continue
        a = [r for r in csv.DictReader(f.open()) if r["depth_ratio_dtm"] and r["depth_ratio_image"]]
        x = np.array([float(r["depth_ratio_dtm"]) for r in a])
        y = np.array([float(r["depth_ratio_image"]) for r in a])
        k = np.isfinite(x) & np.isfinite(y)
        j = json.loads((VAL / f"hirise/{obs}_RED.json").read_text())["depth_ratio"]
        ax.plot(
            x[k],
            y[k],
            "o",
            ms=4,
            alpha=0.6,
            color=c,
            label=f"{obs}: n = {j['n']}, r = {j['pearson_r']:.2f}, median image/DTM {j['median_ratio_image_over_dtm']:.2f}",
        )
        rows += [[obs, float(a_), float(b_)] for a_, b_ in zip(x[k], y[k], strict=True)]
    ax.plot([0, 0.25], [0, 0.25], "k--", lw=1, label="1:1")
    ax.axvline(0.1, color="#aaa", lw=0.8)
    ax.axvline(0.15, color="#aaa", lw=0.8)
    ax.set(
        xlim=(0, 0.25),
        ylim=(0, 0.25),
        xlabel="Depth / diameter from the HiRISE DTM",
        ylabel="Depth / diameter from the image (photoclinometry)",
        title="Crater depth from one image against stereo topography",
    )
    ax.legend(loc="upper left", fontsize=9)
    save(fig, "hirise_depth_ratio", ["observation", "dtm_depth_ratio", "image_depth_ratio"], rows)


def predict(model: dict, x: np.ndarray) -> float:
    raw = model["baseline"]
    for t in model["trees"]:
        i = 0
        while not t["leaf"][i]:
            v = x[t["feature"][i]]
            left = t["missingLeft"][i] if math.isnan(v) else v <= t["threshold"][i]
            i = t["left"][i] if left else t["right"][i]
        raw += t["value"][i]
    return 1 / (1 + math.exp(-raw))


def hirise_example() -> None:
    im = np.asarray(Image.open(ROOT / "web/examples/ESP_016287_2205_crop.png"), dtype=float)
    lbl = (ROOT / "web/examples/ESP_016287_2205_crop.lbl").read_text()
    val = {
        line.split("=")[0].strip(): line.split("=")[1].strip()
        for line in lbl.splitlines()
        if "=" in line
    }
    px = float(val["MAP_SCALE"])
    sun = Sun(
        float(val["INCIDENCE_ANGLE"]),
        (float(val["SUB_SOLAR_AZIMUTH"]) - float(val["NORTH_AZIMUTH"])) % 360,
    )
    dets = detect_craters(im, px, sun, d_min_m=30, d_max_m=600, threshold=0.3, snr_min=3.0)
    model = json.loads((ROOT / "web/models/ctx_stage2.json").read_text())
    rows = []
    for d in dets:
        p = predict(model, candidate_features(im, px, sun, d))
        rows.append(
            [
                round(d.row, 1),
                round(d.col, 1),
                round(d.diameter_m, 1),
                round(d.score, 3),
                round(p, 3),
            ]
        )
    fig, axes = plt.subplots(1, 2, figsize=(16, 8.6))
    n_s = sum(r[3] >= 0.5 for r in rows)
    n_p = sum(r[4] >= 0.5 for r in rows)
    titles = (
        f"Template score ≥ 0.5: {n_s} circles",
        f"CTX-trained classifier, p ≥ 0.5: {n_p} circles",
    )
    for k, (ax, title) in enumerate(zip(axes, titles, strict=True)):
        ax.imshow(im, cmap="gray")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        for r in rows:
            if (r[3] if k == 0 else r[4]) >= 0.5:
                ax.add_patch(
                    Circle((r[1], r[0]), r[2] / 2 / px, fill=False, lw=1.3, color="#ff8c2a")
                )
        a = math.radians(sun.azimuth_deg)  # from (0.9, 0.9) toward the sun; y runs north
        ax.annotate(
            "",
            xy=(0.9 + 0.07 * math.sin(a), 0.9 + 0.07 * math.cos(a)),
            xytext=(0.9, 0.9),
            xycoords="axes fraction",
            arrowprops={"arrowstyle": "->", "color": "#ffd34d", "lw": 2.5},
        )
    fig.suptitle(
        "HiRISE ESP_016287_2205, brain coral terrain (2 m/pixel, 2 × 2 km; arrow toward the sun). "
        "Morgan et al. (2025) Table 1 densities (0.08–0.30 per km² for craters ≥ 100 m) predict 0 to 2 craters ≥ 100 m here",
        fontweight="bold",
        fontsize=11,
    )
    save(
        fig,
        "hirise_example",
        ["row", "col", "diameter_m", "score", "ctx_classifier_probability"],
        rows,
    )


def _pr_curve(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    o = np.argsort(-p)
    tp = np.cumsum(y[o])
    return tp / max(y.sum(), 1), tp / np.arange(1, len(y) + 1)


def model_comparison() -> None:
    """Precision against recall of every model on people's labels, each image or scene scored by
    models that never saw its labels: CTX with and without the HiRISE browse and MESA's DEM,
    HiRISE with and without its stereo DTM."""
    from hirise_labels import _auc

    ctx_f, hi_f = VAL / "ctx_coral_scores.csv", VAL / "hirise_people_scores.csv"
    if not (ctx_f.exists() and hi_f.exists()):
        print("score files missing: run ctx_coral.py rank and hirise_labels.py rank")
        return
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    out = []
    panels = (
        (
            ctx_f,
            "CTX (5 m/px) on brain coral",
            (
                ("catalogue", "Catalogue-trained only", "#9a9a9a", "--"),
                ("first", "CTX image", "#1f6fb2", "-"),
                ("second", "HiRISE browse alone", "#7fb24a", "-"),
                ("both", "CTX + HiRISE browse", "#c0562b", "-"),
                ("with_mesa", "CTX + browse + MESA DEM", "#6a3d9a", ":"),
            ),
        ),
        (
            hi_f,
            "HiRISE (1–2 m/px)",
            (
                ("image", "Image", "#1f6fb2", "-"),
                ("image_dtm", "Image + stereo DTM", "#c0562b", "-"),
            ),
        ),
    )
    for ax, (f, title, models) in zip(axes, panels, strict=True):
        with f.open() as fh:
            rows = list(csv.DictReader(fh))
        y = np.array([int(r["label"]) for r in rows])
        for key, name, color, ls in models:
            p = np.array([float(r[key]) if r[key] else 0.0 for r in rows])
            rec, prec = _pr_curve(p, y)
            auc = _auc(p, y)
            ax.plot(rec, prec, color=color, ls=ls, lw=2.2, label=f"{name} (ROC area {auc:.2f})")
            out.append(
                [title, name, len(y), int(y.sum()), round(auc, 3), round(float(prec[49]), 3)]
            )
        ax.axhline(y.mean(), color="#bbbbbb", lw=1)
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1.02),
            xlabel="Recall (share of people's craters found)",
            ylabel="Precision (share of the ranked candidates that are craters)",
            title=f"{title}: {len(y)} labelled, {int(y.sum())} craters",
        )
        ax.legend(loc="lower left", fontsize=9.5)
    fig.suptitle("Crater classifiers on people's labels, each image held out", fontweight="bold")
    save(
        fig,
        "model_comparison",
        ["data", "model", "labelled", "craters", "roc_area", "precision_top_50"],
        out,
    )


def small_craters_latitude() -> None:
    """Density of the craters people marked on CTX per site (brain coral and the ground around it
    together) against latitude, one panel per diameter range, beside the freeze-thaw history of
    the climate model (share of the last 5 Myr with ground ice and a surface above 250 K, Laskar
    et al. 2004 obliquity; data/reference/freeze_thaw_history.csv). Colour: place; marker: the
    labelling round. CTX at 5 m per pixel: craters under 50 m (10 pixels) are not counted."""
    from scipy.stats import chi2

    f = VAL / "ctx_coral_counts.json"
    ft = ROOT / "data/reference/freeze_thaw_history.csv"
    if not (f.exists() and ft.exists()):
        print("ctx_coral_counts.json or freeze_thaw_history.csv missing")
        return
    r = json.loads(f.read_text())
    with ft.open() as fh:
        hist = list(csv.DictReader(line for line in fh if not line.startswith("#")))
    lat_h = np.array([float(h["lat"]) for h in hist])
    both = np.array([float(h["frac_both_5myr"]) for h in hist])
    bins = ["50-70 m", "70-105 m", "105-150 m", "150-300 m"]
    colours = {"Deuteronilus1_2": "#1f77b4", "Protonilus": "#d62728", "Erebus_Montes": "#2ca02c"}
    markers = {"kyle_round1": "o", "kyle_round2": "s"}
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    rows = []
    for ax, key in zip(axes.ravel(), bins, strict=True):
        for s_ in sorted(r["sites"], key=lambda x: x["lat_deg"]):
            a = s_["area_km2"]["brain_coral"] + s_["area_km2"]["around"]
            n = s_["marked"]["brain_coral"][key] + s_["marked"]["around"][key]
            lo = chi2.ppf(0.16, 2 * n) / 2 if n else 0.0  # Poisson 68 % interval (Garwood)
            hi = chi2.ppf(0.84, 2 * n + 2) / 2
            ax.errorbar(
                s_["lat_deg"],
                n / a,
                yerr=[[n / a - lo / a], [hi / a - n / a]],
                fmt=markers.get(s_["labelling_round"], "^"),
                color=colours.get(s_["place"], "0.3"),
                ms=4 + a / 8,
                capsize=3,
            )
            rows.append(
                [
                    key,
                    s_["lat_deg"],
                    s_["place"],
                    s_["labelling_round"],
                    round(a, 2),
                    n,
                    round(n / a, 4),
                    round(lo / a, 4),
                    round(hi / a, 4),
                ]
            )
        ax.set(title=f"{key[:-2]} m craters", ylabel="Craters marked per km²", xlim=(38, 43.2))
        tw = ax.twinx()
        k = (lat_h >= 38) & (lat_h <= 43.2)
        tw.step(lat_h[k], 100 * both[k], where="mid", color="0.5", ls="--")
        tw.set_ylabel("Freeze-thaw, last 5 Myr (%)", color="0.4")
    for ax in axes[1]:
        ax.set_xlabel("Latitude (°N)")
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=c, label=n.replace("1_2", ""))
        for n, c in colours.items()
        if any(s_["place"] == n for s_ in r["sites"])
    ]
    handles += [
        plt.Line2D(
            [], [], marker=m, ls="", color="0.3", label=f"labelled in {k.replace('kyle_', '')}"
        )
        for k, m in markers.items()
    ]
    handles.append(plt.Line2D([], [], color="0.5", ls="--", label="freeze-thaw (climate model)"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=9.5, frameon=False)
    fig.suptitle(
        "Craters marked on CTX per site against latitude (CTX 5 m/px: under 50 m not counted)",
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    save(
        fig,
        "small_craters_latitude",
        [
            "d_range",
            "lat_deg",
            "place",
            "round",
            "area_km2",
            "n",
            "per_km2",
            "per_km2_16",
            "per_km2_84",
        ],
        rows,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--catalogue", type=Path, default=ROOT / "data/cache/mcc")
    args = ap.parse_args(argv)
    bench = json.loads((VAL / "ctx/benchmark.json").read_text())
    table1()
    model_comparison()
    small_craters_latitude()
    ctx_pr(bench)
    ctx_calibration(bench)
    ctx_counts(bench)
    humans()
    hirise_depth()
    hirise_example()
    if (args.catalogue / "data/tifs").exists():
        ctx_tile(args.catalogue)
    else:
        print("catalogue not found: the example tile figure is skipped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
