#!/usr/bin/env python3
"""
fit_pangenome_growth.py

Fit Heaps'-law models to a panacus growth table (TSV):

  Cumulative growth:   P(N)  = k1 * N^gamma
  New features/step:   dP(N) = k2 * N^(-alpha)     (as in panacus-visualize)

Prints the fitted parameters, standard errors, 95% confidence intervals, R²
and an open/closed pangenome interpretation. Can also write plots to a PDF,
with one page per growth column.

Examples
--------
  python fit_pangenome_growth.py growth.tsv
  python fit_pangenome_growth.py growth.tsv --pdf growth_fits.pdf --log
  python fit_pangenome_growth.py growth.tsv -c all --summary-tsv fits.tsv
  python fit_pangenome_growth.py growth.tsv -c 1,3 -s 4
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import OptimizeWarning, curve_fit


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------
def read_growth_table(path, skiprows):
    """Return (header_rows, numeric DataFrame)."""
    with open(path) as fh:
        lines = fh.read().splitlines()
    if len(lines) <= skiprows:
        raise ValueError(f"{path}: only {len(lines)} lines, but --skiprows={skiprows}")

    # Use tabs when the data are tab-separated; otherwise fall back to any whitespace
    tab = "\t" in lines[skiprows]
    header = [l.split("\t") if tab else l.split() for l in lines[:skiprows]]

    df = pd.read_csv(
        path,
        sep="\t" if tab else r"\s+",
        skiprows=skiprows,
        header=None,
        na_values=["NaN", "nan", ""],
        engine="c" if tab else "python",
    )
    df = df.apply(pd.to_numeric, errors="coerce")
    return header, df


def column_label(header, j):
    """Build a label such as 'coverage=1, quorum=0' from the header rows."""
    parts = []
    for row in header:
        if len(row) > j and row[0]:
            key = row[0].lstrip("#").strip()
            if key.lower() == "panacus":
                continue
            parts.append(f"{key}={row[j]}")
    return ", ".join(parts) or f"column {j}"


def parse_columns(spec, ncols):
    tokens = [t for s in spec for t in s.split(",") if t]
    if tokens == ["all"]:
        return list(range(1, ncols))
    cols = [int(t) for t in tokens]
    bad = [c for c in cols if not 1 <= c < ncols]
    if bad:
        sys.exit(f"Error: column(s) {bad} out of range; valid data columns are 1..{ncols - 1}")
    return cols


# --------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------
def power_fit(x, y, sign):
    """
    Fit y = k * x**(sign * e) on the original scale.
    sign=+1 gives the cumulative model (e = gamma); sign=-1 gives the
    new-feature model (e = alpha). A log-log linear fit supplies the
    starting values.
    """
    def model(n, k, e):
        return k * n ** (sign * e)

    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    p0 = [np.exp(intercept), sign * slope]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        popt, pcov = curve_fit(
            model, x, y, p0=p0,
            bounds=([0, -np.inf], [np.inf, np.inf]),
            maxfev=20_000,
        )

    perr = np.sqrt(np.diag(pcov))
    pred = model(x, *popt)
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    dof = len(x) - 2
    tcrit = stats.t.ppf(0.975, dof) if dof > 0 else np.inf

    return {
        "k": popt[0], "e": popt[1],
        "k_se": perr[0], "e_se": perr[1],
        "k_ci": (popt[0] - tcrit * perr[0], popt[0] + tcrit * perr[0]),
        "e_ci": (popt[1] - tcrit * perr[1], popt[1] + tcrit * perr[1]),
        "r2": 1 - ss_res / ss_tot if ss_tot > 0 else np.nan,
        "rmse": np.sqrt(ss_res / len(x)),
        "n": len(x),
        "model": model,
    }


def analyse_column(N, P):
    """Fit both models to one growth column."""
    valid = np.isfinite(N) & np.isfinite(P)
    N, P = N[valid], P[valid]
    order = np.argsort(N)
    N, P = N[order], P[order]

    # If the table has no usable N column, number the rows 1..n
    if len(N) and np.all(N == 0):
        N = np.arange(1, len(P) + 1, dtype=float)

    res = {"N_cum": None, "P_cum": None, "N_new": None, "new": None,
           "cum": None, "new_fit": None, "cum_err": None, "new_err": None,
           "n_new_excluded": 0}

    # Cumulative growth
    m = (N > 0) & (P > 0)
    res["N_cum"], res["P_cum"] = N[m], P[m]
    if m.sum() >= 2:
        try:
            res["cum"] = power_fit(N[m], P[m], +1)
        except (RuntimeError, ValueError) as e:
            res["cum_err"] = str(e)
    else:
        res["cum_err"] = "fewer than two positive cumulative values"

    # New features per step. Dividing by dN handles gaps in N.
    if len(N) >= 2:
        dN = np.diff(N)
        new = np.diff(P) / np.where(dN > 0, dN, np.nan)
        N_new = N[1:]
        res["N_new"], res["new"] = N_new, new
        ok = np.isfinite(new) & (new > 0) & (N_new > 0)
        res["n_new_excluded"] = int(np.isfinite(new).sum() - ok.sum())
        if ok.sum() >= 2:
            try:
                res["new_fit"] = power_fit(N_new[ok], new[ok], -1)
            except (RuntimeError, ValueError) as e:
                res["new_err"] = str(e)
        else:
            res["new_err"] = "fewer than two positive increments"
    else:
        res["new_err"] = "fewer than two data points"

    return res


def interpret(res):
    f = res["new_fit"]
    if f is None:
        return "NA"
    a, (lo, hi) = f["e"], f["e_ci"]
    verdict = "open" if a < 1 else "closed"
    note = "" if (hi < 1 or lo > 1) else " (95% CI includes 1: inconclusive)"
    return f"{verdict}{note}"


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def fmt_param(name, val, se, ci):
    return (f"    {name:<6}= {val:.4g} ± {se:.3g} (SE)"
            f"   95% CI [{ci[0]:.4g}, {ci[1]:.4g}]")


def print_report(j, label, res):
    print(f"\n=== Column {j}: {label} ===")

    c = res["cum"]
    print("  Cumulative growth   P(N) = k1 * N^gamma")
    if c:
        print(f"    points used: {c['n']}")
        print(fmt_param("k1", c["k"], c["k_se"], c["k_ci"]))
        print(fmt_param("gamma", c["e"], c["e_se"], c["e_ci"]))
        print(f"    R² = {c['r2']:.5f}   RMSE = {c['rmse']:.4g}")
    else:
        print(f"    fit failed: {res['cum_err']}")

    f = res["new_fit"]
    print("  New features/step   dP(N) = k2 * N^(-alpha)")
    if f:
        print(f"    points used: {f['n']}"
              f" ({res['n_new_excluded']} zero/negative increments excluded)")
        print(fmt_param("k2", f["k"], f["k_se"], f["k_ci"]))
        print(fmt_param("alpha", f["e"], f["e_se"], f["e_ci"]))
        print(f"    R² = {f['r2']:.5f}   RMSE = {f['rmse']:.4g}")
    else:
        print(f"    fit failed: {res['new_err']}")

    print(f"  Pangenome: {interpret(res)}   (alpha < 1 open, alpha > 1 closed)")


def summary_row(j, label, res):
    c, f = res["cum"] or {}, res["new_fit"] or {}
    return {
        "column": j, "label": label,
        "n_cum": c.get("n"), "k1": c.get("k"), "k1_se": c.get("k_se"),
        "gamma": c.get("e"), "gamma_se": c.get("e_se"), "r2_cum": c.get("r2"),
        "n_new": f.get("n"), "k2": f.get("k"), "k2_se": f.get("k_se"),
        "alpha": f.get("e"), "alpha_se": f.get("e_se"), "r2_new": f.get("r2"),
        "pangenome": interpret(res),
    }


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------
def plot_column(res, title, log_scale):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    def line_x(x):
        return (np.geomspace(x.min(), x.max(), 300) if log_scale
                else np.linspace(x.min(), x.max(), 300))

    # Cumulative growth
    ax = axes[0]
    ax.scatter(res["N_cum"], res["P_cum"], color="black", s=20, label="Observed")
    c = res["cum"]
    if c:
        x = line_x(res["N_cum"])
        ax.plot(x, c["model"](x, c["k"], c["e"]), color="tab:blue",
                label=f"k₁N^γ: k₁={c['k']:.3g}, γ={c['e']:.3f}, R²={c['r2']:.3f}")
    ax.set(xlabel="Number of samples (N)", ylabel="Cumulative growth",
           title="Cumulative growth")

    # New features per step
    ax = axes[1]
    if res["N_new"] is not None:
        ax.scatter(res["N_new"], res["new"], color="black", s=20,
                   label="Observed increments")
    f = res["new_fit"]
    if f:
        pos = res["new"] > 0
        x = line_x(res["N_new"][pos])
        ax.plot(x, f["model"](x, f["k"], f["e"]), color="tab:orange",
                label=f"k₂N^-α: k₂={f['k']:.3g}, α={f['e']:.3f}, R²={f['r2']:.3f}")
    ax.set(xlabel="Number of samples (N)", ylabel="New features",
           title="New features per step")

    for ax in axes:
        if log_scale:
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=9)

    fig.suptitle(title)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(
        description="Fit Heaps'-law models to a panacus growth TSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("tsv", help="panacus growth table (TSV)")
    p.add_argument("-s", "--skiprows", type=int, default=4,
                   help="number of header lines before the numeric table")
    p.add_argument("-c", "--columns", nargs="+", default=["1"],
                   help="growth column(s) to fit (0-based; column 0 is N): "
                        "e.g. '1', '1 3', '1,3' or 'all'")
    p.add_argument("--pdf", metavar="FILE",
                   help="write plots to this PDF (one page per column)")
    p.add_argument("--log", action="store_true", help="use log-log axes in plots")
    p.add_argument("--summary-tsv", metavar="FILE",
                   help="also write the fitted parameters to a TSV")
    args = p.parse_args()

    if not Path(args.tsv).is_file():
        sys.exit(f"Error: input file not found: {args.tsv}")

    header, df = read_growth_table(args.tsv, args.skiprows)
    cols = parse_columns(args.columns, df.shape[1])
    N = df.iloc[:, 0].to_numpy(dtype=float)

    print(f"Input: {args.tsv}  ({len(df)} data rows, {df.shape[1] - 1} growth column(s))")

    results = []
    for j in cols:
        label = column_label(header, j)
        res = analyse_column(N, df.iloc[:, j].to_numpy(dtype=float))
        print_report(j, label, res)
        results.append((j, label, res))

    if args.summary_tsv:
        pd.DataFrame([summary_row(*r) for r in results]).to_csv(
            args.summary_tsv, sep="\t", index=False)
        print(f"\nSummary written to {args.summary_tsv}")

    if args.pdf:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages

        with PdfPages(args.pdf) as pdf:
            for j, label, res in results:
                fig = plot_column(res, f"{Path(args.tsv).name}: {label}", args.log)
                pdf.savefig(fig)
                plt.close(fig)
        print(f"Plots written to {args.pdf}")

    if any(r[2]["cum"] is None and r[2]["new_fit"] is None for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()

