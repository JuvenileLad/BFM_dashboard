from __future__ import annotations

import argparse
import os

import pandas as pd

from fin_analysis import (
    balance_sheet_growth_and_leverage,
    cash_flow_quality_analysis,
    income_statement_trends_and_margins,
    generate_full_trend_analysis,
    generate_common_size_statement
)


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _save_figures(figures: dict, out_dir: str, name_map: dict[str, str] | None = None) -> None:
    _ensure_dir(out_dir)
    for key, fig in figures.items():
        filename = (name_map or {}).get(key, f"{key}.png")
        outpath = os.path.join(out_dir, filename)
        fig.savefig(outpath, dpi=150, bbox_inches="tight")
        try:
            fig.clf()
        except Exception:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Run financial analysis and write CSV/PNG outputs.")
    parser.add_argument("--pl", default="LIC_PL_CLEAN.csv")
    parser.add_argument("--bs", default="LIC_BS_CLEAN.csv")
    parser.add_argument("--cf", default="LIC_CF_CLEAN.csv")
    parser.add_argument("--outdir", default="outputs")
    parser.add_argument("--prefix", default="LIC", help="Company prefix for file naming (e.g. LIC, SBILIFE)")
    args = parser.parse_args()

    outdir = args.outdir
    # Ensure company specific folder exists if using structured dashboard approach
    # The dashboard expects outputs/{PREFIX}/...
    # But for backward compatibility let's just use outdir as provided, user can pass specific folders.
    _ensure_dir(outdir)
    
    # Also create a specific folder for the prefix if it looks like a root folder
    prefix_dir = os.path.join(outdir, args.prefix)
    _ensure_dir(prefix_dir)

    pl = pd.read_csv(args.pl, index_col="year")
    bs = pd.read_csv(args.bs, index_col="year")
    cf = pd.read_csv(args.cf, index_col="year")

    # 1. Standard Metrics
    income_metrics, income_figs = income_statement_trends_and_margins(pl)
    bs_metrics, bs_figs = balance_sheet_growth_and_leverage(bs)
    cf_metrics, cf_figs = cash_flow_quality_analysis(cf, net_profit_series=income_metrics["net_profit"])
    
    # 2. New CSV Requirements: Common Size & Trend Tables
    full_trend = generate_full_trend_analysis(pl)
    common_size = generate_common_size_statement(pl)

    # Save to Prefix Folder (Primary for Dashboard)
    income_metrics.to_csv(os.path.join(prefix_dir, "income_statement_metrics.csv"), index=True)
    bs_metrics.to_csv(os.path.join(prefix_dir, "balance_sheet_metrics.csv"), index=True)
    cf_metrics.to_csv(os.path.join(prefix_dir, "cash_flow_metrics.csv"), index=True)
    full_trend.to_csv(os.path.join(prefix_dir, "trend_analysis.csv"), index=True)
    common_size.to_csv(os.path.join(prefix_dir, "common_size.csv"), index=True)

    _save_figures(
        income_figs,
        prefix_dir,
        name_map={
            "income_trend": "income_trends.png",
            "net_margin_trend": "net_margin_trend.png",
            "operating_margin_trend": "operating_margin_trend.png",
        },
    )
    _save_figures(
        bs_figs,
        prefix_dir,
        name_map={
            "balance_sheet_growth": "balance_sheet_growth.png",
            "leverage_trend": "leverage_trend.png",
            "equity_ratio_trend": "equity_ratio_trend.png",
            "current_ratio_trend": "current_ratio_trend.png",
            "cash_ratio_trend": "cash_ratio_trend.png",
        },
    )
    _save_figures(
        cf_figs,
        prefix_dir,
        name_map={
            "ocf_vs_profit": "cashflow_vs_profit.png",
            "cash_conversion": "cash_conversion.png",
            "investing_financing": "investing_financing_cashflows.png",
        },
    )

    print("Wrote analysis files to:", prefix_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())