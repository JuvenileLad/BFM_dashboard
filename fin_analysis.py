from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable, Optional

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure


@dataclass(frozen=True)
class ColumnPick:
    name: str
    chosen: str


def _pick_first_existing_column(
    df: pd.DataFrame, candidates: Iterable[str], *, required: bool
) -> Optional[ColumnPick]:
    for col in candidates:
        if col in df.columns:
            return ColumnPick(name=col, chosen=col)
    if required:
        raise KeyError(
            "None of the required columns were found. Tried: "
            + ", ".join(map(str, candidates))
            + "\nAvailable columns: "
            + ", ".join(map(str, df.columns))
        )
    return None


def coerce_year_index(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize index to integer financial years without changing any values."""
    if "year" in df.columns:
        df = df.set_index("year")

    df = df.copy()
    idx = df.index

    if pd.api.types.is_datetime64_any_dtype(idx):
        years = pd.DatetimeIndex(idx).year
    # Fix: Numeric checks first to avoid 2021 -> 1970 (ns) conversion by to_datetime
    elif pd.api.types.is_numeric_dtype(idx):
        years = idx.astype(int)
    else:
        # Check if they are numeric strings
        years_num = pd.to_numeric(idx, errors="coerce")
        if years_num.notna().all():
             years = years_num.astype(int)
        else:
            parsed = pd.to_datetime(idx, errors="coerce", dayfirst=False)
            if parsed.notna().all():
                years = pd.DatetimeIndex(parsed).year
            else:
                years = pd.to_numeric(idx, errors="coerce")
                if years.isna().any():
                    raise ValueError(
                        "Could not parse the statement index as year or datetime. "
                        "Ensure the DataFrame has a 'year' column or a year-like index."
                    )
                years = years.astype(int)

    df.index = years
    df.index.name = "year"
    return df.sort_index()


def yoy_growth_pct(series: pd.Series) -> pd.Series:
    return series.pct_change() * 100.0


def safe_divide(numer: pd.Series, denom: pd.Series) -> pd.Series:
    denom = denom.replace(0, pd.NA)
    return numer / denom


def _latest_two_years(df: pd.DataFrame) -> tuple[int, int]:
    years = list(map(int, df.index))
    if len(years) < 2:
        raise ValueError("Need at least two financial years for YoY analysis.")
    return years[-2], years[-1]


def _insight_latest_trend(series: pd.Series, label: str, *, is_pct: bool = False) -> str:
    series = series.dropna()
    if series.empty:
        return f"{label}: insufficient data for trend commentary."

    start_year = int(series.index.min())
    end_year = int(series.index.max())

    start_val = float(series.loc[start_year])
    end_val = float(series.loc[end_year])

    prev_year = int(series.index[-2]) if len(series.index) >= 2 else None
    prev_val = float(series.loc[prev_year]) if prev_year is not None else None

    if is_pct:
        base = f"{label} moves from {start_val:.2f}% (FY{start_year}) to {end_val:.2f}% (FY{end_year})."
        if prev_year is not None:
            delta = end_val - prev_val
            fy_line = f"FY{prev_year} to FY{end_year}: changes by {delta:+.2f} pp."
        else:
            fy_line = "Latest-year change cannot be computed (only one year available)."
    else:
        base = f"{label} changes from {start_val:,.2f} (FY{start_year}) to {end_val:,.2f} (FY{end_year})."
        if prev_year is not None:
            pct = ((end_val / prev_val) - 1.0) * 100.0 if prev_val not in (0.0,) else float("nan")
            fy_line = f"FY{prev_year} to FY{end_year}: {pct:+.2f}% YoY."
        else:
            fy_line = "Latest-year YoY cannot be computed (only one year available)."

    return base + " " + fy_line


def make_trend_figure(df: pd.DataFrame, columns: list[str], title: str, ylabel: str) -> Figure:
    fig, ax = plt.subplots(figsize=(10, 5))
    for col in columns:
        ax.plot(df.index, df[col], marker="o", label=col)

    ax.set_title(title)
    ax.set_xlabel("Financial Year")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_trend(df: pd.DataFrame, columns: list[str], title: str, ylabel: str, outpath: str) -> None:
    fig = make_trend_figure(df, columns=columns, title=title, ylabel=ylabel)
    out_dir = os.path.dirname(outpath)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def income_statement_trends_and_margins(pl: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Figure]]:
    pl = coerce_year_index(pl)

    revenue_col = _pick_first_existing_column(pl, ["total_revenue"], required=True).chosen
    net_profit_col = _pick_first_existing_column(
        pl,
        ["profit/loss_for_the_period", "profit_for_the_period", "net_profit"],
        required=True,
    ).chosen

    eps_pick = _pick_first_existing_column(pl, ["basic_eps_(rs.)", "diluted_eps_(rs.)", "eps"], required=False)
    op_pick = _pick_first_existing_column(
        pl,
        [
            "operating_profit",
            "ebit",
            "pbit",
            "profit_before_interest_and_tax",
            "earnings_before_interest_and_tax",
        ],
        required=False,
    )

    out = pd.DataFrame(index=pl.index)
    out["revenue"] = pl[revenue_col]
    out["net_profit"] = pl[net_profit_col]
    if eps_pick is not None:
        out["eps"] = pl[eps_pick.chosen]
    if op_pick is not None:
        out["operating_profit"] = pl[op_pick.chosen]

    out["revenue_yoy_%"] = yoy_growth_pct(out["revenue"])
    out["net_profit_yoy_%"] = yoy_growth_pct(out["net_profit"])
    if "eps" in out.columns:
        out["eps_yoy_%"] = yoy_growth_pct(out["eps"])
    if "operating_profit" in out.columns:
        out["operating_profit_yoy_%"] = yoy_growth_pct(out["operating_profit"])

    out["net_profit_margin_%"] = safe_divide(out["net_profit"], out["revenue"]) * 100.0
    if "operating_profit" in out.columns:
        out["operating_margin_%"] = safe_divide(out["operating_profit"], out["revenue"]) * 100.0

    figures: dict[str, Figure] = {}
    trend_cols = ["revenue", "net_profit"] + (["eps"] if "eps" in out.columns else [])
    figures["income_trend"] = make_trend_figure(
        out,
        columns=trend_cols,
        title="LIC: Revenue, Net Profit, EPS (Trend)",
        ylabel="As per statement units",
    )
    figures["net_margin_trend"] = make_trend_figure(
        out,
        columns=["net_profit_margin_%"],
        title="LIC: Net Profit Margin (Trend)",
        ylabel="%",
    )
    if "operating_margin_%" in out.columns:
        figures["operating_margin_trend"] = make_trend_figure(
            out,
            columns=["operating_margin_%"],
            title="LIC: Operating Margin (Trend)",
            ylabel="%",
        )

    return out, figures


def generate_full_trend_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Calculates YoY growth for ALL numeric columns in the dataframe."""
    df = coerce_year_index(df)
    # Select only numeric columns
    numeric_df = df.select_dtypes(include=['number'])
    
    # Calculate YoY Growth
    trend_df = numeric_df.pct_change() * 100.0
    return trend_df


def generate_common_size_statement(pl: pd.DataFrame) -> pd.DataFrame:
    """Calculates Common Size (as % of Revenue) for KEY numeric columns only."""
    pl = coerce_year_index(pl)
    
    # Identify Revenue Column
    revenue_col_pick = _pick_first_existing_column(pl, ["total_revenue", "revenue"], required=False)
    
    if not revenue_col_pick:
         # Fallback: Try to find column with max value in the latest year, likely revenue
         numeric_df = pl.select_dtypes(include=['number'])
         if not numeric_df.empty:
             latest_idx = numeric_df.index.max()
             revenue_col = numeric_df.loc[latest_idx].idxmax()
         else:
             return pd.DataFrame()
    else:
        revenue_col = revenue_col_pick.chosen

    # Define key metrics to preserve (excluding Revenue itself which is just 100%)
    # We will search for columns matching these loose patterns
    target_metrics = {
        "Employee Expenses": ["employee", "benefit"],
        "Finance Costs": ["finance", "interest"],
        "Depreciation": ["depreciation", "amortisation"],
        "Other Expenses": ["other_expenses"],
        "Total Expenses": ["total_expenses"],
        "Profit Before Tax": ["profit/loss_before_tax", "pbt"],
        "Net Profit": ["profit/loss_for_the_period", "net_profit", "profit_after_tax"]
    }

    numeric_df = pl.select_dtypes(include=['number'])
    
    # Filter columns to only those that match our targets (plus revenue for calculation)
    selected_cols = []
    
    # Always include revenue first
    selected_cols.append(revenue_col)

    mapping = {} # Map original col name -> Clean display name

    for label, patterns in target_metrics.items():
        # Find best match for this metric
        for col in numeric_df.columns:
            if col == revenue_col: continue
            
            # Simple keyword matching
            col_lower = col.lower()
            if any(p in col_lower for p in patterns):
                selected_cols.append(col)
                mapping[col] = label
                break # Take first match for this category

    # Subset the dataframe
    # Use only unique columns in case of overlap, though our logic above tries to pick distinct ones
    # But let's strictly stick to the list we built
    subset_df = numeric_df[selected_cols].copy()

    # Calculate Common Size: (Item / Revenue) * 100
    common_size_df = subset_df.div(subset_df[revenue_col], axis=0) * 100.0
    
    # Rename columns for display
    # First, rename Revenue explicitly
    common_size_df.rename(columns={revenue_col: "Total Revenue (%)"}, inplace=True)
    
    # Rename others based on mapping
    common_size_df.rename(columns=mapping, inplace=True)

    return common_size_df


def balance_sheet_growth_and_leverage(bs: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Figure]]:
    bs = coerce_year_index(bs)

    assets_col = _pick_first_existing_column(bs, ["total_assets"], required=True).chosen
    equity_col = _pick_first_existing_column(
        bs,
        ["total_shareholders_funds", "shareholders_funds", "total_equity"],
        required=True,
    ).chosen

    noncurrent_liab = _pick_first_existing_column(bs, ["total_non-current_liabilities"], required=False)
    current_liab = _pick_first_existing_column(bs, ["total_current_liabilities"], required=False)
    current_assets = _pick_first_existing_column(bs, ["total_current_assets"], required=False)
    cash_eq = _pick_first_existing_column(bs, ["cash_and_cash_equivalents"], required=False)

    out = pd.DataFrame(index=bs.index)
    out["total_assets"] = bs[assets_col]
    out["shareholders_funds"] = bs[equity_col]

    if noncurrent_liab is not None and current_liab is not None:
        out["total_liabilities"] = bs[noncurrent_liab.chosen] + bs[current_liab.chosen]
    else:
        out["total_liabilities"] = out["total_assets"] - out["shareholders_funds"]

    out["assets_yoy_%"] = yoy_growth_pct(out["total_assets"])
    out["equity_yoy_%"] = yoy_growth_pct(out["shareholders_funds"])
    out["liabilities_yoy_%"] = yoy_growth_pct(out["total_liabilities"])

    out["debt_equity_proxy"] = safe_divide(out["total_liabilities"], out["shareholders_funds"])
    out["equity_ratio"] = safe_divide(out["shareholders_funds"], out["total_assets"])
    out["liabilities_to_assets"] = safe_divide(out["total_liabilities"], out["total_assets"])

    if current_assets is not None and current_liab is not None:
        out["current_ratio"] = safe_divide(bs[current_assets.chosen], bs[current_liab.chosen])
    if cash_eq is not None and current_liab is not None:
        out["cash_ratio"] = safe_divide(bs[cash_eq.chosen], bs[current_liab.chosen])

    figures: dict[str, Figure] = {}
    figures["balance_sheet_growth"] = make_trend_figure(
        out,
        columns=["total_assets", "shareholders_funds", "total_liabilities"],
        title="LIC: Assets, Equity, Liabilities (Trend)",
        ylabel="As per statement units",
    )
    figures["leverage_trend"] = make_trend_figure(
        out,
        columns=["debt_equity_proxy"],
        title="LIC: Liabilities-to-Equity (Proxy) (Trend)",
        ylabel="x",
    )
    figures["equity_ratio_trend"] = make_trend_figure(
        out.assign(equity_ratio_pct=out["equity_ratio"] * 100.0),
        columns=["equity_ratio_pct"],
        title="LIC: Equity Ratio (Trend)",
        ylabel="%",
    )

    if "current_ratio" in out.columns:
        figures["current_ratio_trend"] = make_trend_figure(
            out,
            columns=["current_ratio"],
            title="LIC: Current Ratio (Trend)",
            ylabel="x",
        )
    if "cash_ratio" in out.columns:
        figures["cash_ratio_trend"] = make_trend_figure(
            out,
            columns=["cash_ratio"],
            title="LIC: Cash Ratio (Trend)",
            ylabel="x",
        )

    return out, figures


def cash_flow_quality_analysis(cf: pd.DataFrame, *, net_profit_series: pd.Series) -> tuple[pd.DataFrame, dict[str, Figure]]:
    cf = coerce_year_index(cf)

    ocf_col = _pick_first_existing_column(
        cf,
        ["net_cashflow_from_operating_activities", "net_cash_from_operating_activities", "operating_cash_flow"],
        required=True,
    ).chosen
    inv_pick = _pick_first_existing_column(
        cf,
        ["net_cash_used_in_investing_activities", "net_cash_used_in_investing", "investing_cash_flow"],
        required=False,
    )
    fin_pick = _pick_first_existing_column(
        cf,
        ["net_cash_used_from_financing_activities", "net_cash_from_financing_activities", "financing_cash_flow"],
        required=False,
    )

    out = pd.DataFrame(index=cf.index)
    out["operating_cash_flow"] = cf[ocf_col]
    out["net_profit"] = net_profit_series.reindex(out.index)
    out["ocf_minus_profit"] = out["operating_cash_flow"] - out["net_profit"]
    out["ocf_to_profit"] = safe_divide(out["operating_cash_flow"], out["net_profit"])

    if inv_pick is not None:
        out["investing_cash_flow"] = cf[inv_pick.chosen]
    if fin_pick is not None:
        out["financing_cash_flow"] = cf[fin_pick.chosen]

    figures: dict[str, Figure] = {}
    figures["ocf_vs_profit"] = make_trend_figure(
        out.dropna(subset=["operating_cash_flow"]),
        columns=[c for c in ["operating_cash_flow", "net_profit"] if c in out.columns],
        title="LIC: Operating Cash Flow vs Net Profit (Trend)",
        ylabel="As per statement units",
    )
    figures["cash_conversion"] = make_trend_figure(
        out,
        columns=["ocf_to_profit"],
        title="LIC: Cash Conversion (OCF / Net Profit) (Trend)",
        ylabel="x",
    )
    if "investing_cash_flow" in out.columns or "financing_cash_flow" in out.columns:
        cols = [c for c in ["investing_cash_flow", "financing_cash_flow"] if c in out.columns]
        figures["investing_financing"] = make_trend_figure(
            out.dropna(subset=cols),
            columns=cols,
            title="LIC: Investing & Financing Cash Flows (Trend)",
            ylabel="As per statement units",
        )

    return out, figures


# Backwards-compatible aliases (keeps earlier names working if you used them elsewhere)
_coerce_year_index = coerce_year_index
_yoy_growth = yoy_growth_pct
_safe_div = safe_divide

