import pandas as pd

def clean_financial_statement(file_path, output_csv=None):
    """
    Cleans a financial statement formatted with:
    - First column as line items
    - Year columns like 'Mar-25', 'Mar-24', etc.
    
    Returns a DataFrame with:
    - Rows = years (int)
    - Columns = clean financial metrics
    """

    # 1. Read file (CSV or Excel)
    if file_path.endswith(".csv"):
        df = pd.read_csv(file_path)
    else:
        df = pd.read_excel(file_path)

    # 2. Rename first column
    df.rename(columns={df.columns[0]: "line_item"}, inplace=True)

    # 3. Clean line item names
    df["line_item"] = (
        df["line_item"]
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace("&", "and")
        .str.replace(" ", "_")
    )

    df.set_index("line_item", inplace=True)

    # 4. Convert Mar-YY → YYYY
    def parse_year(col):
        # Handle Datetime objects (Excel often reads dates this way)
        if hasattr(col, 'year'):
            return int(col.year)
            
        if isinstance(col, str):
            col = col.strip()
            # Handle "Mar-25" or "Mar 25"
            if col.startswith("Mar") and ("-" in col or " " in col):
                # Split by space or dash
                parts = col.replace(" ", "-").split("-")
                # parts[1] is '25' -> 2025
                year_short = parts[1]
                if len(year_short) == 2:
                    return int("20" + year_short)
                try:
                    return int(year_short)
                except:
                     pass
            
            # Handle "'25" or "25" (common in some files)
            clean_col = col.replace("'", "").strip()
            if clean_col.isdigit() and len(clean_col) == 2:
                return int("20" + clean_col)
                
        return col

    df.columns = [parse_year(c) for c in df.columns]

    # Filter columns to only those that are integers (years)
    # This prevents 'src' vs 'int' comparison errors during sort_index
    valid_cols = [c for c in df.columns if isinstance(c, int)]
    df = df[valid_cols]

    # 5. Remove section headers & empty rows
    df = df.dropna(how="all")

    # 6. Convert all values to numeric
    df = df.apply(
        lambda col: (
            col.astype(str)
               .str.replace(",", "")
               .str.replace("—", "")
               .str.strip()
        ),
        axis=0
    )

    df = df.apply(pd.to_numeric, errors="coerce")

    # 7. Drop columns that failed conversion
    df = df.dropna(axis=1, how="all")

    # 8. Transpose → analysis-ready format
    df_clean = df.T
    df_clean.index.name = "year"

    # 9. Sort years (important for trends)
    df_clean = df_clean.sort_index()

    # 10. Save if required
    if output_csv:
        df_clean.to_csv(output_csv)

    return df_clean

if __name__ == "__main__":
    # pl = clean_financial_statement(
    #     "data_excel/LIC P&L.xlsx",
    #     output_csv="LIC_PL_CLEAN.csv"
    # )

    # bs = clean_financial_statement(
    #     "data_excel/LIC Balance Sheet.xlsx",
    #     output_csv="LIC_BS_CLEAN.csv"
    # )

    # cf = clean_financial_statement(
    #     "data_excel/LIC Cash Flow.xlsx",
    #     output_csv="LIC_CF_CLEAN.csv"
    # )


    # print(pl.index)   # should include 2025
    # print(bs.index)
    # print(cf.index)

    # pl.head()
    # bs.head()
    # cf.head()

    # post cleaning, sanity check - matching balance sheet
    try:
        bs = pd.read_csv("LIC_BS_CLEAN.csv", index_col="year")

        bs["calculated_liabilities"] = (
            bs["total_non-current_liabilities"] +
            bs["total_current_liabilities"] +
            bs["total_shareholders_funds"]
        )

        print((bs["calculated_liabilities"] - bs["total_capital_and_liabilities"]).abs().max())
    except FileNotFoundError:
        print("LIC_BS_CLEAN.csv not found, skipping sanity check.")

