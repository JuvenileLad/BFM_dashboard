
import pandas as pd
import os
import sys
from data_cleaning import clean_financial_statement
from analysis_execution import main as run_analysis

def setup_max():
    print("Processing Max Healthcare Financials...")
    
    # 1. Clean PL
    try:
        pl = clean_financial_statement("data_excel/Max Healthcare P&L.xlsx")
        print("PL Cleaned. Columns:", pl.columns)
        pl.to_csv("MAX_PL_CLEAN.csv")
        print("MAX_PL_CLEAN.csv created.")
    except Exception as e:
        print(f"Error processing PL: {e}")
        return

    # 2. Clean BS
    try:
        bs = clean_financial_statement("data_excel/Max Healthcare Balance Sheet.xlsx")
        bs.to_csv("MAX_BS_CLEAN.csv")
        print("MAX_BS_CLEAN.csv created.")
    except Exception as e:
        print(f"Error processing BS: {e}")
        return

    # 3. Clean CF
    try:
        cf = clean_financial_statement("data_excel/Max Healthcare Cash Flow.xlsx")
        cf.to_csv("MAX_CF_CLEAN.csv")
        print("MAX_CF_CLEAN.csv created.")
    except Exception as e:
        print(f"Error processing CF: {e}") 
        return

    # 4. Run Analysis
    print("Running Analysis Execution for MAX...")
    
    # Construct paths
    sys.argv = [
        "analysis_execution.py",
        "--pl", "MAX_PL_CLEAN.csv",
        "--bs", "MAX_BS_CLEAN.csv",
        "--cf", "MAX_CF_CLEAN.csv",
        "--prefix", "MAX",
        "--outdir", "outputs"
    ]
    
    try:
        run_analysis()
        print("Analysis Complete. Charts generated in outputs/MAX/")
    except Exception as e:
        print(f"Analysis Failed: {e}")

if __name__ == "__main__":
    setup_max()
