
import pandas as pd
import os
import sys
from data_cleaning import clean_financial_statement
from analysis_execution import main as run_analysis

def setup_hdfclife():
    print("Processing HDFC Life Insurance Financials...")
    
    # Updated base directory per user instruction
    base_dir = "data_excel/"
    
    # 1. Clean PL
    try:
        pl = clean_financial_statement(os.path.join(base_dir, "HDFC Life Insurance Company P&L.xlsx"))
        print("PL Cleaned. Columns:", pl.columns)
        pl.to_csv("HDFCLIFE_PL_CLEAN.csv")
        print("HDFCLIFE_PL_CLEAN.csv created.")
    except Exception as e:
        print(f"Error processing PL: {e}")
        return

    # 2. Clean BS
    try:
        bs = clean_financial_statement(os.path.join(base_dir, "HDFC Life Insurance Company Balance Sheet.xlsx"))
        bs.to_csv("HDFCLIFE_BS_CLEAN.csv")
        print("HDFCLIFE_BS_CLEAN.csv created.")
    except Exception as e:
        print(f"Error processing BS: {e}")
        return

    # 3. Clean CF
    try:
        cf = clean_financial_statement(os.path.join(base_dir, "HDFC Life Insurance Company Cash Flow.xlsx"))
        cf.to_csv("HDFCLIFE_CF_CLEAN.csv")
        print("HDFCLIFE_CF_CLEAN.csv created.")
    except Exception as e:
        print(f"Error processing CF: {e}") 
        return

    # 4. Run Analysis
    print("Running Analysis Execution for HDFCLIFE...")
    
    # Construct paths
    sys.argv = [
        "analysis_execution.py",
        "--pl", "HDFCLIFE_PL_CLEAN.csv",
        "--bs", "HDFCLIFE_BS_CLEAN.csv",
        "--cf", "HDFCLIFE_CF_CLEAN.csv",
        "--prefix", "HDFCLIFE",
        "--outdir", "outputs"
    ]
    
    try:
        run_analysis()
        print("Analysis Complete. Charts generated in outputs/HDFCLIFE/")
    except Exception as e:
        print(f"Analysis Failed: {e}")

if __name__ == "__main__":
    setup_hdfclife()
