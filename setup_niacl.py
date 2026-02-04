
import pandas as pd
import os
import sys
from data_cleaning import clean_financial_statement
from analysis_execution import main as run_analysis

def setup_niacl():
    print("Processing New India Assurance Financials...")
    
    # 1. Clean PL
    try:
        pl = clean_financial_statement("data_excel/New India Assurance Ltd P&L.csv")
        print("PL Cleaned. Columns:", pl.columns)
        
        # Save to CSV
        pl.to_csv("NIACL_PL_CLEAN.csv")
        print("NIACL_PL_CLEAN.csv created.")
    except Exception as e:
        print(f"Error processing PL: {e}")
        return

    # 2. Clean BS
    try:
        # Note the space in the filename
        bs = clean_financial_statement("data_excel/New India Assurance Balance Sheet .csv")
        bs.to_csv("NIACL_BS_CLEAN.csv")
        print("NIACL_BS_CLEAN.csv created.")
    except Exception as e:
        print(f"Error processing BS: {e}")
        return

    # 3. Clean CF
    try:
        cf = clean_financial_statement("data_excel/New India Assurance Ltd Cash Flow.csv")
        cf.to_csv("NIACL_CF_CLEAN.csv")
        print("NIACL_CF_CLEAN.csv created.")
    except Exception as e:
        print(f"Error processing CF: {e}") 
        return

    # 4. Run Analysis
    print("Running Analysis Execution for NIACL...")
    
    # Construct paths
    sys.argv = [
        "analysis_execution.py",
        "--pl", "NIACL_PL_CLEAN.csv",
        "--bs", "NIACL_BS_CLEAN.csv",
        "--cf", "NIACL_CF_CLEAN.csv",
        "--prefix", "NIACL",
        "--outdir", "outputs"
    ]
    
    try:
        run_analysis()
        print("Analysis Complete. Charts generated in outputs/NIACL/")
    except Exception as e:
        print(f"Analysis Failed: {e}")
        # traceback.print_exc()

if __name__ == "__main__":
    setup_niacl()
