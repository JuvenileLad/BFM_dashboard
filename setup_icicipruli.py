
import pandas as pd
import os
import sys
from data_cleaning import clean_financial_statement
from analysis_execution import main as run_analysis

def setup_icicipruli():
    print("Processing ICICI Prudential Life Insurance Financials...")
    
    base_dir = "data_excel/"
    
    # 1. Clean PL
    try:
        pl = clean_financial_statement(os.path.join(base_dir, "ICICI Prudential Life Insurance P&L.csv"))
        print("PL Cleaned. Columns:", pl.columns)
        pl.to_csv("ICICIPRULI_PL_CLEAN.csv")
        print("ICICIPRULI_PL_CLEAN.csv created.")
    except Exception as e:
        print(f"Error processing PL: {e}")
        return

    # 2. Clean BS
    try:
        bs = clean_financial_statement(os.path.join(base_dir, "ICICI Prudential Life Insurance Balance Sheet.csv"))
        bs.to_csv("ICICIPRULI_BS_CLEAN.csv")
        print("ICICIPRULI_BS_CLEAN.csv created.")
    except Exception as e:
        print(f"Error processing BS: {e}")
        return

    # 3. Clean CF
    try:
        cf = clean_financial_statement(os.path.join(base_dir, "ICICI Prudential Life Insurance Cash Flow.csv"))
        cf.to_csv("ICICIPRULI_CF_CLEAN.csv")
        print("ICICIPRULI_CF_CLEAN.csv created.")
    except Exception as e:
        print(f"Error processing CF: {e}") 
        return

    # 4. Run Analysis
    print("Running Analysis Execution for ICICIPRULI...")
    
    # Construct paths
    sys.argv = [
        "analysis_execution.py",
        "--pl", "ICICIPRULI_PL_CLEAN.csv",
        "--bs", "ICICIPRULI_BS_CLEAN.csv",
        "--cf", "ICICIPRULI_CF_CLEAN.csv",
        "--prefix", "ICICIPRULI",
        "--outdir", "outputs"
    ]
    
    try:
        run_analysis()
        print("Analysis Complete. Charts generated in outputs/ICICIPRULI/")
    except Exception as e:
        print(f"Analysis Failed: {e}")

if __name__ == "__main__":
    setup_icicipruli()
