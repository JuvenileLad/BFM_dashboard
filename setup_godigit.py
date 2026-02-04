
import pandas as pd
import os
import sys
from data_cleaning import clean_financial_statement
from analysis_execution import main as run_analysis

def setup_godigit():
    print("Processing Go Digit Financials...")
    
    # 1. Clean PL
    try:
        pl = clean_financial_statement("data_excel/Go Digit General Insurance P&L.xlsx")
        print("PL Cleaned. Columns:", pl.columns)
        
        # Inject Manual EPS if not present or to overwrite ensuring accuracy
        # User provided: 2020: -0.24, 2021: -1.50, 2022: -3.55, 2023: 0.41, 2024: 2.08, 2025: 4.65 (Converted to year objects if needed)
        # Note: Index is likely Datetime or Int. 
        # clean_financial_statement uses parse_year which returns int.
        
        eps_data = {
            2020: -0.24,
            2021: -1.50,
            2022: -3.55,
            2023: 0.41,
            2024: 2.08,
            2025: 4.65
        }
        
        # Ensure we have the columns
        for col in ["basic_eps_(rs.)", "diluted_eps_(rs.)", "eps"]:
            if col not in pl.columns:
                pl[col] = float('nan')

        # Update EPS
        for idx in pl.index:
            # Try to match idx (year) to eps_data keys
            # idx could be int 2024 or datetime
            y = None
            try:
                if isinstance(idx, (int, float)):
                    y = int(idx)
                elif hasattr(idx, 'year'):
                    y = idx.year
                elif isinstance(idx, str) and idx.isdigit():
                    y = int(idx)
            except:
                pass
            
            if y in eps_data:
                val = eps_data[y]
                pl.loc[idx, "basic_eps_(rs.)"] = val
                pl.loc[idx, "diluted_eps_(rs.)"] = val
                pl.loc[idx, "eps"] = val

        pl.index.name = "year"
        pl.to_csv("GODIGIT_PL_CLEAN.csv")
        print("GODIGIT_PL_CLEAN.csv created with EPS updated.")
        
    except Exception as e:
        print(f"Error processing PL: {e}")
        # traceback.print_exc()
        return

    # 2. Clean BS
    try:
        bs = clean_financial_statement("data_excel/Go Digit General Insurance Balance Sheet.xlsx")
        bs.index.name = "year"
        bs.to_csv("GODIGIT_BS_CLEAN.csv")
        print("GODIGIT_BS_CLEAN.csv created.")
    except Exception as e:
        print(f"Error processing BS: {e}")

    # 3. Clean CF
    try:
        cf = clean_financial_statement("data_excel/Go Digit General Insurance Cash Flow.xlsx")
        
        # Check if it's actually a Balance Sheet (Duplicate file detection based on content)
        # cf is Years x Metrics.
        if "net_cash_from_operating_activities" not in cf.columns and ("equity_share_capital" in cf.columns or "total_share_capital" in cf.columns):
            print("WARNING: Cash Flow file appears to contain Balance Sheet data. Creating dummy Cash Flow data.")
            
            # Create a dummy DF with required columns (Metrics)
            # We want output to be Years x Metrics
            years = pl.index
            # Metrics expected by fin_analysis
            metrics = ["net_cash_from_operating_activities", "net_cash_from_investing_activities", "net_cash_from_financing_activities"]
            
            # Create DataFrame: Index=Years, Columns=Metrics
            cf = pd.DataFrame(0, index=years, columns=metrics)
            
        cf.index.name = "year"
        cf.to_csv("GODIGIT_CF_CLEAN.csv")
        print("GODIGIT_CF_CLEAN.csv created.")
    except Exception as e:
        print(f"Error processing CF: {e}") 
        # Fallback


    # 4. Run Analysis
    print("Running Analysis Execution for GODIGIT...")
    
    # We need to simulate command line arguments or call functions directly.
    # calling analysis execution as a subprocess is safer to avoid sys.argv conflicts or we can just mock sys.argv
    
    # Construct paths
    sys.argv = [
        "analysis_execution.py",
        "--pl", "GODIGIT_PL_CLEAN.csv",
        "--bs", "GODIGIT_BS_CLEAN.csv",
        "--cf", "GODIGIT_CF_CLEAN.csv",
        "--prefix", "GODIGIT",
        "--outdir", "outputs"
    ]
    
    try:
        run_analysis()
        print("Analysis Complete. Charts generated in outputs/GODIGIT/")
    except Exception as e:
        print(f"Analysis Failed: {e}")

if __name__ == "__main__":
    setup_godigit()
