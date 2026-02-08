import pandas as pd
import numpy as np

# Optimize for Intel Hardware (ARC GPU / CPU) where possible
try:
    from sklearnex import patch_sklearn
    patch_sklearn()
    print("Intel Optimized Scikit-Learn enabled.")
except ImportError:
    print("Intel Scikit-Learn Extension not found. Running in standard mode.")

import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, make_scorer
from datetime import datetime, timedelta
import os
import time
import warnings
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

# Configuration
COMPANIES = [
    {"label": "LIC of India (LICI.NS)", "value": "LICI.NS", "db_prefix": "LIC"},
    {"label": "New India Assurance (NIACL.NS)", "value": "NIACL.NS", "db_prefix": "NIACL"},
    {"label": "Max Healthcare (MAXHEALTH.NS)", "value": "MAXHEALTH.NS", "db_prefix": "MAX"},
    {"label": "HDFC Life Insurance (HDFCLIFE.NS)", "value": "HDFCLIFE.NS", "db_prefix": "HDFCLIFE"},
    {"label": "ICICI Prudential (ICICIPRULI.NS)", "value": "ICICIPRULI.NS", "db_prefix": "ICICIPRULI"},
    {"label": "Go Digit General Insurance (GODIGIT.NS)", "value": "GODIGIT.NS", "db_prefix": "GODIGIT"},
]

OUTPUT_DIR = "outputs"

# --- CUTOFF DATE CONFIGURATION ---
# Set this to a date string (YYYY-MM-DD) to limit training and prediction up to that date.
# Examples: "2026-01-30" or None (for latest data)
CUTOFF_DATE = "2026-02-07" 

class LSTMAdapter:
    """Wrapper to make LSTM behave like an sklearn estimator."""
    def __init__(self, units=50, epochs=20, batch_size=32):
        self.units = units
        self.epochs = epochs
        self.batch_size = batch_size
        self.scaler = MinMaxScaler()
        self.y_scaler = MinMaxScaler()  # Added target scaler
        self.model = None

    def fit(self, X, y):
        # Scale Features
        X_scaled = self.scaler.fit_transform(X)
        
        # Scale Target (Critical for LSTM convergence on stock prices)
        y_reshaped = y.values.reshape(-1, 1)
        y_scaled = self.y_scaler.fit_transform(y_reshaped)
        
        # Reshape for LSTM: [samples, time steps, features]
        X_reshaped = X_scaled.reshape((X_scaled.shape[0], 1, X_scaled.shape[1]))
        
        # Build Model
        model = Sequential()
        model.add(Input(shape=(1, X_scaled.shape[1])))
        model.add(LSTM(self.units, activation='relu'))
        model.add(Dense(1))
        model.compile(optimizer='adam', loss='mse')
        
        model.fit(X_reshaped, y_scaled, epochs=self.epochs, batch_size=self.batch_size, verbose=0)
        self.model = model
        return self

    def predict(self, X):
        X_scaled = self.scaler.transform(X)
        X_reshaped = X_scaled.reshape((X_scaled.shape[0], 1, X_scaled.shape[1]))
        
        # Predict in scaled range
        pred_scaled = self.model.predict(X_reshaped, verbose=0)
        
        # Inverse transform to get actual prices
        pred = self.y_scaler.inverse_transform(pred_scaled)
        
        # DEBUG: Check if we are getting realistic values
        if np.mean(pred) < 10: 
            print(f"DEBUG: LSTM Output Suspiciously Low. Mean Pred: {np.mean(pred)}")
            
        return pred.flatten()

class StockPredictor:
    def __init__(self):
        self.random_state = 42
        # Note: we create fresh model instances per horizon to avoid state carry-over.
        self.model_names = [
            "Random Forest",
            "HistGradientBoosting",
            "LSTM",
        ]
        self.horizons = {
            "1_Day": 1,
            "1_Week": 7,
            "1_Month": 30
        }

    def _make_model(self, name: str):
        if name == "Random Forest":
            return RandomForestRegressor(
                n_estimators=400,
                random_state=self.random_state,
                n_jobs=-1,
            )
        if name == "HistGradientBoosting":
            return HistGradientBoostingRegressor(
                random_state=self.random_state,
                max_depth=6,
                learning_rate=0.08,
            )
        if name == "LSTM":
            return LSTMAdapter(epochs=40)
        raise ValueError(f"Unknown model: {name}")

    def _tune_model_for_mape(self, model_name: str, X_train: pd.DataFrame, y_train: pd.Series):
        """Tune key hyperparameters for 1D/7D horizons using TimeSeriesSplit and MAPE."""
        # LSTM tuning is out-of-scope here; keep deterministic defaults.
        if model_name == "LSTM":
            model = self._make_model(model_name)
            model.fit(X_train, y_train)
            return model

        base_model = self._make_model(model_name)

        # sklearn's MAPE is "lower is better"; RandomizedSearchCV expects higher-is-better.
        neg_mape = make_scorer(mean_absolute_percentage_error, greater_is_better=False)
        tscv = TimeSeriesSplit(n_splits=5)

        if model_name == "Random Forest":
            param_dist = {
                "n_estimators": [300, 500, 800],
                "max_depth": [4, 6, 8, 12, None],
                "min_samples_leaf": [1, 2, 4, 8],
                "min_samples_split": [2, 5, 10],
                "max_features": ["sqrt", 0.5, 0.8],
            }
        elif model_name == "HistGradientBoosting":
            param_dist = {
                "learning_rate": [0.01, 0.03, 0.05, 0.08, 0.1, 0.15],
                "max_depth": [3, 4, 5, 6, 8, 10, None],
                "max_leaf_nodes": [15, 31, 63, 127],
                "min_samples_leaf": [10, 20, 30, 40, 50],
                "l2_regularization": [0.0, 0.1, 0.5, 1.0],
            }
        else:
            # Fallback: no tuning
            base_model.fit(X_train, y_train)
            return base_model

        search = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=param_dist,
            n_iter=30,
            scoring=neg_mape,
            cv=tscv,
            random_state=self.random_state,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        return search.best_estimator_
        
    def fetch_data(self, ticker):
        """Fetches 10 years of historical data."""
        print(f"Fetching data for {ticker}...")
        
        # Determine End Date
        if CUTOFF_DATE:
            end_date = datetime.strptime(CUTOFF_DATE, "%Y-%m-%d") + timedelta(days=1) # Add 1 day buffer for potential timezone diffs or inclusive filtering
        else:
            end_date = datetime.now()
            
        start_date = end_date - timedelta(days=365*10)
        
        df = yf.download(ticker, start=start_date, end=end_date, progress=False)
        
        # Handle different yfinance return formats
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Explicit Cutoff Filtering (Robust against yf download behavior)
        if CUTOFF_DATE:
             df = df[df.index <= CUTOFF_DATE]
            
        # Ensure we have data
        if df.empty:
            raise ValueError(f"No data found for {ticker}")
            
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
        return df

    def feature_engineering(self, df):
        """Creates technical features for ML models."""
        data = df.copy()

        # Returns
        data["Return_1D"] = data["Close"].pct_change()
        data["LogReturn_1D"] = np.log(data["Close"]).diff()
        
        # Lags (Past Prices)
        data['Lag_1'] = data['Close'].shift(1)
        data['Lag_2'] = data['Close'].shift(2)
        data['Lag_3'] = data['Close'].shift(3)
        data['Lag_5'] = data['Close'].shift(5)
        data['Lag_7'] = data['Close'].shift(7)
        data['Lag_30'] = data['Close'].shift(30)
        
        # Moving Averages
        data['MA_3'] = data['Close'].rolling(window=3).mean()
        data['MA_7'] = data['Close'].rolling(window=7).mean()
        data['MA_30'] = data['Close'].rolling(window=30).mean()
        data['MA_50'] = data['Close'].rolling(window=50).mean()

        # Exponential Moving Averages & MACD
        data['EMA_12'] = data['Close'].ewm(span=12, adjust=False).mean()
        data['EMA_26'] = data['Close'].ewm(span=26, adjust=False).mean()
        data['MACD'] = data['EMA_12'] - data['EMA_26']
        data['MACD_Signal'] = data['MACD'].ewm(span=9, adjust=False).mean()

        # Momentum
        data["Momentum_5"] = data["Close"] / data["Close"].shift(5) - 1.0
        data["Momentum_10"] = data["Close"] / data["Close"].shift(10) - 1.0

        # Volume dynamics
        data["Vol_Change_1D"] = data["Volume"].pct_change()
        data["Vol_MA_20"] = data["Volume"].rolling(window=20).mean()
        
        # Volatility
        data['Volatility'] = data['Close'].rolling(window=7).std()
        data["Volatility_14"] = data["Return_1D"].rolling(window=14).std()

        # RSI (14)
        delta = data["Close"].diff()
        gain = delta.clip(lower=0).rolling(window=14).mean()
        loss = (-delta.clip(upper=0)).rolling(window=14).mean()
        rs = gain / loss.replace(0, np.nan)
        data["RSI_14"] = 100 - (100 / (1 + rs))

        # Bollinger Bands (20)
        ma20 = data["Close"].rolling(window=20).mean()
        sd20 = data["Close"].rolling(window=20).std()
        data["BB_Upper"] = ma20 + 2 * sd20
        data["BB_Lower"] = ma20 - 2 * sd20
        data["BB_Width"] = (data["BB_Upper"] - data["BB_Lower"]) / ma20
        
        # Cleanup infinite values (e.g. from division by zero)
        data.replace([np.inf, -np.inf], np.nan, inplace=True)
        data.dropna(inplace=True)
        return data

    def evaluate_model(self, y_true, y_pred):
        """Calculates RMSE and MAPE."""
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        # Guard for stability; prices shouldn't be 0, but avoid explosive division.
        y_true_safe = np.clip(np.asarray(y_true, dtype=float), 1e-9, None)
        mape = mean_absolute_percentage_error(y_true_safe, y_pred) * 100
        return rmse, mape

    def get_signal(self, current_price, pred_1d, pred_7d, pred_30d, mape_1, mape_7, mape_30):
        """
        Generates Buy/Sell/Hold signal based on weighted short-term and long-term forecasts.
        Prioritizes 1D/7D if their MAPE is low (<5%).
        """
        # Calculate percentage changes
        pct_1 = ((pred_1d - current_price) / current_price) * 100
        pct_7 = ((pred_7d - current_price) / current_price) * 100
        pct_30 = ((pred_30d - current_price) / current_price) * 100
        
        # Initialize Score (-2 to +2)
        # > +0.5 = BUY, < -0.5 = SELL, else HOLD
        score = 0
        reasons = []

        # 1. Check Short-Term (1 Day) - High Conviction if MAPE < 3%
        if mape_1 < 3.0:
            if pct_1 > 0.5: 
                score += 0.5
                reasons.append("Bullish 1D")
            elif pct_1 < -0.5: 
                score -= 0.5
                reasons.append("Bearish 1D")

        # 2. Check Weekly (7 Day) - Main Driver
        # If MAPE is decent (< 7%), give it significant weight
        if mape_7 < 7.0:
            weight = 1.0 if mape_7 < 4.0 else 0.75
            if pct_7 > 1.5:
                score += weight
                reasons.append(f"Bullish 7D (+{pct_7:.1f}%)")
            elif pct_7 < -1.5:
                score -= weight
                reasons.append(f"Bearish 7D ({pct_7:.1f}%)")
        
        # 3. Monthly (30 Day) - Trend Confirmation
        if mape_30 < 15.0:
            if pct_30 > 3.0:
                score += 0.5
            elif pct_30 < -3.0:
                score -= 0.5

        # 4. Uncertainty Penalty
        if mape_7 > 10.0 and mape_30 > 15.0:
            return "HOLD", "High Uncertainty (High MAPE)"

        # Final Decision
        if score >= 0.75:
            return "BUY", ", ".join(reasons)
        elif score <= -0.75:
            return "SELL", ", ".join(reasons)
        else:
            direction = "Flat"
            if abs(pct_7) > 2.0: direction = "Volatile/Uncertain"
            return "HOLD", f"{direction} (Score: {score:.1f})"

    def train_and_predict(self, ticker, company_prefix):
        """Main execution pipeline for a single company."""
        raw_df = self.fetch_data(ticker)
        processed_df = self.feature_engineering(raw_df)
        
        # Store results
        performance_metrics = []
        predictions_log = []
        
        # Features & Target
        features = [
            'Lag_1', 'Lag_2', 'Lag_3', 'Lag_5', 'Lag_7', 'Lag_30',
            'MA_3', 'MA_7', 'MA_30', 'MA_50',
            'EMA_12', 'EMA_26', 'MACD', 'MACD_Signal',
            'Volatility', 'Volatility_14',
            'Return_1D', 'LogReturn_1D',
            'Momentum_5', 'Momentum_10',
            'Vol_Change_1D', 'Vol_MA_20',
            'RSI_14',
            'BB_Upper', 'BB_Lower', 'BB_Width',
        ]
        X = processed_df[features]
        y = processed_df['Close']
        
        # Train/Test Split (Time-based: 80% Train, 20% Test)
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        test_dates = processed_df.index[split_idx:]
        
        last_known_row = X.iloc[[-1]]  # For future prediction
        current_price = raw_df['Close'].iloc[-1]
        
        best_model_name = ""
        best_mape_1d = float('inf')
        
        # ---------------------------------------------------------
        #  Horizon Modeling (Optimize 1D and 7D for MAPE)
        # ---------------------------------------------------------

        # ---------------------------------------------------------
        #  Rigorous Horizon Modeling (Training separate targets)
        # ---------------------------------------------------------
        
        future_forecasts = {} # +1d, +7d, +30d
        best_models_by_horizon: dict[int, str] = {}
        
        for horizon_name, days in self.horizons.items():
            # Create specific target for this horizon (Shifted Y)
            y_horizon = processed_df['Close'].shift(-days)
            
            # Align X and y (drop NaNs from shift)
            valid_indices = y_horizon.dropna().index
            X_h = X.loc[valid_indices]
            y_h = y_horizon.loc[valid_indices]
            
            # Re-split
            split_h = int(len(X_h) * 0.8)
            X_train_h, X_test_h = X_h.iloc[:split_h], X_h.iloc[split_h:]
            y_train_h, y_test_h = y_h.iloc[:split_h], y_h.iloc[split_h:]

            # Track best model for this horizon by MAPE
            best_h_mape = float('inf')
            best_h_name = None
            best_h_model = None
            
            for name in self.model_names:
                # Tune only for 1D and 7D horizons as requested; keep 30D defaults for speed.
                if days in (1, 7):
                    model = self._tune_model_for_mape(name, X_train_h, y_train_h)
                else:
                    model = self._make_model(name)
                    model.fit(X_train_h, y_train_h)
                
                # Eval
                preds_h = model.predict(X_test_h)
                rmse_h, mape_h = self.evaluate_model(y_test_h, preds_h)
                
                # Metrics Record
                performance_metrics.append({
                    "Model": name,
                    "Horizon": f"{days} Day(s)",
                    "RMSE": round(rmse_h, 2),
                    "MAPE (%)": round(mape_h, 2)
                })

                if mape_h < best_h_mape:
                    best_h_mape = mape_h
                    best_h_name = name
                    best_h_model = model
                
                # Future Prediction (Using latest available data)
                # We use the VERY LAST row of known data to predict T+days
                future_pred = model.predict(last_known_row)[0]
                
                # Store all forecasts
                future_forecasts[f"{name}_{days}"] = future_pred

                # NEW: Capture full history predictions for 1-Day horizon for plotting
                if days == 1:
                    full_preds = model.predict(X_h)
                    # We need to initialize the dataframe once
                    if "plot_df" not in locals():
                         plot_df = pd.DataFrame(index=valid_indices)
                         plot_df["Actual"] = y_h.values
                    
                    safe_name = name.replace(" ", "_")
                    # Dashboard expects specific keys: Predicted_RF, Predicted_LSTM
                    if "Random" in name:
                        col_name = "Predicted_RF"
                    elif "LSTM" in name:
                        col_name = "Predicted_LSTM"
                    else:
                         col_name = f"Predicted_{safe_name}"
                    
                    plot_df[col_name] = full_preds

            if best_h_name is not None:
                best_models_by_horizon[days] = best_h_name

            # FIXED: Generate plot data for ALL models for 1-Day Horizon
            if days == 1:
                # Initialize plot_df if not exists
                if "plot_df" not in locals():
                    plot_df = pd.DataFrame(index=valid_indices)
                    plot_df["Actual"] = y_h.values
                
                # Regenerate predictions for each model on the full aligned dataset (X_h)
                # Since we didn't save the fitted model instances in a list (only best_h_model),
                # we technically should have done this *inside* the model loop to save re-training.
                # However, re-training here is robust and keeps the loop clean.
                # Actually, let's just re-instantiate and fit quickly for the plot.
                # For optimal speed, we should have saved them, but let's stick to the current architecture.
                
                # Wait, inside the model loop we already fit them. 
                # Let's adjust the Model Loop to capture them instead of doing it here.
                # See below replacement.
        
        # If plot_df was not created above (e.g., errors), fall back to a simple in-sample fit plot.
        if "plot_df" not in locals():
            rf_fallback = self._make_model("Random Forest")
            rf_fallback.fit(X_train, y_train)
            full_preds_rf = rf_fallback.predict(X)

            lstm_fallback = self._make_model("LSTM")
            lstm_fallback.fit(X_train, y_train)
            full_preds_lstm = lstm_fallback.predict(X)

            plot_df = pd.DataFrame({
                "Date": processed_df.index,
                "Actual": processed_df['Close'],
                "Predicted_RF": full_preds_rf,
                "Predicted_LSTM": full_preds_lstm
            }).set_index("Date")
        
        # ---------------------------------------------------------
        #  Buy/Sell Logic & Summary Generation (Both Models)
        # ---------------------------------------------------------
        summary_rows = []

        for model_name in self.model_names:
            # Retrieve forecasts
            pred_1d = future_forecasts.get(f"{model_name}_1", current_price)
            pred_7d = future_forecasts.get(f"{model_name}_7", current_price)
            pred_30d = future_forecasts.get(f"{model_name}_30", current_price)
            
            # Get error metric for 30 Day horizon
            metric_row = next((x for x in performance_metrics if x["Model"] == model_name and x["Horizon"] == "30 Day(s)"), None)
            mape_30 = metric_row["MAPE (%)"] if metric_row else 15.0
            rmse_30 = metric_row["RMSE"] if metric_row else 0.0

            # Also expose 1D and 7D MAPE for quick evaluation
            metric_1 = next((x for x in performance_metrics if x["Model"] == model_name and x["Horizon"] == "1 Day(s)"), None)
            metric_7 = next((x for x in performance_metrics if x["Model"] == model_name and x["Horizon"] == "7 Day(s)"), None)
            mape_1 = metric_1["MAPE (%)"] if metric_1 else np.nan
            mape_7 = metric_7["MAPE (%)"] if metric_7 else np.nan
            
            # Generate Signal using all horizons
            # mape_30 is fallback if metric_30 is missing (which shouldn't happen, but good to be safe)
            signal, rationale = self.get_signal(
                current_price, 
                pred_1d, pred_7d, pred_30d, 
                mape_1 if not pd.isna(mape_1) else 99.0, 
                mape_7 if not pd.isna(mape_7) else 99.0, 
                mape_30
            )
            
            summary_rows.append({
                "Model": model_name,
                "Current Price": round(current_price, 2),
                "Predicted +1 Day": round(pred_1d, 2),
                "Predicted +7 Days": round(pred_7d, 2),
                "Predicted +30 Days": round(pred_30d, 2),
                "MAPE (1D)": mape_1,
                "MAPE (7D)": mape_7,
                "MAPE (30D)": mape_30,
                "RMSE (30D)": rmse_30,
                "Signal": signal,
                "Rationale": rationale
            })
            
        # ---------------------------------------------------------
        #  Saving Outputs
        # ---------------------------------------------------------
        output_folder = os.path.join(OUTPUT_DIR, company_prefix)
        os.makedirs(output_folder, exist_ok=True)
        
        # 1. Performance CSV (Detailed breakdown)
        perf_df = pd.DataFrame(performance_metrics)
        perf_df.to_csv(os.path.join(output_folder, "model_performance.csv"), index=False)
        
        # 2. Plot Data CSV (Actual vs Pred)
        plot_df.to_csv(os.path.join(output_folder, "prediction_plot_data.csv"))
        
        # 3. Forecast Summary CSV (Comparative)
        pd.DataFrame(summary_rows).to_csv(os.path.join(output_folder, "forecast_summary.csv"), index=False)
        
        print(f"Completed analysis for {company_prefix}")

if __name__ == "__main__":
    predictor = StockPredictor()
    print("Starting Academic Stock Prediction Engine...")
    
    for company in COMPANIES:
        try:
            predictor.train_and_predict(company["value"], company["db_prefix"])
            print("Waiting 5 seconds before next request...")
            time.sleep(5)
        except Exception as e:
            print(f"Failed analysis for {company['label']}: {e}")
            
    print("All tasks completed.")
