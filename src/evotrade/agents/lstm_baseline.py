import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import yaml

def run_lstm_baseline(symbol, start_date, end_date, cfg):
    """
    Baseline: Simple Directional Predictor.
    Uses a linear model (Ridge) to predict if price will go up or down.
    If prediction > 0, Buy; else Hold/Sell.
    """
    # 1. Data Loading
    df = pd.read_parquet(cfg['processed_data_path'])
    df = df[(df['symbol'] == symbol) &
            (df['date'] >= pd.to_datetime(start_date)) &
            (df['date'] <= pd.to_datetime(end_date))]

    # 2. Feature Engineering (Simplified)
    # Target: 1 if next close > current close, else 0
    df['target'] = (df['close'].shift(-1) > df['close']).astype(int)

    # Use a few a a features (Close, RSI, etc.)
    features = [c for c in df.columns if c not in ['date', 'symbol', 'target']]
    X = df[features].values
    y = df['target'].values

    # Split train/test (80/20)
    split = int(len(df) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 3. Model Training
    model = Ridge()
    model.fit(X_train_scaled, y_train)

    # 4. Simulation
    # In a real LSTM, we would use a sequence. Here we use a Ridge baseline for speed.
    predictions = model.predict(X_test_scaled)

    # Simple Trading Rule:
    # If prediction > 0.5 -> Buy/Hold
    # If prediction < 0.5 -> Sell/Hold

    initial_cash = cfg['initial_cash']
    cash = initial_cash
    shares = 0
    price_series = df['close'].iloc[split:].values

    for i in range(len(predictions)):
        price = price_series[i]
        if predictions[i] > 0.5 and cash > price:
            # Buy
            shares += cash / price * (1 - cfg['commission_pct'])
            cash = 0
        elif predictions[i] < 0.5 and shares > 0:
            # Sell
            cash += shares * price * (1 - cfg['commission_pct'])
            shares = 0

    final_value = cash + (shares * price_series[-1])
    return final_value

if __name__ == "__main__":
    with open('configs/env.yaml', 'r') as f:
        env_cfg = yaml.safe_load(f)
    env_cfg['processed_data_path'] = 'data/processed/processed_nse.parquet'

    val = run_lstm_baseline("RELIANCE", "2020-01-01", "2022-12-31", env_cfg)
    print(f"Directional Predictor Final Value: {val:.2f} INR")
