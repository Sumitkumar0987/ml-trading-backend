from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import yfinance as yf
import pandas as pd
import pandas_ta as ta
import joblib

app = FastAPI(title="ML Paper Trading API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    model = joblib.load("trading_model.pkl")
except Exception as e:
    model = None
    print(f"Model load error: {e}")

@app.get("/")
def home():
    return {"status": "running", "message": "ML Trading Backend is Live!"}

@app.get("/predict/{ticker}")
def predict_signal(ticker: str):
    if model is None:
        raise HTTPException(status_code=500, detail="Model file 'trading_model.pkl' not found.")

    try:
        # 6 months ka data taaki chart mein achhi candles dikhein
        df = yf.download(ticker, period="6mo", interval="1d", progress=False)
        
        if df.empty:
            raise HTTPException(status_code=404, detail=f"No data found for ticker: {ticker}")

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df['RSI'] = ta.rsi(df['Close'], length=14)
        df['EMA_9'] = ta.ema(df['Close'], length=9)
        df['EMA_21'] = ta.ema(df['Close'], length=21)

        macd = ta.macd(df['Close'])
        df['MACD'] = macd['MACD_12_26_9']
        df['MACD_Signal'] = macd['MACDs_12_26_9']

        df['ATR'] = ta.atr(df['High'], df['Low'], df['Close'], length=14)
        df['Daily_Return'] = df['Close'].pct_change()

        df.dropna(inplace=True)

        if df.empty:
            raise HTTPException(status_code=400, detail="Not enough data to calculate indicators.")

        latest = df.iloc[-1:]
        features = ['RSI', 'EMA_9', 'EMA_21', 'MACD', 'MACD_Signal', 'ATR', 'Volume', 'Daily_Return']
        X_latest = latest[features]

        prediction = int(model.predict(X_latest)[0])
        probabilities = model.predict_proba(X_latest)[0]
        confidence = round(float(probabilities[prediction]) * 100, 2)

        # TradingView Lightweight Chart ke liye Candlestick data
        candles = []
        for idx, row in df.tail(90).iterrows():
            candles.append({
                "time": idx.strftime("%Y-%m-%d"),
                "open": round(float(row["Open"]), 2),
                "high": round(float(row["High"]), 2),
                "low": round(float(row["Low"]), 2),
                "close": round(float(row["Close"]), 2),
            })

        return {
            "ticker": ticker.upper(),
            "latest_price": round(float(latest['Close'].values[0]), 2),
            "signal": "BUY" if prediction == 1 else "SELL / HOLD",
            "confidence_percent": confidence,
            "indicators": {
                "RSI": round(float(latest['RSI'].values[0]), 2),
                "EMA_9": round(float(latest['EMA_9'].values[0]), 2),
                "EMA_21": round(float(latest['EMA_21'].values[0]), 2),
                "MACD": round(float(latest['MACD'].values[0]), 2),
                "ATR": round(float(latest['ATR'].values[0]), 2),
            },
            "candles": candles
        }

    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
