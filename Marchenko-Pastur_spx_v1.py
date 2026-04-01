import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf

url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
sp500_table = pd.read_html(url)[0]

tickers = sp500_table['Symbol'].tolist()

# Fix tickers like BRK.B -> BRK-B for Yfinance
tickers = [t.replace('.','-') for t in tickers]

data = yf.download(
    tickers,
    period="10y",
    interval="1d",
    auto_adjust=True,
    group_by='ticker',
    threads=True
)
prices = pd.DataFrame()
for ticker in tickers:
    try:
        prices[ticker] = data[ticker]['Close']
    except:
        continue

returns = prices.pct_change()

returns = returns.dropna(axis=1)

returns = returns.dropna()

# Step 7 Converting to matrix
X = returns.values
print(X.shape)
