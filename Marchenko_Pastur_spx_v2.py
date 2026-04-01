import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
import requests
import datetime
from io import StringIO

end_date = datetime.datetime.today().strftime('%Y-%m-%d')

url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
headers = {"User-Agent": "Mozilla/5.0"}
response = requests.get(url, headers=headers, timeout=30)
response.raise_for_status()
sp500_table = pd.read_html(StringIO(response.text))[0]

tickers = sp500_table['Symbol'].tolist()
tickers = [t.replace('.', '-') for t in tickers]

data = yf.download(
    tickers,
    start="2016-01-01",
    end=end_date,
    auto_adjust=False,
    group_by="ticker",
    threads=True,
    progress=False,
)


# Extract close prices robustly from yfinance's MultiIndex output
if isinstance(data.columns, pd.MultiIndex):
    level0 = data.columns.get_level_values(0)
    level1 = data.columns.get_level_values(1)

    if "Close" in level1:
        prices = data.xs("Close", axis=1, level=1)
    elif "Close" in level0:
        prices = data.xs("Close", axis=1, level=0)
    else:
        raise ValueError(f"Could not find 'Close' in downloaded data columns: {data.columns.names}")
else:
    if "Close" not in data.columns:
        raise ValueError(f"Downloaded data does not contain a 'Close' column: {data.columns.tolist()}")
    prices = data[["Close"]].copy()

# Keep only columns that actually downloaded and preserve ticker order where possible
available_tickers = [ticker for ticker in tickers if ticker in prices.columns]
missing_tickers = [ticker for ticker in tickers if ticker not in prices.columns]
prices = prices[available_tickers]

print(f"Missing tickers from Yahoo download: {missing_tickers[:20]}{' ...' if len(missing_tickers) > 20 else ''}")
print(f"Total missing tickers: {len(missing_tickers)}")

 # pct_change creates a NaN in the first row for every ticker, so drop that row first
returns = prices.pct_change(fill_method=None)
returns = returns.iloc[1:]

# Keep only tickers with complete return history over the remaining sample
returns = returns.dropna(axis=1)

# Then drop any remaining rows with missing values
X = np.array(returns)

# Data plumbing verification layer
"""
print(X.shape)
print(f"Downloaded {len(prices.columns)} tickers with price history")
print(f"Return matrix shape: {returns.shape}")
print(returns.head())
print(f"Raw downloaded data shape: {data.shape}")
print(f"Prices shape before return cleaning: {prices.shape}")
print(f"Final returns shape after cleaning: {returns.shape}")
print(f"Tickers kept after cleaning: {len(returns.columns)}")
print("First 10 kept tickers:", list(returns.columns[:10]))
print("First 10 raw price columns:", list(prices.columns[:10]))

# Check for empty returns matrix
if returns.empty:
    raise ValueError(
        "Returns matrix is empty after cleaning. This usually means the close-price extraction step failed or the date window left no shared history across all kept tickers."
    )
"""
if returns.empty:
    raise ValueError("Returns matrix is empty.")

# Further code for Marchenko-Pastur analysis and plotting would follow here...
# Standardize returns so MP bounds with sigma^2 = 1 are valid
X = X - np.mean(X, axis=0)
X = X / np.std(X, axis=0)

# Correlation-style covariance matrix
cov_matrix = np.cov(X, rowvar=False)

# Eigen decomposition
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

# Sort descending
idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

# MP bounds
T, N = X.shape
q = N / T

lambda_max = (1 + np.sqrt(q))**2
lambda_min = (1 - np.sqrt(q))**2

print("Top 10 eigenvalues:")
print(eigenvalues[:10])

print("MP max:", lambda_max)
print("MP min:", lambda_min)

signal_idx = np.where(eigenvalues > lambda_max)[0]

print("Number of real factors:", len(signal_idx))
print("Signal eigenvalues:", eigenvalues[signal_idx])

## Eigenvector analysis ##
tickers_kept = returns.columns

# Threshold for economically meaningful factors
threshold = 5

# Find indices where eigenvalues > threshold
strong_idx = np.where(eigenvalues > threshold)[0]

print(f"\nNumber of strong factors (eigenvalue > {threshold}):", len(strong_idx))

for i in strong_idx:
    factor = pd.Series(eigenvectors[:, i], index=tickers_kept)

    print(f"\n===== Factor {i} (Eigenvalue = {eigenvalues[i]:.2f}) =====")

    print("\nTop POSITIVE loadings:")
    print(factor.sort_values(ascending=False).head(10))

    print("\nTop NEGATIVE loadings:")
    print(factor.sort_values().head(10))