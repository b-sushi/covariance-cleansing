import numpy as np
import numpy.ma
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import datetime as dt
from scipy.optimize import minimize

#backtest parameters
training_days = 100
test_days = 21
number_of_windows = 15
max_allocation = 0.03

def effective_holdings(weights):
    return 1 / np.sum(weights ** 2)

def format_percent(value):
    return str(round(value * 100, 2)) + '%'

def rmt_covariance(returns):
    correlation = returns.corr().to_numpy()
    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    observations, assets = returns.shape
    if observations <= assets:
        raise ValueError("RMT requires more observations than assets")
    lambda_plus = (1 + np.sqrt(assets / observations)) ** 2
    initial_noise_mask = eigenvalues <= lambda_plus
    noise_var = eigenvalues[initial_noise_mask].mean()
    lambda_plus = lambda_plus * noise_var
    # Treat eigenvalues below the MP cutoff as noise.
    noise_mask = eigenvalues <= lambda_plus
    noise_average = eigenvalues[noise_mask].mean()
    cleaned_eigenvalues = eigenvalues.copy()
    cleaned_eigenvalues[noise_mask] = noise_average
    cleaned_diagonal = np.diag(cleaned_eigenvalues)
    reconstructed = (eigenvectors@ cleaned_diagonal@ eigenvectors.T)

    # Renormalise into a correlation matrix.
    reconstructed_std = np.sqrt(np.diag(reconstructed))
    cleaned_correlation = reconstructed / np.outer(reconstructed_std,reconstructed_std,)
    cleaned_correlation = 0.5 * (cleaned_correlation+ cleaned_correlation.T)

    # Convert correlation into covariance.
    asset_volatilities = (returns.std(ddof=1).to_numpy())
    cleaned_covariance = cleaned_correlation * np.outer(asset_volatilities,asset_volatilities,)
    cleaned_covariance = 0.5 * (cleaned_covariance+ cleaned_covariance.T)
    return (cleaned_covariance,cleaned_correlation,lambda_plus,)

#going through wikipedia to scrape the SP100 tickers
url = 'https://en.wikipedia.org/wiki/S%26P_100'
tables = pd.read_html(url,match='Sector',storage_options={'User-Agent': 'Mozilla/5.0'})
sp100 = tables[0]
tickers = (sp100['Symbol'].str.replace('.', '-', regex=False).tolist())
stock_data = yf.download(tickers, period="8y")['Close']
daily_returns = stock_data.pct_change().dropna(axis=1, thresh=len(stock_data)-10).dropna()
training_returns = daily_returns.iloc[-(training_days + test_days):-test_days]
test_returns = daily_returns.iloc[-test_days:]
print("training period:",training_returns.index[0],"to",training_returns.index[-1],)
print("test period:",test_returns.index[0],"to",test_returns.index[-1],)
actual_tickers = training_returns.columns.tolist()
T, N = training_returns.shape
clean_covariance, clean_matrix, lambda_p = (rmt_covariance(training_returns))
sample_covariance = (training_returns.cov().to_numpy())

def portfolio_variance(weights, covariance):
    return float(weights @ covariance @ weights)
def weights_sum_to_one(weights):
    return np.sum(weights) - 1
def portfolio_returns(test_values, sample_weights):
    return test_values @ sample_weights
def annualised_vol(returns):
    return np.std(returns, ddof=1) *np.sqrt(252)
def minimum_variance_weights(covariance,max_weight=max_allocation,):
    asset_count = len(covariance)
    initial_weights = np.full(asset_count, 1 / asset_count,)

    bounds = [(0, max_weight)] * asset_count

    constraints = {"type": "eq", "fun": weights_sum_to_one,}

    result = minimize(
        fun=portfolio_variance,
        x0=initial_weights,
        args=(covariance,),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={
            "ftol": 1e-12,
            "maxiter": 1000,
        },
    )
    return result.x, result

#storing results
windows = []
test_start_dates = []
test_end_dates = []

sample_volatilities = []
rmt_volatilities = []
equal_volatilities = []

sample_holdings = []
rmt_holdings = []
equal_holdings = []

sample_max_weights = []
rmt_max_weights = []

first_test_start = len(daily_returns) - test_days * number_of_windows

#rolling out-of-sample backtest
for i in range(number_of_windows):
    test_start = first_test_start + i * test_days
    train = daily_returns.iloc[test_start - training_days:test_start]
    test = daily_returns.iloc[test_start:test_start + test_days]
    print('running window', i + 1, 'of', number_of_windows)
    sample_covariance = train.cov().to_numpy()
    clean_covariance, _, _ = rmt_covariance(train)
    sample_weights, _ = minimum_variance_weights(sample_covariance)
    rmt_weights, _ = minimum_variance_weights(clean_covariance)

    equal_weights = np.full(train.shape[1], 1 / train.shape[1])

    sample_returns = test.to_numpy() @ sample_weights
    rmt_returns = test.to_numpy() @ rmt_weights
    equal_returns = test.to_numpy() @ equal_weights

    windows.append(i + 1)
    test_start_dates.append(test.index[0])
    test_end_dates.append(test.index[-1])

    sample_volatilities.append(annualised_vol(sample_returns))
    rmt_volatilities.append(annualised_vol(rmt_returns))
    equal_volatilities.append(annualised_vol(equal_returns))

    sample_holdings.append(effective_holdings(sample_weights))
    rmt_holdings.append(effective_holdings(rmt_weights))
    equal_holdings.append(effective_holdings(equal_weights))

    sample_max_weights.append(sample_weights.max())
    rmt_max_weights.append(rmt_weights.max())


#putting the results into one dataframe
results = pd.DataFrame({
    'window': windows,
    'test_start': test_start_dates,
    'test_end': test_end_dates,
    'sample_volatility': sample_volatilities,
    'rmt_volatility': rmt_volatilities,
    'equal_volatility': equal_volatilities,
    'sample_effective_holdings': sample_holdings,
    'rmt_effective_holdings': rmt_holdings,
    'equal_effective_holdings': equal_holdings,
    'sample_max_weight': sample_max_weights,
    'rmt_max_weight': rmt_max_weights,
})


#average results
mean_sample_vol = results['sample_volatility'].mean()
mean_rmt_vol = results['rmt_volatility'].mean()
mean_equal_vol = results['equal_volatility'].mean()

rmt_change = (
    mean_rmt_vol - mean_sample_vol
) / mean_sample_vol


#results
print()
print('rolling covariance results')
print(results)

print()
print('average realized volatility')
print('sample covariance:', format_percent(mean_sample_vol))
print('rmt cleaned:', format_percent(mean_rmt_vol))
print('equal weight:', format_percent(mean_equal_vol))
print('rmt change vs sample:', format_percent(rmt_change))

print()
print('average effective holdings')
print('sample covariance:', round(results['sample_effective_holdings'].mean(), 1))
print('rmt cleaned:', round(results['rmt_effective_holdings'].mean(), 1))
print('equal weight:', round(results['equal_effective_holdings'].mean(), 1))

#just to make it viewable
print(
    "Covariance variances preserved:",
    np.allclose(
        np.diag(clean_covariance),
        np.diag(sample_covariance),
    ),
)

print(f"Observations: {T}, assets: {N}")
print(f"Marchenko-Pastur cutoff: {lambda_p:.4f}")
print("Diagonal is one:", np.allclose(np.diag(clean_matrix), 1.0))
print("Symmetric:", np.allclose(clean_matrix, clean_matrix.T))
print("Minimum eigenvalue:", np.linalg.eigvalsh(clean_matrix).min())
fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    results['window'],
    results['sample_volatility'] * 100,
    label='Sample Covariance',
    color='tab:blue',
    marker='o',
)

ax.plot(
    results['window'],
    results['rmt_volatility'] * 100,
    label='RMT Cleaned',
    color='black',
    marker='o',
)

ax.plot(
    results['window'],
    results['equal_volatility'] * 100,
    label='Equal Weight',
    color='0.6',
    marker='o',
)

ax.set_title('Out-of-Sample Portfolio Volatility')
ax.set_xlabel('21-Day Test Window')
ax.set_ylabel('Annualised Realised Volatility (%)')
ax.set_xticks(results['window'])
ax.grid(alpha=0.25)
ax.legend(frameon=False)

fig.tight_layout()
plt.show()