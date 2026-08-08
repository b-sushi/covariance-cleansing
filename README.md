\# Covariance Cleansing with Random Matrix Theory



This project explores whether Random Matrix Theory (RMT) can improve covariance estimates used in minimum-variance portfolio construction.



\## Method



1\. Downloads adjusted price data for the current S\&P 100 constituents.

2\. Calculates daily stock returns.

3\. Constructs the sample correlation matrix.

4\. Decomposes it into eigenvalues and eigenvectors.

5\. Uses an adjusted Marchenko-Pastur cutoff to identify noisy eigenvalues.

6\. Replaces the noisy eigenvalues with their average.

7\. Reconstructs a cleaned correlation and covariance matrix.

8\. Compares minimum-variance portfolios built using sample and RMT-cleaned covariance matrices.



\## Backtest



The backtest uses:



\- 100 trading days for covariance estimation

\- 21-day out-of-sample test periods

\- 15 rolling test windows

\- A maximum allocation of 3% per stock

\- Sample covariance, RMT-cleaned covariance, and equal-weight portfolios as comparisons



\## Results



The RMT-cleaned portfolio produced slightly lower average realised volatility than the sample-covariance portfolio.



