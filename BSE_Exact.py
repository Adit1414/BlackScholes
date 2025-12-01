import numpy as np
from scipy.stats import norm

def black_scholes_call(S, K, T, r, sigma):
    # Calculate d1 and d2
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    # Calculate N(d1) and N(d2) using the cumulative distribution function (CDF)
    N_d1 = norm.cdf(d1)
    N_d2 = norm.cdf(d2)
    
    # Calculate the call option price
    call_price = (S * N_d1) - (K * np.exp(-r * T) * N_d2)
    
    return call_price

# --- Use the same parameters from your other codes ---
K_price = 90.0       # Strike Price
T_exp = 1.0          # Expiration Time (1 year)
r_rate = 0.1         # Risk-free rate
sigma_vol = 0.2      # Volatility
S_price = 70.0       # Initial Stock Price

# Calculate the exact price
exact_price = black_scholes_call(S_price, K_price, T_exp, r_rate, sigma_vol)

print("--- Exact Black-Scholes-Merton Value ---")
print(f"Parameters: S={S_price}, K={K_price}, T={T_exp}, r={r_rate}, sigma={sigma_vol}")
print("-" * 40)
print(f"The exact option price is: {exact_price:.6f}")