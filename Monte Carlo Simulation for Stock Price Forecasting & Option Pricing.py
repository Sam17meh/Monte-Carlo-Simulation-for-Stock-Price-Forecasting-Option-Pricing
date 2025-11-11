import numpy as np
import matplotlib.pyplot as plt
S0 = 100    
r = 0.08      
sigma = 0.2   
T = 1          
steps = 252    
N = 1000      
dt = T / steps
np.random.seed(42)  

S = np.zeros((steps + 1, N))
S[0] = S0

for t in range(1, steps + 1):
    Z = np.random.standard_normal(N)
    S[t] = S[t-1] * np.exp((r - 0.5 * sigma**2)*dt + sigma*np.sqrt(dt)*Z)


plt.figure(figsize=(10,5))
plt.plot(S[:, :10])
plt.title('Simulated Stock Price Paths (Monte Carlo)')
plt.xlabel('Days')
plt.ylabel('Price')
plt.grid(True)
plt.show()

K = 100 
payoffs = np.maximum(S[-1] - K, 0)
call_price = np.exp(-r*T) * np.mean(payoffs)

print(f"Estimated European Call Option Price: ₹{call_price:.2f}")

plt.hist(S[-1], bins=50, color='skyblue', edgecolor='black')
plt.axvline(S0, color='red', linestyle='--', label='Current Price')
plt.title('Distribution of Simulated Stock Prices After 1 Year')
plt.xlabel('Stock Price')
plt.ylabel('Frequency')
plt.legend()
plt.show()


