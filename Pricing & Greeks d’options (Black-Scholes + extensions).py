import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import brentq

# =========================
# 1) Black-Scholes (prix)
# =========================
def bs_price(S, K, T, r, sigma, option_type="call"):
    """
    S: spot
    K: strike
    T: maturité en années
    r: taux sans risque (ex: 0.02)
    sigma: vol (ex: 0.25)
    option_type: "call" ou "put"
    """
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return np.nan

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == "put":
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    else:
        raise ValueError("option_type doit être 'call' ou 'put'")

# =========================
# 2) Greeks Black-Scholes
# =========================
def bs_greeks(S, K, T, r, sigma, option_type="call"):
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return {k: np.nan for k in ["delta", "gamma", "vega", "theta", "rho"]}

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    pdf_d1 = norm.pdf(d1)

    gamma = pdf_d1 / (S * sigma * np.sqrt(T))
    vega  = S * pdf_d1 * np.sqrt(T)  # vega par 1.0 de vol (pas en %)

    if option_type == "call":
        delta = norm.cdf(d1)
        theta = (-S * pdf_d1 * sigma / (2 * np.sqrt(T)) - r * K * np.exp(-r*T) * norm.cdf(d2))
        rho   = K * T * np.exp(-r*T) * norm.cdf(d2)
    else:
        delta = norm.cdf(d1) - 1
        theta = (-S * pdf_d1 * sigma / (2 * np.sqrt(T)) + r * K * np.exp(-r*T) * norm.cdf(-d2))
        rho   = -K * T * np.exp(-r*T) * norm.cdf(-d2)

    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}

# =========================
# 3) Vol implicite (IV)
# =========================
def implied_vol(price_mkt, S, K, T, r, option_type="call", vol_low=1e-6, vol_high=5.0):
    """
    Trouve sigma tel que BS_price(...) = price_mkt.
    brentq cherche la racine sur [vol_low, vol_high]
    """
    if np.isnan(price_mkt) or price_mkt <= 0 or T <= 0 or S <= 0 or K <= 0:
        return np.nan

    def f(sig):
        return bs_price(S, K, T, r, sig, option_type) - price_mkt

    # Vérifie que la racine est "encadrée" (f(low) et f(high) de signes opposés)
    try:
        return brentq(f, vol_low, vol_high, maxiter=200)
    except Exception:
        return np.nan

# =========================
# 4) Récupérer chaîne d'options via yfinance
# =========================
def get_option_chain(ticker="SPY", expiry=None):
    t = yf.Ticker(ticker)
    if expiry is None:
        expiry = t.options[0]  # première maturité dispo
    chain = t.option_chain(expiry)
    return t, expiry, chain.calls.copy(), chain.puts.copy()

def year_fraction_from_today(expiry_str):
    # expiry_str: "YYYY-MM-DD"
    today = pd.Timestamp.today().normalize()
    expiry = pd.Timestamp(expiry_str)
    days = (expiry - today).days
    return max(days / 365.0, 0.0)

# =========================
# 5) Projet : smile IV + Greeks
# =========================
def run_project(ticker="SPY", expiry=None, r=0.02, option_type="call"):
    t, expiry, calls, puts = get_option_chain(ticker, expiry)
    T = year_fraction_from_today(expiry)

    # Spot (dernier prix)
    S = float(t.history(period="1d")["Close"].iloc[-1])

    # Choix table (calls ou puts)
    opt = calls if option_type == "call" else puts

    # Prix marché: midpoint (bid/ask) si dispo, sinon lastPrice
    opt["mid"] = (opt["bid"] + opt["ask"]) / 2
    opt["mkt_price"] = np.where(opt["mid"] > 0, opt["mid"], opt["lastPrice"])

    # Filtre simple: enlève les options trop illiquides
    opt = opt[(opt["mkt_price"] > 0) & (opt["volume"].fillna(0) >= 0)]

    # IV
    opt["T"] = T
    opt["S"] = S
    opt["r"] = r
    opt["iv"] = opt.apply(lambda row: implied_vol(row["mkt_price"], S, row["strike"], T, r, option_type), axis=1)

    # Greeks (en utilisant IV)
    def greeks_row(row):
        g = bs_greeks(S, row["strike"], T, r, row["iv"], option_type)
        return pd.Series(g)

    greeks = opt.apply(greeks_row, axis=1)
    opt = pd.concat([opt, greeks], axis=1)

    # Smile plot: IV vs strike (autour de ATM)
    # On affiche une zone raisonnable autour de S (ex: 70% à 130% du spot)
    opt_smile = opt[(opt["strike"] >= 0.7*S) & (opt["strike"] <= 1.3*S)].copy()

    print(f"Ticker: {ticker} | Expiry: {expiry} | Spot S={S:.2f} | T={T:.3f} ans | r={r:.2%}")
    print(opt_smile[["strike","mkt_price","iv","delta","gamma","vega","theta","rho"]].head(10))

    plt.figure()
    plt.plot(opt_smile["strike"], opt_smile["iv"], marker="o", linestyle="none")
    plt.axvline(S, linestyle="--")
    plt.title(f"Implied Vol Smile ({ticker}) - {option_type.upper()} - Exp {expiry}")
    plt.xlabel("Strike")
    plt.ylabel("Implied Vol")
    plt.show()

    return opt, opt_smile

# =========================
# 6) Surface simple (plusieurs maturités)
# =========================
def build_iv_surface(ticker="SPY", n_expiries=4, r=0.02, option_type="call"):
    t = yf.Ticker(ticker)
    expiries = t.options[:n_expiries]
    S = float(t.history(period="1d")["Close"].iloc[-1])

    rows = []
    for exp in expiries:
        _, _, calls, puts = get_option_chain(ticker, exp)
        T = year_fraction_from_today(exp)
        opt = calls if option_type == "call" else puts
        opt["mid"] = (opt["bid"] + opt["ask"]) / 2
        opt["mkt_price"] = np.where(opt["mid"] > 0, opt["mid"], opt["lastPrice"])
        opt = opt[(opt["mkt_price"] > 0)]

        opt["iv"] = opt.apply(lambda row: implied_vol(row["mkt_price"], S, row["strike"], T, r, option_type), axis=1)
        opt = opt[(opt["strike"] >= 0.7*S) & (opt["strike"] <= 1.3*S)]
        opt["expiry"] = exp
        opt["T"] = T

        rows.append(opt[["expiry","T","strike","iv"]])

    surface = pd.concat(rows, ignore_index=True).dropna()

    # Pivot pour heatmap (simple)
    pivot = surface.pivot_table(index="strike", columns="expiry", values="iv", aggfunc="mean")

    plt.figure()
    plt.imshow(pivot.values, aspect="auto", origin="lower")
    plt.title(f"IV Surface (heatmap) - {ticker} - {option_type.upper()}")
    plt.xlabel("Expiry (columns)")
    plt.ylabel("Strike (rows)")
    plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=45)
    plt.yticks(range(0, len(pivot.index), max(1, len(pivot.index)//10)), pivot.index[::max(1, len(pivot.index)//10)])
    plt.colorbar(label="Implied Vol")
    plt.show()

    return surface, pivot

if __name__ == "__main__":
    # 1) Smile sur une maturité
    opt_all, opt_smile = run_project(ticker="SPY", expiry=None, r=0.02, option_type="call")

    # 2) Surface sur plusieurs maturités
    surface, pivot = build_iv_surface(ticker="SPY", n_expiries=4, r=0.02, option_type="call")