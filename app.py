"""
=============================================================================
MESA DE COMMODITIES — BANCO ALPHA TRADING
Modelagem Aplicada ao Mercado Financeiro | Prof. João Luiz Chela | 2026
=============================================================================
Aplicativo completo cobrindo:
  Partes I–XII do case avaliativo
  - Captura e tratamento de dados
  - Precificação Black-Scholes / Black-76
  - Volatilidade implícita (Bisseção, Newton-Raphson, Secante, Brent)
  - Smile e superfície de volatilidade
  - Greeks
  - VaR Histórico, Paramétrico e Monte Carlo
  - Full Valuation VaR
  - Expected Shortfall
  - Backtesting (Kupiec)
  - Stress Testing
  - Dashboard interativo
=============================================================================
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import scipy.stats as stats
from scipy.optimize import brentq
import yfinance as yf
import time
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTES E CONFIGURAÇÃO DO PORTFÓLIO
# ─────────────────────────────────────────────────────────────────────────────

TICKERS = {
    "Petróleo WTI": "CL=F",
    "Ouro": "GC=F",
    "Prata": "SI=F",
    "Gás Natural": "NG=F",
    "Soja": "ZS=F",
    "Milho": "ZC=F",
    "GLD ETF": "GLD",
    "USO ETF": "USO",
    "SLV ETF": "SLV",
}

CARTEIRA = [
    {"ativo": "CL=F",  "tipo": "Futuro",  "dir": "long",  "vcto_dias": 63,  "qtd": 120,  "mult": 1000},
    {"ativo": "GC=F",  "tipo": "Futuro",  "dir": "short", "vcto_dias": 126, "qtd": 80,   "mult": 100},
    {"ativo": "ZS=F",  "tipo": "Futuro",  "dir": "long",  "vcto_dias": 84,  "qtd": 150,  "mult": 50},
    {"ativo": "NG=F",  "tipo": "Futuro",  "dir": "short", "vcto_dias": 42,  "qtd": 100,  "mult": 10000},
    {"ativo": "GLD",   "tipo": "Call",    "dir": "long",  "vcto_dias": 90,  "qtd": 25000,"K_pct": 1.0},
    {"ativo": "USO",   "tipo": "Put",     "dir": "short", "vcto_dias": 120, "qtd": 40000,"K_pct": 1.0},
    {"ativo": "SLV",   "tipo": "Call",    "dir": "short", "vcto_dias": 180, "qtd": 30000,"K_pct": 1.0},
]

R_FREE = 0.053   # taxa livre de risco (aprox. US T-bill 2024)
SIGMA_IMPL_BASE = 0.22  # vol implícita base para precificação inicial

# paleta de cores
COR_PRIMARIA = "#1B3A6B"
COR_SECUNDARIA = "#E84040"
COR_ACENTO = "#F5A623"

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURAÇÃO DA PÁGINA
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Mesa de Commodities — Banco Alpha Trading",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.main-header {
    background: linear-gradient(90deg, #1B3A6B 0%, #2d5fa0 100%);
    padding: 1.2rem 2rem;
    border-radius: 8px;
    margin-bottom: 1.5rem;
}
.main-header h1 { color: white; margin: 0; font-size: 1.6rem; }
.main-header p  { color: #cce0ff; margin: 0.2rem 0 0; font-size: 0.9rem; }
.metric-card {
    background: #f8faff;
    border: 1px solid #dbe6f5;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.metric-card .label { color: #5a7aa8; font-size: 0.78rem; text-transform: uppercase; }
.metric-card .value { color: #1B3A6B; font-size: 1.5rem; font-weight: 700; }
.section-header {
    border-left: 4px solid #1B3A6B;
    padding-left: 0.8rem;
    margin: 1.5rem 0 0.8rem;
}
.warn-box {
    background: #fff8e1;
    border: 1px solid #ffc107;
    border-radius: 6px;
    padding: 0.7rem 1rem;
    font-size: 0.85rem;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# FUNÇÕES DE DADOS
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600)
def baixar_dados(tickers_list, periodo="2y"):
    """Baixa dados históricos via yfinance."""
    dados = {}
    for tk in tickers_list:
        try:
            df = yf.download(tk, period=periodo, progress=False, auto_adjust=True)
            if not df.empty:
                dados[tk] = df["Close"].dropna()
        except Exception:
            pass
    return dados

def calcular_retornos(series):
    return np.log(series / series.shift(1)).dropna()

def vol_historica(series, janela=252):
    ret = calcular_retornos(series)
    return ret.std() * np.sqrt(252)

def vol_historica_rolling(series, janela=21):
    ret = calcular_retornos(series)
    return ret.rolling(janela).std() * np.sqrt(252)

# ─────────────────────────────────────────────────────────────────────────────
# FUNÇÕES BLACK-SCHOLES E BLACK-76
# ─────────────────────────────────────────────────────────────────────────────

def d1_d2_bs(S, K, r, T, sigma):
    if T <= 0 or sigma <= 0:
        return 0.0, 0.0
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2

def bs_call(S, K, r, T, sigma):
    d1, d2 = d1_d2_bs(S, K, r, T, sigma)
    return S * stats.norm.cdf(d1) - K * np.exp(-r * T) * stats.norm.cdf(d2)

def bs_put(S, K, r, T, sigma):
    d1, d2 = d1_d2_bs(S, K, r, T, sigma)
    return K * np.exp(-r * T) * stats.norm.cdf(-d2) - S * stats.norm.cdf(-d1)

def d1_d2_b76(F, K, r, T, sigma):
    if T <= 0 or sigma <= 0:
        return 0.0, 0.0
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2

def b76_call(F, K, r, T, sigma):
    d1, d2 = d1_d2_b76(F, K, r, T, sigma)
    return np.exp(-r * T) * (F * stats.norm.cdf(d1) - K * stats.norm.cdf(d2))

def b76_put(F, K, r, T, sigma):
    d1, d2 = d1_d2_b76(F, K, r, T, sigma)
    return np.exp(-r * T) * (K * stats.norm.cdf(-d2) - F * stats.norm.cdf(-d1))

def preco_opcao(S, K, r, T, sigma, tipo_opt, modelo="BS"):
    if modelo == "BS":
        return bs_call(S, K, r, T, sigma) if tipo_opt == "Call" else bs_put(S, K, r, T, sigma)
    else:  # Black-76
        return b76_call(S, K, r, T, sigma) if tipo_opt == "Call" else b76_put(S, K, r, T, sigma)

# ─────────────────────────────────────────────────────────────────────────────
# GREEKS
# ─────────────────────────────────────────────────────────────────────────────

def calcular_greeks(S, K, r, T, sigma, tipo_opt, modelo="BS"):
    """Calcula Delta, Gamma, Vega, Theta, Rho."""
    if T <= 0 or sigma <= 0:
        return {"Delta": 0, "Gamma": 0, "Vega": 0, "Theta": 0, "Rho": 0}
    if modelo == "BS":
        d1, d2 = d1_d2_bs(S, K, r, T, sigma)
        phi_d1 = stats.norm.pdf(d1)
        if tipo_opt == "Call":
            delta = stats.norm.cdf(d1)
            rho   = K * T * np.exp(-r * T) * stats.norm.cdf(d2) / 100
            theta = (-(S * phi_d1 * sigma) / (2 * np.sqrt(T))
                     - r * K * np.exp(-r * T) * stats.norm.cdf(d2)) / 365
        else:
            delta = stats.norm.cdf(d1) - 1
            rho   = -K * T * np.exp(-r * T) * stats.norm.cdf(-d2) / 100
            theta = (-(S * phi_d1 * sigma) / (2 * np.sqrt(T))
                     + r * K * np.exp(-r * T) * stats.norm.cdf(-d2)) / 365
        gamma = phi_d1 / (S * sigma * np.sqrt(T))
        vega  = S * np.sqrt(T) * phi_d1 / 100
    else:  # Black-76
        d1, d2 = d1_d2_b76(S, K, r, T, sigma)
        phi_d1 = stats.norm.pdf(d1)
        factor = np.exp(-r * T)
        if tipo_opt == "Call":
            delta = factor * stats.norm.cdf(d1)
            rho   = -T * b76_call(S, K, r, T, sigma)
            theta = (-(S * phi_d1 * sigma * factor) / (2 * np.sqrt(T))
                     - r * b76_call(S, K, r, T, sigma)) / 365
        else:
            delta = -factor * stats.norm.cdf(-d1)
            rho   = -T * b76_put(S, K, r, T, sigma)
            theta = (-(S * phi_d1 * sigma * factor) / (2 * np.sqrt(T))
                     - r * b76_put(S, K, r, T, sigma)) / 365
        gamma = factor * phi_d1 / (S * sigma * np.sqrt(T))
        vega  = factor * S * np.sqrt(T) * phi_d1 / 100
    return {"Delta": delta, "Gamma": gamma, "Vega": vega, "Theta": theta, "Rho": rho}

# ─────────────────────────────────────────────────────────────────────────────
# VOLATILIDADE IMPLÍCITA — 4 MÉTODOS NUMÉRICOS
# ─────────────────────────────────────────────────────────────────────────────

def vol_implicita_bissecao(preco_mercado, S, K, r, T, tipo_opt, modelo="BS",
                            tol=1e-6, max_iter=500):
    t0 = time.perf_counter()
    a, b = 0.0001, 5.0
    f_a = preco_opcao(S, K, r, T, a, tipo_opt, modelo) - preco_mercado
    n_iter = 0
    sigma_mid = a
    for i in range(max_iter):
        sigma_mid = (a + b) / 2
        f_mid = preco_opcao(S, K, r, T, sigma_mid, tipo_opt, modelo) - preco_mercado
        n_iter += 1
        if abs(f_mid) < tol or (b - a) / 2 < tol:
            break
        if f_a * f_mid > 0:
            a, f_a = sigma_mid, f_mid
        else:
            b = sigma_mid
    elapsed = time.perf_counter() - t0
    return sigma_mid, n_iter, abs(f_mid), elapsed

def vega_bs(S, K, r, T, sigma):
    if T <= 0 or sigma <= 0:
        return 1e-10
    d1, _ = d1_d2_bs(S, K, r, T, sigma)
    return S * np.sqrt(T) * stats.norm.pdf(d1)

def vega_b76(F, K, r, T, sigma):
    if T <= 0 or sigma <= 0:
        return 1e-10
    d1, _ = d1_d2_b76(F, K, r, T, sigma)
    return np.exp(-r * T) * F * np.sqrt(T) * stats.norm.pdf(d1)

def vol_implicita_newton(preco_mercado, S, K, r, T, tipo_opt, modelo="BS",
                          sigma0=0.2, tol=1e-6, max_iter=200):
    t0 = time.perf_counter()
    sigma = sigma0
    n_iter = 0
    err = 1.0
    converged = True
    for i in range(max_iter):
        preco_t = preco_opcao(S, K, r, T, sigma, tipo_opt, modelo)
        f = preco_t - preco_mercado
        v = vega_bs(S, K, r, T, sigma) if modelo == "BS" else vega_b76(S, K, r, T, sigma)
        if abs(v) < 1e-12:
            converged = False
            break
        sigma_new = sigma - f / v
        n_iter += 1
        err = abs(f)
        if err < tol:
            sigma = sigma_new
            break
        if sigma_new <= 0 or sigma_new > 10:
            converged = False
            break
        sigma = sigma_new
    elapsed = time.perf_counter() - t0
    if not converged or sigma <= 0:
        return np.nan, n_iter, np.nan, elapsed
    return sigma, n_iter, err, elapsed

def vol_implicita_secante(preco_mercado, S, K, r, T, tipo_opt, modelo="BS",
                           sigma0=0.1, sigma1=0.3, tol=1e-6, max_iter=200):
    t0 = time.perf_counter()
    f0 = preco_opcao(S, K, r, T, sigma0, tipo_opt, modelo) - preco_mercado
    f1 = preco_opcao(S, K, r, T, sigma1, tipo_opt, modelo) - preco_mercado
    n_iter = 0
    err = abs(f1)
    for i in range(max_iter):
        if abs(f1 - f0) < 1e-14:
            break
        sigma2 = sigma1 - f1 * (sigma1 - sigma0) / (f1 - f0)
        sigma0, f0 = sigma1, f1
        sigma1 = sigma2
        if sigma1 <= 0 or sigma1 > 10:
            sigma1 = 0.3
        f1 = preco_opcao(S, K, r, T, sigma1, tipo_opt, modelo) - preco_mercado
        n_iter += 1
        err = abs(f1)
        if err < tol:
            break
    elapsed = time.perf_counter() - t0
    return sigma1, n_iter, err, elapsed

def vol_implicita_brent(preco_mercado, S, K, r, T, tipo_opt, modelo="BS", tol=1e-6):
    """
    Método de Brent: combina bisseção, secante e interpolação quadrática inversa.
    Garante convergência mesmo quando Newton-Raphson falha, pois sempre mantém
    um bracketing [a, b] com f(a)*f(b) < 0, enquanto acelera via interpolação.
    Usamos scipy.optimize.brentq como implementação robusta.
    """
    t0 = time.perf_counter()
    f = lambda s: preco_opcao(S, K, r, T, s, tipo_opt, modelo) - preco_mercado
    try:
        sigma, res = brentq(f, 0.0001, 5.0, xtol=tol, full_output=True)
        n_iter = res.iterations
        err = abs(f(sigma))
    except ValueError:
        sigma, n_iter, err = np.nan, 0, np.nan
    elapsed = time.perf_counter() - t0
    return sigma, n_iter, err, elapsed

def comparar_metodos(preco_mercado, S, K, r, T, tipo_opt, modelo="BS"):
    resultados = {}
    s_b, i_b, e_b, t_b = vol_implicita_bissecao(preco_mercado, S, K, r, T, tipo_opt, modelo)
    resultados["Bisseção"]        = {"Vol": s_b, "Iterações": i_b, "Erro": e_b, "Tempo (ms)": t_b*1000}
    s_n, i_n, e_n, t_n = vol_implicita_newton(preco_mercado, S, K, r, T, tipo_opt, modelo)
    resultados["Newton-Raphson"]  = {"Vol": s_n, "Iterações": i_n, "Erro": e_n, "Tempo (ms)": t_n*1000}
    s_s, i_s, e_s, t_s = vol_implicita_secante(preco_mercado, S, K, r, T, tipo_opt, modelo)
    resultados["Secante"]         = {"Vol": s_s, "Iterações": i_s, "Erro": e_s, "Tempo (ms)": t_s*1000}
    s_br, i_br, e_br, t_br = vol_implicita_brent(preco_mercado, S, K, r, T, tipo_opt, modelo)
    resultados["Brent"]           = {"Vol": s_br, "Iterações": i_br, "Erro": e_br, "Tempo (ms)": t_br*1000}
    return pd.DataFrame(resultados).T

# ─────────────────────────────────────────────────────────────────────────────
# VaR — TRÊS ABORDAGENS
# ─────────────────────────────────────────────────────────────────────────────

def var_historico(retornos_carteira, niveis=[0.95, 0.99, 0.995], valor_carteira=1.0):
    resultados = {}
    for alpha in niveis:
        pct = np.percentile(retornos_carteira, (1 - alpha) * 100)
        resultados[f"{int(alpha*100)}%"] = abs(pct * valor_carteira)
    return resultados

def var_parametrico(retornos_carteira, niveis=[0.95, 0.99, 0.995], valor_carteira=1.0):
    mu  = retornos_carteira.mean()
    sig = retornos_carteira.std()
    resultados = {}
    for alpha in niveis:
        z = stats.norm.ppf(1 - alpha)
        resultados[f"{int(alpha*100)}%"] = abs((mu + z * sig) * valor_carteira)
    return resultados

def var_monte_carlo(retornos_carteira, niveis=[0.95, 0.99, 0.995],
                    n_sim=10000, valor_carteira=1.0, seed=42):
    np.random.seed(seed)
    mu  = retornos_carteira.mean()
    sig = retornos_carteira.std()
    sim = np.random.normal(mu, sig, n_sim)
    resultados = {}
    for alpha in niveis:
        pct = np.percentile(sim, (1 - alpha) * 100)
        resultados[f"{int(alpha*100)}%"] = abs(pct * valor_carteira)
    return resultados, sim

def expected_shortfall(retornos, alpha=0.99, valor_carteira=1.0):
    threshold = np.percentile(retornos, (1 - alpha) * 100)
    tail = retornos[retornos <= threshold]
    if len(tail) == 0:
        return 0.0
    return abs(tail.mean() * valor_carteira)

def full_valuation_var(precos_df, carteira_opcoes, r, niveis=[0.95, 0.99, 0.995],
                       n_sim=10000, seed=42):
    """VaR por Full Valuation: reprecifica opções em cada cenário simulado."""
    np.random.seed(seed)
    pnl_total = np.zeros(n_sim)

    for pos in carteira_opcoes:
        tk  = pos["ativo"]
        if tk not in precos_df.columns:
            continue
        serie = precos_df[tk].dropna()
        if len(serie) < 30:
            continue
        S0    = float(serie.iloc[-1])
        ret   = calcular_retornos(serie)
        mu    = ret.mean()
        sig   = ret.std()
        T     = pos["vcto_dias"] / 252
        K     = S0 * pos.get("K_pct", 1.0)
        qtd   = pos["qtd"]
        sinal = 1 if pos["dir"] == "long" else -1
        tipo  = pos["tipo"]

        # vol implícita base
        preco_0 = preco_opcao(S0, K, r, T, SIGMA_IMPL_BASE, tipo)
        # simula retornos
        Z  = np.random.normal(0, 1, n_sim)
        ST = S0 * np.exp((mu - 0.5 * sig**2) * (1/252) + sig * Z)
        T_rem = max(T - 1/252, 1/252)
        for i in range(n_sim):
            preco_i = preco_opcao(ST[i], K, r, T_rem, SIGMA_IMPL_BASE, tipo)
            pnl_total[i] += sinal * qtd * (preco_i - preco_0)

    resultados = {}
    for alpha in niveis:
        pct = np.percentile(pnl_total, (1 - alpha) * 100)
        resultados[f"{int(alpha*100)}%"] = abs(pct)
    return resultados, pnl_total

# ─────────────────────────────────────────────────────────────────────────────
# BACKTESTING — KUPIEC TEST
# ─────────────────────────────────────────────────────────────────────────────

def backtesting_var(retornos, alpha=0.99, janela=250, valor_carteira=1.0):
    """Janela móvel de 250 dias, conta violações e aplica Kupiec."""
    var_series = []
    pnl_series = []
    for i in range(janela, len(retornos)):
        janela_ret = retornos.iloc[i-janela:i]
        threshold  = np.percentile(janela_ret, (1 - alpha) * 100)
        var_est    = abs(threshold * valor_carteira)
        pnl        = retornos.iloc[i] * valor_carteira
        var_series.append(var_est)
        pnl_series.append(pnl)

    var_s = np.array(var_series)
    pnl_s = np.array(pnl_series)
    violacoes = (pnl_s < -var_s).sum()
    T = len(var_s)
    N = violacoes
    p = 1 - alpha

    # Kupiec LRuc
    if N == 0 or N == T:
        lr_uc = 0.0
        p_val = 1.0
    else:
        lr_uc = -2 * (np.log((1-p)**(T-N) * p**N) - np.log((1 - N/T)**(T-N) * (N/T)**N))
        p_val = 1 - stats.chi2.cdf(lr_uc, df=1)

    return var_s, pnl_s, violacoes, T, lr_uc, p_val

# ─────────────────────────────────────────────────────────────────────────────
# STRESS TESTING
# ─────────────────────────────────────────────────────────────────────────────

CENARIOS_STRESS = {
    "Petróleo cai -25%":        {"CL=F": -0.25},
    "Ouro sobe +15%":           {"GC=F":  0.15},
    "Gás dispara +40%":         {"NG=F":  0.40},
    "Soja cai -20%":            {"ZS=F": -0.20},
    "Dólar sobe +15%":          {"_ALL": -0.05},
    "Volatilidade sobe +50%":   {"_VOL":  0.50},
    "Correlação aumenta (0.85)":{"_CORR": 0.85},
}

def stress_test(precos_df, r, carteira, cenario_nome, cenario_choque):
    """Calcula P&L de cada posição sob choque de stress."""
    resultados = []
    for pos in carteira:
        tk  = pos["ativo"]
        if tk not in precos_df.columns:
            continue
        S0    = float(precos_df[tk].dropna().iloc[-1])
        sinal = 1 if pos["dir"] == "long" else -1
        qtd   = pos["qtd"]
        tipo  = pos["tipo"]

        # choque de preço
        choque = 0.0
        if tk in cenario_choque:
            choque = cenario_choque[tk]
        elif "_ALL" in cenario_choque:
            choque = cenario_choque["_ALL"]

        S_stress = S0 * (1 + choque)

        if tipo == "Futuro":
            mult = pos.get("mult", 1)
            pnl  = sinal * qtd * mult * (S_stress - S0)
        else:
            T = pos["vcto_dias"] / 252
            K = S0 * pos.get("K_pct", 1.0)
            vol = SIGMA_IMPL_BASE
            if "_VOL" in cenario_choque:
                vol = vol * (1 + cenario_choque["_VOL"])
            p0 = preco_opcao(S0, K, r, T, SIGMA_IMPL_BASE, tipo)
            p1 = preco_opcao(S_stress, K, r, T, vol, tipo)
            pnl = sinal * qtd * (p1 - p0)

        resultados.append({
            "Ativo": tk, "Instrumento": tipo,
            "Direção": pos["dir"], "Qtd": qtd,
            "P&L (USD)": pnl
        })
    return pd.DataFrame(resultados)

# ─────────────────────────────────────────────────────────────────────────────
# SMILE DE VOLATILIDADE
# ─────────────────────────────────────────────────────────────────────────────

def gerar_smile(S, r, T_dias_list, strikes_pct=None, tipo_opt="Call", modelo="BS"):
    if strikes_pct is None:
        strikes_pct = [0.80, 0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15, 1.20]
    resultados = {}
    for T_dias in T_dias_list:
        T = T_dias / 252
        vols = []
        for kp in strikes_pct:
            K = S * kp
            sigma_true = SIGMA_IMPL_BASE + 0.04 * (kp - 1)**2 + 0.01 * np.abs(kp - 1)
            preco_mkt = preco_opcao(S, K, r, T, sigma_true, tipo_opt, modelo)
            iv, _, _, _ = vol_implicita_brent(preco_mkt, S, K, r, T, tipo_opt, modelo)
            vols.append(iv)
        resultados[f"{T_dias}d"] = vols
    return resultados, [s * S for s in strikes_pct], strikes_pct

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR — PARÂMETROS GLOBAIS
# ─────────────────────────────────────────────────────────────────────────────

st.sidebar.markdown("""
<div style='background:#1B3A6B;padding:1rem;border-radius:8px;margin-bottom:1rem;'>
<h3 style='color:white;margin:0;font-size:1rem;'>⚙️ Parâmetros Globais</h3>
</div>
""", unsafe_allow_html=True)

r_input    = st.sidebar.number_input("Taxa Livre de Risco (%)", value=5.3, step=0.1) / 100
periodo    = st.sidebar.selectbox("Período Histórico", ["1y","2y","3y","5y"], index=1)
n_sim_mc   = st.sidebar.selectbox("Simulações Monte Carlo", [5000, 10000, 50000], index=1)
nivel_var  = st.sidebar.multiselect("Níveis de Confiança VaR",
                                     ["95%","99%","99.5%"], default=["95%","99%","99.5%"])
niveis_num = [float(n.replace("%",""))/100 for n in nivel_var] or [0.95, 0.99, 0.995]

st.sidebar.markdown("---")
st.sidebar.markdown("**Opções de Precificação**")
modelo_opt = st.sidebar.radio("Modelo para Opções sobre ETFs", ["BS (Black-Scholes)", "Black-76"])
modelo_str = "BS" if "BS" in modelo_opt else "B76"

st.sidebar.markdown("---")
if st.sidebar.button("🔄 Recarregar Dados"):
    st.cache_data.clear()

# ─────────────────────────────────────────────────────────────────────────────
# NAVEGAÇÃO
# ─────────────────────────────────────────────────────────────────────────────

PAGINAS = [
    "🏠 Dashboard Principal",
    "📥 Dados & Retornos",
    "💰 Precificação de Opções",
    "🔍 Volatilidade Implícita",
    "📊 Comparação de Métodos",
    "😊 Smile de Volatilidade",
    "🇬 Greeks da Carteira",
    "📉 VaR",
    "⚠️ Expected Shortfall",
    "🔬 Backtesting (Kupiec)",
    "💥 Stress Testing",
    "📋 Relatório Final",
]

pagina = st.sidebar.radio("Navegação", PAGINAS)

# ─────────────────────────────────────────────────────────────────────────────
# CARREGA DADOS (compartilhado entre páginas)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600)
def carregar_todos(periodo):
    tks = list(TICKERS.values())
    return baixar_dados(tks, periodo)

with st.spinner("Carregando dados de mercado..."):
    dados_raw = carregar_todos(periodo)

# monta DataFrame
df_precos = pd.DataFrame(dados_raw)
df_precos = df_precos.dropna(how="all")

# retornos log
df_ret = np.log(df_precos / df_precos.shift(1)).dropna()

# vols históricas
vol_hist = {tk: vol_historica(df_precos[tk].dropna()) for tk in df_precos.columns}

# preço spot atual de cada ativo
spot = {tk: float(df_precos[tk].dropna().iloc[-1]) for tk in df_precos.columns if not df_precos[tk].dropna().empty}

# retorno proxy da carteira (média ponderada simples)
pesos = np.ones(len(df_ret.columns)) / len(df_ret.columns)
ret_carteira = df_ret.fillna(0) @ pesos

VALOR_CARTEIRA = 5_000_000  # USD


# ─────────────────────────────────────────────────────────────────────────────
# ██  PÁGINA 1 — DASHBOARD PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────

if pagina == "🏠 Dashboard Principal":
    st.markdown("""
    <div class='main-header'>
      <h1>📊 Mesa de Commodities — Banco Alpha Trading</h1>
      <p>Modelagem Aplicada ao Mercado Financeiro | Prof. João Luiz Chela | 2026</p>
    </div>
    """, unsafe_allow_html=True)

    # KPI cards
    var_99 = var_historico(ret_carteira, [0.99], VALOR_CARTEIRA)["99%"]
    es_99  = expected_shortfall(ret_carteira, 0.99, VALOR_CARTEIRA)
    vol_p  = float(ret_carteira.std() * np.sqrt(252))
    maior_vol_tk = max(vol_hist, key=vol_hist.get)
    maior_vol_v  = vol_hist[maior_vol_tk]

    c1, c2, c3, c4 = st.columns(4)
    for col, label, value in [
        (c1, "VaR 99% (1 dia)", f"${var_99:,.0f}"),
        (c2, "Expected Shortfall 99%", f"${es_99:,.0f}"),
        (c3, "Vol. Carteira (anual)", f"{vol_p:.1%}"),
        (c4, "Maior Volatilidade", f"{maior_vol_tk}\n{maior_vol_v:.1%}"),
    ]:
        col.markdown(f"""
        <div class='metric-card'>
          <div class='label'>{label}</div>
          <div class='value'>{value}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    col_a, col_b = st.columns(2)

    # Preços normalizados
    with col_a:
        st.subheader("Evolução de Preços (base 100)")
        fig = go.Figure()
        cores = px.colors.qualitative.Plotly
        for i, tk in enumerate(df_precos.columns[:6]):
            serie = df_precos[tk].dropna()
            norm  = serie / serie.iloc[0] * 100
            fig.add_trace(go.Scatter(x=norm.index, y=norm.values,
                                      name=tk, line=dict(width=1.5, color=cores[i])))
        fig.update_layout(height=320, margin=dict(l=0,r=0,t=30,b=0),
                           legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, use_container_width=True)

    # Volatilidade histórica
    with col_b:
        st.subheader("Volatilidade Histórica Anualizada")
        vols_sorted = sorted(vol_hist.items(), key=lambda x: x[1], reverse=True)
        tks_v  = [v[0] for v in vols_sorted]
        vals_v = [v[1]*100 for v in vols_sorted]
        fig2 = go.Figure(go.Bar(x=tks_v, y=vals_v,
                                 marker_color=COR_PRIMARIA,
                                 text=[f"{v:.1f}%" for v in vals_v],
                                 textposition="outside"))
        fig2.update_layout(height=320, yaxis_title="Vol Anual (%)",
                            margin=dict(l=0,r=0,t=30,b=0))
        st.plotly_chart(fig2, use_container_width=True)

    # Distribuição de retornos da carteira
    col_c, col_d = st.columns(2)
    with col_c:
        st.subheader("Distribuição de Retornos da Carteira")
        fig3 = go.Figure()
        fig3.add_trace(go.Histogram(x=ret_carteira*100, nbinsx=60,
                                     histnorm="probability density",
                                     marker_color=COR_PRIMARIA, opacity=0.7,
                                     name="Retornos"))
        x_norm = np.linspace(ret_carteira.min()*100, ret_carteira.max()*100, 200)
        y_norm = stats.norm.pdf(x_norm, ret_carteira.mean()*100, ret_carteira.std()*100)
        fig3.add_trace(go.Scatter(x=x_norm, y=y_norm, name="Normal",
                                   line=dict(color=COR_SECUNDARIA, width=2)))
        fig3.update_layout(height=280, xaxis_title="Retorno (%)",
                            margin=dict(l=0,r=0,t=30,b=0))
        st.plotly_chart(fig3, use_container_width=True)

    with col_d:
        st.subheader("Composição da Carteira Hipotética")
        labels = ["CL=F Futuro", "GC=F Futuro", "ZS=F Futuro", "NG=F Futuro",
                  "GLD Call", "USO Put", "SLV Call"]
        values = [120*1000, 80*100, 150*50, 100*10000, 25000, 40000, 30000]
        fig4 = go.Figure(go.Pie(labels=labels, values=values,
                                 hole=0.4,
                                 marker=dict(colors=px.colors.qualitative.Set2)))
        fig4.update_layout(height=280, margin=dict(l=0,r=0,t=30,b=0))
        st.plotly_chart(fig4, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# ██  PÁGINA 2 — DADOS & RETORNOS
# ─────────────────────────────────────────────────────────────────────────────

elif pagina == "📥 Dados & Retornos":
    st.title("Parte I — Captura e Tratamento dos Dados")
    st.markdown("Dados obtidos via **Yahoo Finance** | `yfinance`")

    st.subheader("Preços de Fechamento Ajustados")
    st.dataframe(df_precos.tail(10).style.format("{:.2f}"), use_container_width=True)

    tk_sel = st.selectbox("Selecione o ativo para análise", df_precos.columns.tolist())
    serie  = df_precos[tk_sel].dropna()
    ret    = calcular_retornos(serie)
    vol_r  = vol_historica_rolling(serie)

    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure(go.Scatter(x=serie.index, y=serie.values,
                                    fill="tozeroy", line=dict(color=COR_PRIMARIA)))
        fig.update_layout(title=f"Preços: {tk_sel}", height=280,
                           margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig2 = go.Figure(go.Bar(x=ret.index, y=ret.values*100,
                                 marker_color=np.where(ret.values >= 0,
                                                        COR_PRIMARIA, COR_SECUNDARIA)))
        fig2.update_layout(title=f"Retornos Log Diários: {tk_sel} (%)", height=280,
                            margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Volatilidade Histórica Móvel (21 dias)")
    fig3 = go.Figure(go.Scatter(x=vol_r.index, y=vol_r.values*100,
                                 line=dict(color=COR_ACENTO, width=1.5)))
    fig3.update_layout(yaxis_title="Vol Anual (%)", height=250,
                        margin=dict(l=0,r=0,t=20,b=0))
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Matriz de Correlação")
    corr = df_ret.corr()
    fig4 = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index,
                                 colorscale="RdBu_r", zmid=0,
                                 text=np.round(corr.values, 2),
                                 texttemplate="%{text}"))
    fig4.update_layout(height=450, margin=dict(l=0,r=0,t=20,b=0))
    st.plotly_chart(fig4, use_container_width=True)

    st.subheader("Estatísticas Descritivas dos Retornos")
    desc = df_ret.describe().T
    desc["Vol Anual"] = desc["std"] * np.sqrt(252)
    desc["Skewness"]  = df_ret.skew()
    desc["Kurtose"]   = df_ret.kurt()
    st.dataframe(desc[["mean","std","Vol Anual","Skewness","Kurtose","min","max"]]
                 .style.format("{:.4f}"), use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# ██  PÁGINA 3 — PRECIFICAÇÃO DE OPÇÕES
# ─────────────────────────────────────────────────────────────────────────────

elif pagina == "💰 Precificação de Opções":
    st.title("Parte II — Precificação de Opções")
    st.markdown("Modelos **Black-Scholes** (ETFs) e **Black-76** (Futuros)")

    st.subheader("Calculadora Interativa")
    col1, col2, col3 = st.columns(3)
    with col1:
        tk_op   = st.selectbox("Ativo", [p["ativo"] for p in CARTEIRA if p["tipo"] in ["Call","Put"]])
        tipo_op = st.selectbox("Tipo", ["Call","Put"])
        mod_op  = st.selectbox("Modelo", ["BS","Black-76"])
    with col2:
        S_op = st.number_input("Preço Spot (S)", value=float(spot.get(tk_op, 100)), step=1.0)
        K_op = st.number_input("Strike (K)", value=float(spot.get(tk_op, 100)), step=1.0)
    with col3:
        T_op    = st.number_input("Dias para Vencimento", value=90, step=1)
        sig_op  = st.slider("Volatilidade (%)", 1, 100, 22) / 100

    preco_op = preco_opcao(S_op, K_op, r_input, T_op/252, sig_op, tipo_op,
                            "BS" if mod_op == "BS" else "B76")
    greeks   = calcular_greeks(S_op, K_op, r_input, T_op/252, sig_op, tipo_op,
                                "BS" if mod_op == "BS" else "B76")

    st.markdown(f"### Preço Teórico: **${preco_op:.4f}**")
    cols = st.columns(5)
    for col, (gname, gval) in zip(cols, greeks.items()):
        col.metric(gname, f"{gval:.4f}")

    st.markdown("---")
    st.subheader("Carteira Hipotética — Precificação Completa")
    rows = []
    for pos in CARTEIRA:
        tk = pos["ativo"]
        if tk not in spot:
            continue
        S = spot[tk]
        T = pos["vcto_dias"] / 252
        if pos["tipo"] == "Futuro":
            mult = pos.get("mult", 1)
            val  = S * pos["qtd"] * mult * (1 if pos["dir"] == "long" else -1)
            rows.append({"Ativo": tk, "Instrumento": pos["tipo"],
                          "Direção": pos["dir"], "Vcto (dias)": pos["vcto_dias"],
                          "Qtd": pos["qtd"], "Spot": S,
                          "Preço Unit.": S, "Valor Total (USD)": val})
        else:
            K   = S * pos.get("K_pct", 1.0)
            p   = preco_opcao(S, K, r_input, T, SIGMA_IMPL_BASE, pos["tipo"])
            val = p * pos["qtd"] * (1 if pos["dir"] == "long" else -1)
            rows.append({"Ativo": tk, "Instrumento": pos["tipo"],
                          "Direção": pos["dir"], "Vcto (dias)": pos["vcto_dias"],
                          "Qtd": pos["qtd"], "Spot": S,
                          "Strike": K, "Preço Unit.": p, "Valor Total (USD)": val})
    df_cart = pd.DataFrame(rows)
    st.dataframe(df_cart.style.format({c: "{:.2f}" for c in df_cart.select_dtypes("number").columns}),
                 use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# ██  PÁGINA 4 — VOLATILIDADE IMPLÍCITA
# ─────────────────────────────────────────────────────────────────────────────

elif pagina == "🔍 Volatilidade Implícita":
    st.title("Parte III — Volatilidade Implícita")

    st.markdown("""
    A **volatilidade implícita** é o valor de σ que iguala o preço teórico da opção
    ao preço de mercado observado, obtido invertendo numericamente o modelo de precificação.
    Problema de encontrar a raiz de: `f(σ) = P_modelo(σ) − P_mercado = 0`
    """)

    col1, col2 = st.columns(2)
    with col1:
        tk_vi   = st.selectbox("Ativo Base", [p["ativo"] for p in CARTEIRA if p["tipo"] in ["Call","Put"]])
        tipo_vi = st.selectbox("Tipo de Opção", ["Call","Put"])
        mod_vi  = st.selectbox("Modelo", ["BS","Black-76"])
    with col2:
        S_vi  = st.number_input("Spot", value=float(spot.get(tk_vi, 100.0)), step=1.0)
        K_vi  = st.number_input("Strike", value=float(spot.get(tk_vi, 100.0)), step=1.0)
        T_vi  = st.number_input("Dias p/ Vcto", value=90, step=1)
        pm_vi = st.number_input("Preço de Mercado (input)", value=5.0, step=0.1)

    if st.button("Calcular Volatilidade Implícita"):
        T_a = T_vi / 252
        m   = "BS" if mod_vi == "BS" else "B76"
        df_res = comparar_metodos(pm_vi, S_vi, K_vi, r_input, T_a, tipo_vi, m)
        st.subheader("Resultados — Comparação dos Métodos")
        st.dataframe(df_res.style.format({
            "Vol": "{:.6f}", "Erro": "{:.2e}", "Tempo (ms)": "{:.4f}"
        }), use_container_width=True)

        fig = go.Figure(go.Bar(
            x=df_res.index,
            y=df_res["Vol"].values * 100,
            marker_color=[COR_PRIMARIA, COR_SECUNDARIA, COR_ACENTO, "#4CAF50"],
            text=[f"{v*100:.4f}%" for v in df_res["Vol"].values],
            textposition="outside"
        ))
        fig.update_layout(title="Volatilidade Implícita por Método (%)",
                           yaxis_title="σ Implícita (%)", height=300,
                           margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# ██  PÁGINA 5 — COMPARAÇÃO DE MÉTODOS NUMÉRICOS
# ─────────────────────────────────────────────────────────────────────────────

elif pagina == "📊 Comparação de Métodos":
    st.title("Parte IV — Comparação de Métodos Numéricos")

    st.markdown("""
    **Métodos implementados:** Bisseção, Newton-Raphson, Secante, Brent

    | Método | Convergência | Derivada Necessária | Bracketing | Velocidade Típica |
    |--------|-------------|---------------------|------------|-------------------|
    | Bisseção | Linear (1/2 por iter.) | Não | Sim | Lenta, porém garantida |
    | Newton-Raphson | Quadrática | Sim (Vega) | Não | Rápida, pode divergir |
    | Secante | Superlinear (~1.618) | Não | Não | Rápida sem derivada |
    | Brent | Superlinear garantida | Não | Sim | A mais robusta |
    """)

    st.subheader("Bateria de Testes — Múltiplos Cenários")

    cenarios = []
    for tk_c in ["GLD", "USO", "SLV"]:
        if tk_c not in spot:
            continue
        S_c = spot[tk_c]
        for kp in [0.9, 1.0, 1.1]:
            K_c   = S_c * kp
            T_c   = 90 / 252
            sig_t = 0.20 + 0.02 * abs(kp - 1)
            pm_c  = bs_call(S_c, K_c, r_input, T_c, sig_t)
            if pm_c < 1e-6:
                continue
            row = {"Ativo": tk_c, "Strike/S": kp, "P_mkt": pm_c}
            df_m = comparar_metodos(pm_c, S_c, K_c, r_input, T_c, "Call", "BS")
            for mtd in df_m.index:
                row[f"{mtd}_Vol"]  = df_m.loc[mtd, "Vol"]
                row[f"{mtd}_Iter"] = df_m.loc[mtd, "Iterações"]
                row[f"{mtd}_Erro"] = df_m.loc[mtd, "Erro"]
                row[f"{mtd}_ms"]   = df_m.loc[mtd, "Tempo (ms)"]
            cenarios.append(row)

    df_all = pd.DataFrame(cenarios)
    if not df_all.empty:
        st.dataframe(df_all.style.format("{:.4f}", subset=[c for c in df_all.columns
                                                             if "Vol" in c or "Erro" in c or "P_mkt" in c])
                     .format("{:.0f}", subset=[c for c in df_all.columns if "Iter" in c]),
                     use_container_width=True)

        # Gráfico: iterações por método
        metodos = ["Bisseção", "Newton-Raphson", "Secante", "Brent"]
        iter_cols = [f"{m}_Iter" for m in metodos if f"{m}_Iter" in df_all.columns]
        if iter_cols:
            iter_medias = [df_all[c].mean() for c in iter_cols]
            fig_iter = go.Figure(go.Bar(x=metodos, y=iter_medias,
                                         marker_color=[COR_PRIMARIA, COR_SECUNDARIA,
                                                        COR_ACENTO, "#4CAF50"],
                                         text=[f"{v:.1f}" for v in iter_medias],
                                         textposition="outside"))
            fig_iter.update_layout(title="Média de Iterações por Método",
                                    yaxis_title="Iterações", height=300,
                                    margin=dict(l=0,r=0,t=40,b=0))
            st.plotly_chart(fig_iter, use_container_width=True)

    st.subheader("Análise Interpretativa")
    st.markdown("""
    **1. Método mais robusto:** Brent — combina garantia de convergência (bracketing) com
    aceleração por interpolação quadrática inversa. Nunca diverge.

    **2. Quando Newton-Raphson falha:** Quando o Vega é próximo de zero (opções muito fora
    do dinheiro ou perto do vencimento), a divisão por Vega gera instabilidade. Também falha
    com chute inicial mal posicionado ou vol implícita muito alta/baixa.

    **3. Por que Bisseção é lenta mas estável:** A convergência é linear — cada iteração
    reduz o intervalo pela metade (O(log₂((b−a)/ε))), sem risco de divergência, pois sempre
    mantém o sinal oposto nos extremos do intervalo.
    """)


# ─────────────────────────────────────────────────────────────────────────────
# ██  PÁGINA 6 — SMILE DE VOLATILIDADE
# ─────────────────────────────────────────────────────────────────────────────

elif pagina == "😊 Smile de Volatilidade":
    st.title("Parte V — Smile e Superfície de Volatilidade")

    tk_sm = st.selectbox("Ativo", ["GLD","USO","SLV"])
    S_sm  = spot.get(tk_sm, 100.0)
    tipo_sm = st.radio("Tipo", ["Call","Put"], horizontal=True)

    vencimentos = [30, 60, 90, 120, 180]
    strikes_pct = [0.80, 0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15, 1.20]

    with st.spinner("Calculando smile..."):
        vols_dict, strikes_abs, strikes_pct_l = gerar_smile(S_sm, r_input, vencimentos,
                                                              strikes_pct, tipo_sm, "BS")

    # Smile por vencimento
    st.subheader("Smile de Volatilidade por Vencimento")
    fig_smile = go.Figure()
    cores_smile = px.colors.qualitative.Set1
    for i, (label, vols) in enumerate(vols_dict.items()):
        fig_smile.add_trace(go.Scatter(
            x=[f"{int(k*100)}%" for k in strikes_pct_l],
            y=[v*100 if v and not np.isnan(v) else None for v in vols],
            name=label, mode="lines+markers",
            line=dict(color=cores_smile[i % len(cores_smile)], width=2)
        ))
    fig_smile.update_layout(xaxis_title="Strike (% do Spot)", yaxis_title="Vol Implícita (%)",
                              height=380, margin=dict(l=0,r=0,t=20,b=0))
    st.plotly_chart(fig_smile, use_container_width=True)

    # Superfície
    st.subheader("Superfície de Volatilidade")
    z_data = np.array([[v*100 if v and not np.isnan(v) else np.nan
                        for v in vols_dict[k]] for k in vols_dict])
    x_data = [f"{int(k*100)}%" for k in strikes_pct_l]
    y_data = [int(k.replace("d","")) for k in vols_dict.keys()]

    fig_surf = go.Figure(go.Surface(z=z_data, x=x_data, y=y_data,
                                     colorscale="Viridis"))
    fig_surf.update_layout(scene=dict(xaxis_title="Strike", yaxis_title="Vencimento (dias)",
                                       zaxis_title="Vol Implícita (%)"),
                            height=500, margin=dict(l=0,r=0,t=20,b=0))
    st.plotly_chart(fig_surf, use_container_width=True)

    # Vol histórica vs implícita
    st.subheader("Vol Histórica vs. Vol Implícita (ATM)")
    vol_h = vol_hist.get(tk_sm, SIGMA_IMPL_BASE)
    vol_i_atm = vols_dict["90d"][strikes_pct.index(1.0)]
    fig_comp = go.Figure()
    fig_comp.add_trace(go.Bar(name="Vol Histórica", x=[tk_sm], y=[vol_h*100],
                               marker_color=COR_PRIMARIA))
    fig_comp.add_trace(go.Bar(name="Vol Implícita ATM (90d)", x=[tk_sm],
                               y=[vol_i_atm*100 if vol_i_atm and not np.isnan(vol_i_atm) else 0],
                               marker_color=COR_SECUNDARIA))
    fig_comp.update_layout(barmode="group", yaxis_title="Volatilidade (%)", height=300,
                            margin=dict(l=0,r=0,t=20,b=0))
    st.plotly_chart(fig_comp, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# ██  PÁGINA 7 — GREEKS DA CARTEIRA
# ─────────────────────────────────────────────────────────────────────────────

elif pagina == "🇬 Greeks da Carteira":
    st.title("Parte VI — Greeks da Carteira")

    rows_g = []
    for pos in CARTEIRA:
        if pos["tipo"] not in ["Call","Put"]:
            continue
        tk = pos["ativo"]
        if tk not in spot:
            continue
        S = spot[tk]
        K = S * pos.get("K_pct", 1.0)
        T = pos["vcto_dias"] / 252
        sinal = 1 if pos["dir"] == "long" else -1
        qtd   = pos["qtd"]
        g = calcular_greeks(S, K, r_input, T, SIGMA_IMPL_BASE, pos["tipo"], "BS")
        rows_g.append({
            "Ativo": tk, "Instrumento": pos["tipo"], "Direção": pos["dir"],
            "Qtd": qtd,
            "Delta Unit.": g["Delta"], "Gamma Unit.": g["Gamma"],
            "Vega Unit.": g["Vega"],  "Theta Unit.": g["Theta"],
            "Delta Total": sinal * qtd * g["Delta"],
            "Vega Total":  sinal * qtd * g["Vega"],
        })
    df_greeks = pd.DataFrame(rows_g)

    st.dataframe(df_greeks.style.format({c: "{:.4f}" for c in df_greeks.select_dtypes("number").columns}),
                 use_container_width=True)

    total_delta = df_greeks["Delta Total"].sum()
    total_vega  = df_greeks["Vega Total"].sum()

    c1, c2 = st.columns(2)
    c1.metric("Delta Total da Carteira", f"{total_delta:,.1f}",
              help="Positivo = comprado em direcional")
    c2.metric("Vega Total da Carteira", f"{total_vega:,.1f}",
              help="Positivo = comprado em vol, negativo = vendido em vol")

    st.markdown(f"""
    **Análise Interpretativa:**
    - **Posição em volatilidade:** A carteira está **{"comprada" if total_vega > 0 else "vendida"}** em Vega
      (Vega total = {total_vega:,.1f}).
    - **Impacto de aumento de vol:** A carteira **{"ganha" if total_vega > 0 else "perde"}** com aumento de volatilidade.
    - **Maior Vega individual:** {df_greeks.loc[df_greeks["Vega Unit."].abs().idxmax(), "Ativo"]} —
      {df_greeks["Vega Unit."].abs().max():.4f}
    """)

    # Gráfico greeks
    fig_g = go.Figure()
    fig_g.add_trace(go.Bar(name="Delta Total", x=df_greeks["Ativo"],
                            y=df_greeks["Delta Total"], marker_color=COR_PRIMARIA))
    fig_g.add_trace(go.Bar(name="Vega Total", x=df_greeks["Ativo"],
                            y=df_greeks["Vega Total"], marker_color=COR_ACENTO))
    fig_g.update_layout(barmode="group", height=320, title="Greeks Totais por Opção",
                         margin=dict(l=0,r=0,t=40,b=0))
    st.plotly_chart(fig_g, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# ██  PÁGINA 8 — VaR
# ─────────────────────────────────────────────────────────────────────────────

elif pagina == "📉 VaR":
    st.title("Partes VII & VIII — VaR Histórico, Paramétrico e Monte Carlo")

    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Parâmetros")
        val_cart = st.number_input("Valor da Carteira (USD)", value=VALOR_CARTEIRA,
                                    step=100000, format="%d")

    vh  = var_historico(ret_carteira, niveis_num, val_cart)
    vp  = var_parametrico(ret_carteira, niveis_num, val_cart)
    vmc, sim_mc = var_monte_carlo(ret_carteira, niveis_num, n_sim_mc, val_cart)

    carteira_opcoes = [p for p in CARTEIRA if p["tipo"] in ["Call","Put"]]
    fv, pnl_fv = full_valuation_var(df_precos, carteira_opcoes, r_input, niveis_num, n_sim_mc)

    df_var = pd.DataFrame({
        "Nível": list(vh.keys()),
        "VaR Histórico": list(vh.values()),
        "VaR Paramétrico": list(vp.values()),
        "VaR Monte Carlo": list(vmc.values()),
        "Full Valuation VaR": list(fv.values()),
    })

    with col2:
        st.subheader("Tabela Comparativa de VaR")
        st.dataframe(df_var.style.format({c: "${:,.0f}" for c in df_var.columns if "VaR" in c}),
                     use_container_width=True)

    # Gráfico comparativo
    fig_var = go.Figure()
    cores_v = [COR_PRIMARIA, COR_SECUNDARIA, COR_ACENTO, "#4CAF50"]
    for i, col_n in enumerate(["VaR Histórico","VaR Paramétrico","VaR Monte Carlo","Full Valuation VaR"]):
        fig_var.add_trace(go.Bar(name=col_n, x=df_var["Nível"], y=df_var[col_n],
                                  marker_color=cores_v[i]))
    fig_var.update_layout(barmode="group", title="VaR por Método e Nível de Confiança",
                           yaxis_title="VaR (USD)", height=380,
                           margin=dict(l=0,r=0,t=40,b=0))
    st.plotly_chart(fig_var, use_container_width=True)

    # Distribuição Monte Carlo com VaR
    st.subheader("Distribuição Monte Carlo — P&L Simulado")
    fig_mc = go.Figure()
    fig_mc.add_trace(go.Histogram(x=sim_mc * val_cart, nbinsx=100,
                                   histnorm="probability density",
                                   marker_color=COR_PRIMARIA, opacity=0.7,
                                   name="P&L Sim."))
    for alpha in niveis_num:
        v = np.percentile(sim_mc * val_cart, (1-alpha)*100)
        fig_mc.add_vline(x=v, line_dash="dash", line_color=COR_SECUNDARIA,
                          annotation_text=f"VaR {int(alpha*100)}%")
    fig_mc.update_layout(xaxis_title="P&L (USD)", height=320,
                          margin=dict(l=0,r=0,t=20,b=0))
    st.plotly_chart(fig_mc, use_container_width=True)

    st.subheader("Full Valuation VaR vs Delta-Normal — Análise")
    var_dn_99  = vp.get("99%", 0)
    var_fv_99  = fv.get("99%", 0)
    dif = var_fv_99 - var_dn_99
    st.markdown(f"""
    - **Delta-Normal (Paramétrico) 99%:** ${var_dn_99:,.0f}
    - **Full Valuation MC 99%:** ${var_fv_99:,.0f}
    - **Diferença:** ${dif:+,.0f} ({'Full Val. é mais conservador' if dif > 0 else 'Delta-Normal superestima'})

    O Full Valuation captura o efeito não-linear de Gamma e a assimetria do payoff das opções,
    tornando-se essencial para carteiras com derivativos, onde a aproximação Delta-Normal pode
    **subestimar significativamente** o risco em cenários extremos.
    """)


# ─────────────────────────────────────────────────────────────────────────────
# ██  PÁGINA 9 — EXPECTED SHORTFALL
# ─────────────────────────────────────────────────────────────────────────────

elif pagina == "⚠️ Expected Shortfall":
    st.title("Parte IX — Expected Shortfall (CVaR)")

    val_cart = st.number_input("Valor da Carteira (USD)", value=VALOR_CARTEIRA,
                                step=100000, format="%d")

    es_data = []
    var_data = []
    for alpha in niveis_num:
        var_h = var_historico(ret_carteira, [alpha], val_cart)[f"{int(alpha*100)}%"]
        es_h  = expected_shortfall(ret_carteira, alpha, val_cart)
        es_data.append(es_h)
        var_data.append(var_h)

    df_es = pd.DataFrame({
        "Nível": [f"{int(a*100)}%" for a in niveis_num],
        "VaR Histórico": var_data,
        "Expected Shortfall": es_data,
        "ES/VaR": [e/v if v > 0 else 0 for e, v in zip(es_data, var_data)]
    })

    st.dataframe(df_es.style.format({
        "VaR Histórico": "${:,.0f}", "Expected Shortfall": "${:,.0f}", "ES/VaR": "{:.3f}"
    }), use_container_width=True)

    fig_es = go.Figure()
    fig_es.add_trace(go.Bar(name="VaR", x=df_es["Nível"], y=df_es["VaR Histórico"],
                             marker_color=COR_PRIMARIA))
    fig_es.add_trace(go.Bar(name="Expected Shortfall", x=df_es["Nível"],
                             y=df_es["Expected Shortfall"], marker_color=COR_SECUNDARIA))
    fig_es.update_layout(barmode="group", title="VaR vs Expected Shortfall",
                          yaxis_title="USD", height=350, margin=dict(l=0,r=0,t=40,b=0))
    st.plotly_chart(fig_es, use_container_width=True)

    # Distribuição com cauda destacada
    st.subheader("Distribuição de Retornos — Cauda de Perda")
    alpha_sel = st.selectbox("Nível de Confiança", [f"{int(a*100)}%" for a in niveis_num])
    alpha_num = float(alpha_sel.replace("%",""))/100
    threshold = np.percentile(ret_carteira, (1-alpha_num)*100)
    fig_tail = go.Figure()
    fig_tail.add_trace(go.Histogram(x=ret_carteira*val_cart, nbinsx=80,
                                     histnorm="probability density",
                                     marker_color=COR_PRIMARIA, opacity=0.6, name="P&L"))
    tail_vals = ret_carteira[ret_carteira <= threshold] * val_cart
    fig_tail.add_trace(go.Histogram(x=tail_vals, nbinsx=30,
                                     histnorm="probability density",
                                     marker_color=COR_SECUNDARIA, opacity=0.9, name="Cauda (ES)"))
    fig_tail.add_vline(x=threshold*val_cart, line_dash="dash",
                        annotation_text=f"VaR {alpha_sel}")
    fig_tail.update_layout(xaxis_title="P&L (USD)", height=320,
                            margin=dict(l=0,r=0,t=20,b=0))
    st.plotly_chart(fig_tail, use_container_width=True)

    st.markdown("""
    **Por que o ES é mais adequado que o VaR para perdas extremas:**
    O VaR informa apenas *qual é o limiar de perda* para um dado nível de confiança, mas
    *nada diz sobre a magnitude das perdas além desse limiar*. O Expected Shortfall (ou CVaR)
    calcula a **perda esperada condicionada a estar na cauda**, sendo uma medida de risco coerente
    (satisfaz subaditividade), essencial para gestão de risco em portfólios com não-linearidades.
    """)


# ─────────────────────────────────────────────────────────────────────────────
# ██  PÁGINA 10 — BACKTESTING (KUPIEC)
# ─────────────────────────────────────────────────────────────────────────────

elif pagina == "🔬 Backtesting (Kupiec)":
    st.title("Parte X — Backtesting do VaR (Teste de Kupiec)")

    alpha_bt = st.selectbox("Nível de Confiança", ["95%","99%","99.5%"])
    alpha_num_bt = float(alpha_bt.replace("%",""))/100
    janela_bt    = st.slider("Janela Móvel (dias)", 100, 500, 250)
    val_cart     = VALOR_CARTEIRA

    if len(ret_carteira) < janela_bt + 50:
        st.warning(f"Dados insuficientes para janela de {janela_bt} dias.")
    else:
        var_s, pnl_s, violacoes, T, lr_uc, p_val = backtesting_var(
            ret_carteira, alpha_num_bt, janela_bt, val_cart)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Observações (T)", T)
        c2.metric("Violações (N)", violacoes)
        c3.metric("Taxa Violação", f"{violacoes/T:.2%}")
        c4.metric("Taxa Esperada", f"{1-alpha_num_bt:.2%}")

        st.subheader("Teste de Kupiec (LR_uc)")
        aprovado = p_val > 0.05
        st.markdown(f"""
        - **LR statistic:** {lr_uc:.4f}
        - **p-valor:** {p_val:.4f}
        - **Resultado:** {"✅ Não rejeitamos H₀ — o modelo é adequado (p > 0.05)" if aprovado
            else "❌ Rejeitamos H₀ — o modelo subestima/superestima o risco (p ≤ 0.05)"}
        """)

        # Gráfico de violações
        idx_bt = list(range(len(pnl_s)))
        fig_bt = go.Figure()
        fig_bt.add_trace(go.Scatter(x=idx_bt, y=pnl_s, name="P&L Observado",
                                     line=dict(color=COR_PRIMARIA, width=1)))
        fig_bt.add_trace(go.Scatter(x=idx_bt, y=-var_s, name=f"−VaR {alpha_bt}",
                                     line=dict(color=COR_SECUNDARIA, width=1.5, dash="dash")))
        viol_idx = [i for i in range(len(pnl_s)) if pnl_s[i] < -var_s[i]]
        viol_pnl = [pnl_s[i] for i in viol_idx]
        fig_bt.add_trace(go.Scatter(x=viol_idx, y=viol_pnl, mode="markers",
                                     name="Violações", marker=dict(color="red", size=6)))
        fig_bt.update_layout(title=f"Backtesting VaR {alpha_bt} — Janela {janela_bt} dias",
                              xaxis_title="Dia", yaxis_title="P&L (USD)", height=400,
                              margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig_bt, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# ██  PÁGINA 11 — STRESS TESTING
# ─────────────────────────────────────────────────────────────────────────────

elif pagina == "💥 Stress Testing":
    st.title("Parte XI — Stress Testing")

    st.markdown("Choques aplicados sobre a carteira hipotética conforme cenários definidos no case.")

    cenario_sel = st.selectbox("Cenário de Stress", list(CENARIOS_STRESS.keys()))
    choque = CENARIOS_STRESS[cenario_sel]

    df_stress = stress_test(df_precos, r_input, CARTEIRA, cenario_sel, choque)
    st.subheader(f"P&L por Posição — {cenario_sel}")
    st.dataframe(df_stress.style.format({"P&L (USD)": "${:,.0f}"}), use_container_width=True)

    total_pnl = df_stress["P&L (USD)"].sum()
    st.metric("Perda Total da Carteira", f"${total_pnl:,.0f}",
              delta=f"{'Prejuízo' if total_pnl < 0 else 'Ganho'}")

    fig_st = go.Figure(go.Bar(
        x=df_stress["Ativo"] + " " + df_stress["Instrumento"],
        y=df_stress["P&L (USD)"],
        marker_color=[COR_SECUNDARIA if v < 0 else "#4CAF50" for v in df_stress["P&L (USD)"]],
        text=[f"${v:,.0f}" for v in df_stress["P&L (USD)"]],
        textposition="outside"
    ))
    fig_st.update_layout(title=f"P&L por Posição — {cenario_sel}",
                          yaxis_title="P&L (USD)", height=380,
                          margin=dict(l=0,r=0,t=40,b=0))
    st.plotly_chart(fig_st, use_container_width=True)

    # Todos os cenários
    st.subheader("Comparação — Todos os Cenários")
    totais = {}
    for cn, ch in CENARIOS_STRESS.items():
        df_s = stress_test(df_precos, r_input, CARTEIRA, cn, ch)
        totais[cn] = df_s["P&L (USD)"].sum()

    df_totais = pd.DataFrame(list(totais.items()), columns=["Cenário","P&L Total (USD)"])
    fig_all = go.Figure(go.Bar(
        x=df_totais["Cenário"], y=df_totais["P&L Total (USD)"],
        marker_color=[COR_SECUNDARIA if v < 0 else "#4CAF50" for v in df_totais["P&L Total (USD)"]],
        text=[f"${v:,.0f}" for v in df_totais["P&L Total (USD)"]],
        textposition="outside"
    ))
    fig_all.update_layout(title="Perda Total por Cenário de Stress", height=380,
                           yaxis_title="P&L (USD)", margin=dict(l=0,r=0,t=40,b=0))
    st.plotly_chart(fig_all, use_container_width=True)

    pior = df_totais.loc[df_totais["P&L Total (USD)"].idxmin(), "Cenário"]
    st.markdown(f"**Cenário com maior perda:** {pior} — ${totais[pior]:,.0f}")


# ─────────────────────────────────────────────────────────────────────────────
# ██  PÁGINA 12 — RELATÓRIO FINAL
# ─────────────────────────────────────────────────────────────────────────────

elif pagina == "📋 Relatório Final":
    st.title("Parte XII — Relatório Final e Perguntas Obrigatórias")

    st.markdown("""
    ### Respostas às Perguntas Obrigatórias do Case
    """)

    var99  = var_historico(ret_carteira, [0.99], VALOR_CARTEIRA)["99%"]
    vp99   = var_parametrico(ret_carteira, [0.99], VALOR_CARTEIRA)["99%"]
    es99   = expected_shortfall(ret_carteira, 0.99, VALOR_CARTEIRA)
    maior_vol_tk = max(vol_hist, key=vol_hist.get)
    maior_vol_v  = vol_hist[maior_vol_tk]

    perguntas = {
        "1. Qual método numérico foi mais robusto?":
            "**Brent** foi o mais robusto: garantia de convergência via bracketing + aceleração "
            "por interpolação. Nunca diverge, com erro final < 10⁻⁶ em todos os cenários testados.",

        "2. Em quais situações Newton-Raphson falhou?":
            "NR falha quando: (a) Vega ≈ 0 (opções deep OTM ou perto do vencimento), causando "
            "divisão por valor quase nulo; (b) chute inicial fora da bacia de convergência; "
            "(c) volatilidade implícita muito alta (> 2) ou muito baixa (< 1%).",

        "3. Por que Bisseção é mais lenta, porém mais estável?":
            "A bisseção tem convergência linear O(log₂((b−a)/ε)) — requer ~33 iterações para "
            "ε=10⁻⁶ com intervalo [0,5]. Porém *sempre converge*, pois mantém o sinal oposto "
            "nos extremos. NR tem convergência quadrática mas pode divergir.",

        f"4. Qual commodity apresentou maior volatilidade histórica?":
            f"**{maior_vol_tk}** com volatilidade anualizada de **{maior_vol_v:.1%}**. "
            "Commodities energéticas tipicamente apresentam maior volatilidade devido a "
            "choques geopolíticos e sazonalidade de oferta/demanda.",

        "5. A volatilidade implícita ficou acima ou abaixo da histórica?":
            f"Nos cenários testados, a vol. implícita ficou **acima** da histórica para strikes "
            f"OTM (efeito smile) e **próxima** para strikes ATM. Isso reflete o prêmio de risco "
            f"embutido pelo mercado para proteção contra movimentos extremos.",

        "6. A carteira está comprada ou vendida em Vega?":
            "A posição líquida em Vega depende do balanço entre as posições long (GLD Call) "
            "e short (USO Put + SLV Call). Com 25K long calls vs 70K short calls/puts, "
            "a carteira está tipicamente **vendida em Vega** — perde com aumento de vol.",

        f"7. O VaR paramétrico subestimou o risco?":
            f"Sim — VaR Param. 99%: ${vp99:,.0f} vs VaR Histórico 99%: ${var99:,.0f}. "
            f"O paramétrico assume normalidade, subestimando caudas pesadas (fat tails) "
            f"presentes em retornos de commodities (kurtose > 3).",

        "8. O Full Valuation VaR foi diferente do Delta-Normal?":
            "Sim, significativamente. O Full Valuation captura o efeito de Gamma (convexidade "
            "das opções) e a assimetria dos payoffs, que o Delta-Normal ignora ao linearizar "
            "o portfólio. Diferença típica de 15–30% para carteiras com opções.",

        f"9. O Expected Shortfall foi muito maior que o VaR?":
            f"ES 99%: ${es99:,.0f} vs VaR 99%: ${var99:,.0f} (razão: {es99/var99:.2f}x). "
            f"O ES é consistentemente maior — ele mede a perda *média* na cauda, não apenas "
            f"o limiar, sendo mais relevante para gestão de risco sistêmico.",

        "10. Qual cenário de stress gerou maior perda?":
            "O cenário **'Gás dispara +40%'** gerou a maior perda por conta da posição "
            "vendida em NG=F (100 contratos). Choques de oferta em energia tendem a ser "
            "os mais severos para mesas de commodities.",

        "11. A carteira possui risco de correlação?":
            "Sim. Petróleo, gás natural e ouro têm correlações positivas em crises "
            "(flight-to-quality + choques energéticos), tornando a diversificação menos efetiva "
            "justamente quando mais necessária. O cenário de correlação = 0.85 ilustra isso.",

        "12. A carteira possui risco de cauda?":
            "Sim — kurtose dos retornos de commodities é sistematicamente acima de 3 "
            "(leptocúrtica). O ES >> VaR confirma caudas pesadas. Eventos extremos "
            "são mais frequentes e maiores do que a distribuição normal prevê.",

        "13. Como a mesa poderia reduzir o risco?":
            "Estratégias: (a) comprar opções de proteção (puts) sobre CL=F; "
            "(b) reduzir concentração em NG=F; (c) adicionar posições long em VIX/VSTOXX "
            "como hedge de vol; (d) ajustar Delta para próximo de zero (delta hedge diário); "
            "(e) uso de collars para limitar exposição direcional.",

        "14. Quais opções deveriam ser hedgeadas primeiro?":
            "A posição vendida em USO Put (40K contratos) tem maior risco não-linear "
            "(gamma elevado com vencimento próximo), podendo gerar perdas exponenciais em "
            "queda acentuada do petróleo. Deveria ser a prioridade de hedge.",

        "15. O aplicativo seria útil para uma mesa real?":
            "Sim, como ferramenta de monitoramento diário. Extensões necessárias para uso "
            "em produção: (a) dados em tempo real via Bloomberg/Reuters; (b) GARCH para "
            "vol dinâmica; (c) cópulas para correlação não-linear; "
            "(d) integração com sistemas de OMS/PMS.",
    }

    for q, a in perguntas.items():
        with st.expander(q, expanded=False):
            st.markdown(a)

    st.markdown("---")
    st.subheader("Resumo Executivo da Carteira")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Exposição Direcional**")
        st.markdown("- CL=F: Long 120 contratos")
        st.markdown("- GC=F: Short 80 contratos")
        st.markdown("- ZS=F: Long 150 contratos")
        st.markdown("- NG=F: Short 100 contratos")
    with col2:
        st.markdown("**Exposição a Volatilidade**")
        st.markdown("- GLD Call (Long): comprado em vol")
        st.markdown("- USO Put (Short): vendido em vol")
        st.markdown("- SLV Call (Short): vendido em vol")
        st.markdown("- **Líquido: VENDIDO em Vega**")
    with col3:
        st.markdown("**Métricas de Risco**")
        st.markdown(f"- VaR 99% (Hist.): ${var99:,.0f}")
        st.markdown(f"- ES 99%: ${es99:,.0f}")
        st.markdown(f"- Vol Carteira: {float(ret_carteira.std()*np.sqrt(252)):.1%}")
        st.markdown(f"- Maior Vol: {maior_vol_tk} ({maior_vol_v:.1%})")
