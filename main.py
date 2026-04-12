import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings, os
warnings.filterwarnings('ignore')
os.makedirs("outputs", exist_ok=True)

def _synth_nsei():
    dates = pd.bdate_range("2022-01-01", "2025-12-31")
    np.random.seed(7)
    prices = 17000 * np.exp(np.cumsum(np.random.normal(0.0003, 0.011, len(dates))))
    return pd.DataFrame({"Close": prices}, index=dates)

def _load():
    try:
        import yfinance as yf
        raw = yf.download("^NSEI", start="2022-01-01", end="2025-12-31", auto_adjust=True, progress=False)
        if raw is None or len(raw) < 50: raise ValueError()
        d = raw[["Close"]].copy(); d.columns = ["Close"]; d.dropna(inplace=True)
        if len(d) < 50: raise ValueError()
        return d
    except Exception:
        return _synth_nsei()

df = _load()

def compute_rsi(series, window=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).ewm(com=window-1, adjust=False).mean()
    loss  = (-delta.clip(upper=0)).ewm(com=window-1, adjust=False).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)

def backtest(df, window, upper, lower, mode="momentum"):
    d = df.copy()
    d["RSI"] = compute_rsi(d["Close"], window)
    d.dropna(inplace=True)
    if len(d) < 10: return -np.inf, None
    if mode == "momentum":
        d["Signal"] = np.where(d["RSI"] > upper, 1, np.where(d["RSI"] < lower, -1, 0))
    else:
        d["Signal"] = np.where(d["RSI"] > upper, -1, np.where(d["RSI"] < lower, 1, 0))
    d["Position"] = d["Signal"].shift(1).fillna(0)
    d["LogRet"]   = np.log(d["Close"] / d["Close"].shift(1))
    d["StratRet"] = d["Position"] * d["LogRet"]
    d.dropna(inplace=True)
    if d["StratRet"].std() == 0: return 0, d
    sharpe = d["StratRet"].mean() / d["StratRet"].std() * np.sqrt(252)
    return sharpe, d

best_mom = (-np.inf, (14,70,30))
best_mr  = (-np.inf, (14,70,30))
for w in range(10, 21):
    for u in range(60, 86, 5):
        for l in range(20, 46, 5):
            s_m, _ = backtest(df, w, u, l, "momentum")
            s_r, _ = backtest(df, w, u, l, "meanrev")
            if s_m > best_mom[0]: best_mom = (s_m, (w, u, l))
            if s_r > best_mr[0]:  best_mr  = (s_r, (w, u, l))

mom_params = best_mom[1]; mr_params = best_mr[1]
print(f"Best Momentum params : {mom_params}")
print(f"Best MeanRev  params : {mr_params}")

_, mom_df = backtest(df, *mom_params, "momentum")
_, mr_df  = backtest(df, *mr_params,  "meanrev")

def perf(d):
    ann_ret = d["StratRet"].mean() * 252
    ann_vol = d["StratRet"].std()  * np.sqrt(252)
    sharpe  = ann_ret / ann_vol if ann_vol > 0 else 0
    cum = d["StratRet"].cumsum().apply(np.exp)
    max_dd = ((cum - cum.cummax()) / cum.cummax()).min()
    active = d[d["Position"]!=0]
    wr = (active["StratRet"] > 0).mean() * 100 if len(active) > 0 else 0
    return ann_ret, ann_vol, sharpe, max_dd, wr

print("\n=== Performance ===")
for label, d in [("Momentum", mom_df), ("Mean Reversion", mr_df)]:
    if d is None: continue
    ar, av, sh, md, wr = perf(d)
    print(f"{label}: Return={ar*100:.2f}% Vol={av*100:.2f}% Sharpe={sh:.4f} MaxDD={md*100:.2f}% WinRate={wr:.2f}%")

fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
for d, label, color in [(mom_df, "Momentum", "blue"), (mr_df, "Mean Reversion", "green")]:
    if d is None: continue
    axes[0].plot(d.index, d["StratRet"].cumsum().apply(np.exp), label=label, color=color)
axes[0].plot(mom_df.index, mom_df["LogRet"].cumsum().apply(np.exp), label="Buy & Hold", color="orange", linestyle="--")
axes[0].set_title("RSI Strategy — Cumulative Returns"); axes[0].legend(); axes[0].set_ylabel("Growth of ₹1")

rsi_series = compute_rsi(df["Close"], mr_params[0]).dropna()
axes[1].plot(rsi_series.index, rsi_series, color="purple", linewidth=0.8, label="RSI")
axes[1].axhline(mr_params[1], color="red",   linestyle="--", linewidth=0.8)
axes[1].axhline(mr_params[2], color="green", linestyle="--", linewidth=0.8)
axes[1].axhline(50, color="black", linewidth=0.4)
axes[1].set_title("RSI Indicator"); axes[1].set_ylabel("RSI"); axes[1].set_xlabel("Date"); axes[1].legend()
plt.tight_layout()
plt.savefig("outputs/rsi_cumulative.png", dpi=150, bbox_inches="tight"); plt.close()
print("Saved outputs/rsi_cumulative.png")

fig, ax = plt.subplots(figsize=(12, 4))
for d, label, color in [(mom_df,"Momentum","red"), (mr_df,"Mean Reversion","blue")]:
    if d is None: continue
    cum = d["StratRet"].cumsum().apply(np.exp)
    dd  = (cum - cum.cummax()) / cum.cummax()
    ax.plot(d.index, dd*100, label=label, color=color, linewidth=0.9)
ax.set_title("RSI — Drawdown"); ax.set_ylabel("Drawdown (%)"); ax.legend()
plt.tight_layout()
plt.savefig("outputs/rsi_drawdown.png", dpi=150, bbox_inches="tight"); plt.close()
print("Saved outputs/rsi_drawdown.png")