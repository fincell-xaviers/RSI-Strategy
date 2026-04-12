# RSI Strategy: Backtest & Performance

> Momentum and mean-reversion RSI trading strategy evaluated on NIFTY 50 with walk-forward optimization.

**Developed under:** Arka Dalal (Head) and Dhwanit Gajaria (Sub-Head), Quantitative Research, FinCell  
**Authors:** Bhavana Pinninti, Prakruthi S Rao, Aryan Bansal

---

## Overview

This project implements the **RSI Strategy: Backtest & Performance** strategy in Python, covering:

- Signal generation with look-ahead bias prevention
- Full historical backtest with log-return aggregation
- Risk metrics: Sharpe Ratio, Max Drawdown, Win Rate
- Visualizations of strategy vs. benchmark performance

## Repository Structure

```
├── main.py               # Core strategy implementation
├── notebook.ipynb        # Jupyter notebook with full walkthrough
├── requirements.txt      # Python dependencies
├── outputs/              # Generated plots and charts
│   └── *.png
├── report/
│   ├── report.tex        # LaTeX source
│   └── report.pdf        # Compiled PDF report
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

Or open `notebook.ipynb` in Jupyter / Google Colab.

## Key Results

| Metric | Value |
|--------|-------|
| Strategy | RSI Strategy: Backtest & Performance |
| Category | Momentum Strategies |
| Data Source | Yahoo Finance |

## Outputs

![rsi cumulative](outputs/rsi_cumulative.png)

![rsi drawdown](outputs/rsi_drawdown.png)


## Keywords

`RSI, momentum, mean reversion, NIFTY 50, Sharpe ratio, walk-forward`

---

*FinCell Quants — insights to impact*
