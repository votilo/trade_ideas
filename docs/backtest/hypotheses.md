# Pre-registered hypotheses (written before the monthly backtest ran)

Frozen code: branch `v1-frozen` (v1 rules). v2 rules as implemented in trade_ideas.py (RULES=v2), described on the
report's Rules tab (7b). Out-of-sample era for anything that learns from past trades: 2016-01 onward. Nothing below
is changed after seeing results.

H1  Regime fit: qualifying trades WITH the regime beat those AGAINST it (net, month-clustered 95% range of the
    difference excludes zero), and the sign holds in 2016+.
H2  Liquidity direction of travel: the 13-week change of the v2 score has a higher rank correlation with the next
    3 months of SPY and QQQ than the level, in the full period and in 2016+.
H3  Timing: CONFIRMED beats FRESH (net mean), in the full period and in 2016+.
H4  Conviction: average monthly rank IC of conviction with net trade return > 0 with t > 2.
H5  Expected value: average monthly rank IC of the walk-forward EV (after safety margin) > 0 with t > 2 (2016+).
H6  Books (PRIMARY): v2 book Sharpe > v1 book Sharpe in 2016+.
    SECONDARY: v2 best ideas beat random picks matched on date, direction and volatility band, and the
    month-clustered 95% range of the v2 best-idea mean is above zero (2016+).
Decision: adopt v2 for the live report only if H6 primary passes. Keep the "not validated" banner unless H6
secondary passes too. Report every hypothesis, pass or fail.
