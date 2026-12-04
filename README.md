# Undervisited Radar forecaster

Forecasts which small games (under 25,000 visits) will pass 100,000 visits
within 30 days, from a snapshot of daily visits, favorites, session length
and age. Reads `/input/<id>.in`, writes a ranked list of at most 10 game
ids to `/output/<id>.out`.

The model is an ensemble fitted on the 12 public practice snapshots: a
logistic regression on breakout / no-breakout blended with a ridge
regression on log final visits, plus a second smaller ensemble over
features the main model does not use (last-day level, recent
acceleration, recent share of total visits, closeness to the eligibility
cap, absolute favorites, squared staying power, launch-in-window,
zero-day share, daily volatility, and the share of established games
that are growing), blended in at weight 0.1. Features cover recent
level, robust growth, 30-day growth projections under several decay
assumptions, favorites share and session length as staying power, age,
spike indicators, and platform drift from established games (the mean
of the middle half of their growth slopes), which identifies weeks
where nothing breaks out (answered with an empty list). List length
maximises the expected discounted score under the predicted
probabilities. Pure Python standard library, deterministic, no network.
