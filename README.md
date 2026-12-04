# Breakout Radar Forecaster

[![Competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ifulchina-ops/undervisited-radar-r4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ifulchina-ops/undervisited-radar-r4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout". The program reads one snapshot of game records from
`/input/<id>.in` and writes a ranked list of at most 10 eligible game ids
(visits under 25,000) to `/output/<id>.out`: the games it expects to pass
100,000 total visits within the 30 days after the snapshot, likeliest first.

## How it works

- Two ridge regressions predict each eligible game's log visits gained over
  the next 30 days from its 14-day daily trajectory (level, log-linear
  growth slopes, spike/fade shape, 30-day projections under decaying
  growth), its favorites rate and session length (staying power), its age,
  and the platform drift estimated from established games in the same
  snapshot. Both were fitted on the 12 public practice snapshots.
- The two predictions are ensembled and converted to breakout probabilities
  with a probit calibration that includes the platform-drift term, so viral
  weeks raise every game's odds and empty weeks lower them.
- A seeded Monte Carlo simulates breakout outcomes (with a week-level
  latent shift) and chooses the list length that maximises expected pass
  points under the 0.2 / 0.4 / 0.6 score bars, including the empty list
  that an empty week requires.

The program uses only the Python 3.13 standard library, seeds all
randomness, and runs each snapshot in well under the 2-second cap.

## Run

```sh
python3 main.py            # reads /input/*.in, writes /output/*.out
python3 main.py in.json out.json
```
