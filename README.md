# u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Tokocrypto96/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Tokocrypto96/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline forecaster for the make.fun "Undervisited Radar" bounty: it
reads one snapshot of Roblox game records and writes a ranked shortlist
of the games under 25,000 total visits most likely to pass 100,000
visits within the next 30 days.

## How it works

1. **Robust per-game features.** A recent level (median of the last 5
   daily visits, or the last day for games with 2 or fewer days of
   history), sustained growth (recent median vs the 5 days before and
   vs the first 5 days), spike size, favorites share, session length,
   age, days of history, and the visits still needed to reach 100,000.
   Spike and growth features only count for games with enough history;
   new launches are judged on last-day level plus session length and
   favorites share.
2. **Gradient-boosted trees** (`weights.json`, fitted on the 12 public
   practice snapshots) turn the features into a breakout probability
   per game.
3. **Week gate.** The established games' (25,000+ visits) total daily
   drift and median growth separate weeks where nothing breaks out
   (both low) from weeks where games break out. When the gate fires,
   the answer is the empty list — the only passing answer on such a
   week.
4. **Picks.** Eligible games with probability at least 0.15, best
   first, at most 10.

## Usage

```sh
python3 main.py <case-id>     # reads /input/<id>.in, writes /output/<id>.out
python3 main.py <in> <out>    # reads <in>, writes <out>
python3 main.py               # every /input/*.in -> /output/<id>.out
```

Standard library only. No network, no randomness: two runs on the same
input write identical bytes.

## Practice results (official checker, leave-one-week-out)

The shipped model was fitted on all 12 practice snapshots, so its
scores on those same snapshots are optimistic (13/13 pass, total
10.04). The honest out-of-sample estimate below refits the same
pipeline leaving one week out at a time:

| week | kind | score | bar 0.4 |
|------|------|-------|---------|
| p01 | quiet | 0.235 | miss |
| p02 | quiet | 0.000 | miss |
| p03 | quiet | 0.704 | pass |
| p04 | normal | 0.410 | pass |
| p05 | normal | 0.624 | pass |
| p06 | normal | 0.463 | pass |
| p07 | viral | 0.650 | pass |
| p08 | viral | 0.647 | pass |
| p09 | viral | 0.425 | pass |
| p10 | nothing | 1.000 | pass |
| p11 | nothing | 1.000 | pass |
| p12 | nothing | 1.000 | pass |

10 of 12 practice snapshots pass at the 0.4 bar (the two misses are
quiet weeks with only 2 breakouts each). The week gate correctly
empties all three no-breakout weeks.
