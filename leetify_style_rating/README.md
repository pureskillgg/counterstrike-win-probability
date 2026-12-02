# A Leetify-style rating on this repository's round win probability

PureSkill.gg's match scoreboard shows a rating for every player, in a column headed **Leetify Rating**: how much the player changed their team's chance of winning a round, in percentage points, averaged over the rounds they played. A rating of +3.00 means the player's actions added three points of round win probability per round. Zero means no net effect.

The idea and the credit rules are [Leetify's](https://leetify.com/blog/leetify-rating-explained/). The win probability is ours: the round model in this repository. This folder describes the calculation in full, with every assumption we made where Leetify's description stops.

- `README.md`: the calculation and its assumptions (this file).
- `rating.py`: the same math as a reference implementation, with no dependencies.
- `example.py`: worked rounds, checked when run (`python example.py`).

The production code is private. It reads match data directly and feeds the model, but its rules are the ones written here; a change to a rule is made in both places.

## Where the rules come from

Leetify publishes how Leetify Rating works, but not the numbers behind it. We read:

- [Leetify Rating, explained](https://leetify.com/blog/leetify-rating-explained/) (25 November 2024), the current description.
- [Leetify Rating update](https://leetify.com/blog/leetify-rating-update/) (25 November 2024) and [the update of 25 February 2026](https://leetify.com/blog/leetify-rating-update-2026-02-25).
- [The rating breakdown](https://leetify.com/blog/rating-breakdown), [the 2022 upgrade](https://leetify.com/blog/rating-upgrade/), and [the original article](https://leetify.com/blog/what-is-leetify-rating/), for the parts the current description leaves out.

From these we took the three kinds of event that hand out rating (kills, rounds that end with players alive on both sides, and saves), who shares each, and in what proportion.

We did not take Leetify's win probability. Theirs is a set of win-rate tables from professional matches, looked up by each team's economy group, the players alive, and which side died last. Only a few cells of those tables are published. Ours is the model this repository is about (`models/winprob_v6_drop_heavy`), which reads 57 inputs on every tick: the players alive, health, armor, weapons, grenades, equipment value, the bomb, the clock, and the map.

**So the number will not match the Leetify Rating on Leetify's own site.** The column carries their name because the rating and its rules are theirs; the values come from our model. We made no attempt to reproduce their values. See [How this differs from Leetify Rating](#how-this-differs-from-leetify-rating).

## The calculation

All changes are in points: a win probability change of 0.01 is one point. `P(t)` is the model's probability that the CT side wins the round at tick `t`, as the match viewer shows it:

- the model's value on the round's last scored tick at or before `t`, rounded to 4 decimals. Every tick from the round's start is scored. With no bomb planted, scoring stops 116 seconds after the freeze time ends and the last value is held.
- from the round's end tick on, the outcome: 1 when CT won, 0 when T won.

A side's probability is `P` for CT and `1 - P` for T.

### 1. Deaths

Each player's first death in a round counts, if it happens at or before the round's end tick. A death on the end tick itself counts only when it leaves the victim's side with nobody alive. Otherwise the round was decided another way on that tick (the bomb, a defuse, or the clock), and the player counts as alive at the round's end.

A player who left the game without dying stops counting one second after they were last seen: from then on they cannot keep a side alive, share a reward, or survive the round.

**The change.** For a death at tick `t`, the change is the other side's gain on that tick:

```
change = P_other(t) - P_other(t - 1)
```

Three adjustments:

1. **The death that ends a side.** When the death leaves the victim's side with nobody alive and the other side wins the round, the change runs all the way to the outcome: `1 - P_other(t - 1)`. This holds even when a bomb is still to be defused.
2. **A side that dies and wins anyway.** When the death leaves the victim's side with nobody alive but that side wins the round (the bomb goes off), the change is 0. The death cost nothing.
3. **Never negative.** A change below 0 is set to 0, so a kill never costs the players who made it and a death never pays the victim.

Deaths of the same side on the same tick share that tick's change equally.

**Who pays.** The victim loses the whole change. Nobody else on the victim's team loses anything.

**Who gains.** The other side shares the same amount, in four parts:

| Part | Share | Who |
| --- | --- | --- |
| Kill | 35% | The killer. |
| Damage | 30% | Every player on the killer's side who damaged the victim earlier in the round, in proportion to the health they removed. The killer's own damage counts. A player who has since died still collects. |
| Traded death | 20% | The killer's teammates whom the victim killed in the 5 seconds before, equally. |
| Flash assist | 15% | The player on the killer's side whose flashbang blinded the victim for more than 1.05 seconds, if the victim was still inside that time when they died. The latest such flash counts, and it can be the killer's own. |

A part nobody holds is left out and the others are scaled up to 100%. A kill made alone is 35/65 kill and 30/65 damage, all to the killer. A trade kill with no flash is 41.2% kill, 35.3% damage, and 23.5% traded death.

**A death with no enemy killer** (a fall, the bomb, a team kill, a disconnect) is shared the same way among whoever on the other side holds a part: the players who damaged the victim, and the flash assister. When nobody on the other side holds a part, its living players share the change equally.

### 2. A round that ends with players alive on both sides

This covers the bomb exploding with CTs alive, a defuse with Ts alive, and time running out.

```
remaining = 1 - P_winner(t_last)
```

`t_last` is the tick of the round's last death, or the end of the freeze time when nobody died. The winners' survivors share `remaining` equally. It is taken equally from the losers' survivors.

A survivor is a player with no counted death who was still in the game in the round's last second. A player killed by the bomb after the round is decided is a survivor.

When either side has no survivor, nothing is handed out here: the last kill already took the round to its outcome.

### 3. Saves

A save is a round whose losing side has survivors, with at least one winner alive, followed by another round.

1. **What was carried.** For each surviving loser, the value of their equipment on the first tick of the next round, less $200 for the default pistol every player starts with. A survivor who carried nothing more is not a saver, and neither is one who has left by the end of the freeze time. After a side switch the game resets everyone's equipment, so no save is counted there.
2. **What it was worth.** The savers' team's win probability at the end of the next round's freeze time, minus the same thing with the carried gear taken out of the model's inputs:

   ```
   value = P_team(with the gear) - P_team(without it)
   ```

   Taken out of the team's totals: the equipment value, the armor (the count and the points), helmets, defuse kits, the primary weapon (the player then counts as having none), and the grenades by type. Nothing else changes. A value below 0 is set to 0.

   A vest the saver replaced during the freeze time was not saved: the armor stays in, and the vest's $650 comes off the value carried. A helmet carried with it still counts as saved.
3. **Who gains.** The savers share the value in proportion to what each carried.
4. **Who pays.** The winners' survivors of the round of the save, equally, for letting them leave.

Both sides of a save are booked to the round the save happened in.

### 4. From rounds to the scoreboard

- A player's **round rating** is the sum of everything above for that round. It can pass +100 in a round where teammates lost ground that the player then won back.
- A player's **match rating** is the average of their round ratings over the rounds they were on a side.
- The scoreboard shows the average over the rounds up to the one on screen, with a sign and two decimals: `+2.15`.

Every event gives out exactly what it takes, so the ratings of a round add up to zero across its players. Each rating is rounded to two decimals, so the published values can miss zero by a few hundredths.

## Assumptions

Leetify's articles leave these open, or describe something our model changes. Each line is a choice we made.

| Topic | What Leetify says | What we do |
| --- | --- | --- |
| Win probability | Win-rate tables by economy group, players alive, and which side died last, from professional matches. Mostly unpublished. | This repository's model, evaluated on the tick before and the tick of each death. |
| What moves the probability | Only kills and the round's end. | The model also moves with damage, the bomb plant, the clock, and equipment. Those moves between events are credited to nobody, except after the last death (see the next line). |
| End of round | The remaining win probability goes to the surviving winners and comes from the surviving losers, equally. | The same, measured from right after the last death. That includes what the model added for the plant or the clock after that death, which is the part "won through the objective". |
| Bomb plant and defuse | Not events. The defuser gets nothing extra. | The same. |
| A trade | Not defined. | The victim killed the teammate at most 5 seconds earlier. Several traded teammates split the share equally. |
| A flash assist | Leetify's own definition: includes the killer's own flash, excludes half-blind players. No thresholds given. | Blinded for more than 1.05 seconds by the killer's side, and still inside that time at death. |
| Damage share | In proportion to damage, including damage from earlier in the round. | The same, on health removed, capped at the health the victim had. The 2022 rule that counted up to 50 points of overkill is not applied; the current examples do not use it. |
| Kill order | Since November 2024, kills are processed one at a time. | The same. Deaths on the same tick share the tick's change. |
| The kill that ends the round | Brings the winners to 100%, also after a plant when there is time to defuse. | The same, whenever the killer's side goes on to win. |
| The last T dying after the plant | Since February 2026, not punished when the bomb then wins the round. Details not given. | The change of that death is 0 for everyone. |
| A kill the probability counts against the killer | Cannot happen in their tables. | Can happen in a model, rarely. The change is set to 0. |
| Team kills, falls, the bomb, disconnects | Not covered. | The victim pays; the other side's damage dealers and flash assister share, or its living players when there are none. |
| A player who leaves mid-round | Not covered. | Stops counting as alive one second after they were last seen. |
| A death on the round's last tick | Not covered. | Counts only when it ends the victim's side. Otherwise the player is a survivor. |
| Kills after the round is decided | Not covered. | Worth 0: the probability is already the outcome. |
| End-of-round shares for players who died during a retake | A "relevance factor" in 2022; survivors only in the current text. | Survivors only. |
| The value of a save | The next round's starting win probability with and without the saved gear. How "without" is built is not given. | The model's inputs at the end of the next freeze time, with the carried gear removed and nothing bought in its place. A vest the saver replaced in the freeze time stays in. |
| Cap on a save's reward | In 2022, no more than the previous end-of-round reward. Not restated since. | No cap. |
| Which round a save belongs to | The reward is described as given at the start of the next round; the penalty is shown on the round of the save. | Both on the round of the save. |
| A save with no winner left alive | Not covered. | No save is counted, so the round still adds up to zero. |
| Rounds a player missed | Not covered. | The average runs over the rounds the player was on a side. |
| Modes and maps | Not covered. | Every match the model scores is rated, including two-against-two matches and maps outside the model's seven, where the model is less sure of itself. |

## How this differs from Leetify Rating

- **A different win probability.** This is the whole difference in the numbers. Our model sees equipment, health, the bomb, and the clock, so the same kill is worth a different amount than in a table of players alive and economy groups.
- **A wider spread.** On 36 five-a-side matches from our regression set (722 rounds), a player's match rating had a standard deviation of 5.4 points. About one player-match in six was above +5 and one in six below -5. Leetify's published benchmarks for their rating do not apply to this one.
- **Not validated against Leetify.** Nothing here was compared with ratings from Leetify's site.

What the three kinds of event contribute, as the average size (ignoring sign) per player per round in those 36 matches: deaths 12.2 points, round endings 0.17, and saves 0.08. A save was worth 8.1 points at the median over 41 saves, and a round ending with both sides alive 3.2 points at the median over 55 such rounds (both counts include 14 two-against-two matches).

## A worked round

From `example.py`. The Ts win a post-plant round with four alive against two. `P` is CT's win probability after each event.

| Tick | Event | P(CT) | Change | Who gets what |
| --- | --- | --- | --- | --- |
| 1000 | Freeze time ends | 0.50 | | |
| 2000 | t1 kills ct1 alone | 0.33 | T +17 | t1 +17.00, ct1 -17.00 |
| 2128 | ct2 kills t1. ct1 had done 40 of the damage, and t1 had killed ct1 two seconds before | 0.47 | CT +14 | ct2 +8.73 (kill, 60 damage), ct1 +5.27 (40 damage, traded death), t1 -14.00 |
| 5000 | Bomb planted | 0.30 | none | No event |
| 6000 | t2 kills ct2 after t3 did 30 damage | 0.18 | T +12 | t2 +10.34, t3 +1.66, ct2 -12.00 |
| 6500 | t2 kills ct3, blinded by t4's flash | 0.10 | T +8 | t2 +6.50, t4 +1.50, ct3 -8.00 |
| 9000 | Bomb explodes with ct4 and ct5 alive | 0 | T +10 remaining | t2, t3, t4, t5 +2.50 each; ct4, ct5 -5.00 each |

Round ratings: t2 +19.34, t3 +4.16, t4 +4.00, t1 +3.00, t5 +2.50, ct2 -3.27, ct4 -5.00, ct5 -5.00, ct3 -8.00, ct1 -11.73. They add up to zero.

The 17 points CT lost between the plant and the first post-plant kill belong to no kill. In Leetify's tables the plant moves nothing, so that swing would sit inside the kills around it.
