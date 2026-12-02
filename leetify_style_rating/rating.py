"""A Leetify-style rating on a round win probability: reference implementation.

How much each player moved their team's chance of winning a round, in
percentage points. README.md in this folder explains every rule and
assumption; this file is the same math in runnable form, with no
dependencies. The production implementation is private and reads match data
directly; a change to a rule there is made here too.

The caller supplies the win probability: `p_ct(tick)` is P(CT wins the
round) at a tick, and must give the round's outcome (1.0 or 0.0) from the
round's end tick on. Every player an event names must be in `Round.sides`.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Optional

CT, T = "CT", "T"
SIDES = (CT, T)

# Leetify's split of a kill's reward. A part nobody holds is left out and the
# others are scaled up.
WEIGHTS = {"kill": 0.35, "damage": 0.30, "traded": 0.20, "flash": 0.15}
TICKS_PER_SECOND = 64
TRADE_TICKS = 5 * TICKS_PER_SECOND  # a kill trades a death up to 5 seconds old
BLIND_SECONDS_MIN = 1.05  # a shorter flash is no flash assist
PRESENT_TICKS = TICKS_PER_SECOND  # a player unseen for longer has left the game
POINTS = 100.0  # a probability change of 0.01 is one point


def other(side):
    return T if side == CT else CT


def for_side(p_ct, side):
    """P(side wins) from P(CT wins)."""
    return p_ct if side == CT else 1.0 - p_ct


@dataclass
class Death:
    tick: int
    victim: str
    killer: Optional[str] = None  # None for a fall, the bomb, a disconnect


@dataclass
class Damage:
    tick: int
    attacker: str
    victim: str
    health: float  # health removed, capped at what the victim had


@dataclass
class Blind:
    tick: int
    thrower: str
    victim: str
    seconds: float


@dataclass
class Round:
    sides: dict  # player -> CT or T
    p_ct: Callable[[int], float]
    freeze_end: int
    end: int
    winner: Optional[str]
    deaths: list = field(default_factory=list)  # every death; counted() filters
    damages: list = field(default_factory=list)
    blinds: list = field(default_factory=list)
    # player -> the last tick they were seen in the round, for players who
    # left the game without dying; a player not listed was there to the end
    left: dict = field(default_factory=dict)

    def present(self, player, tick):
        """Whether the player is still in the game at the tick."""
        return self.left.get(player, self.end) >= min(tick, self.end) - PRESENT_TICKS

    def living(self, side, tick, dead):
        """The side's players in the game at the tick and not among the dead."""
        return [
            player
            for player, on in self.sides.items()
            if on == side and player not in dead and self.present(player, tick)
        ]

    def counted(self):
        """The deaths that count (counted_deaths), in tick order."""
        return counted_deaths(self, self.deaths)

    def survivors(self, side):
        """The side's players alive at the round's end."""
        return self.living(side, self.end, {death.victim for death in self.counted()})


@dataclass
class Save:
    """The losers' survivors of a round, and the gear they carried into the
    next one. `p_with` and `p_without` are their team's win probability at the
    end of the next round's freeze time, with that gear and with it taken out
    of the model's inputs."""

    carried: dict  # saver -> value of the gear carried, above the default pistol
    payers: list  # the winners' survivors
    p_with: float
    p_without: float


def counted_deaths(rnd, deaths):
    """The deaths that count: each player's first death in the round, up to
    the round's end tick.

    A death on the end tick itself counts only when it leaves its side with
    nobody alive (the kill that ends the round). When the side still has
    someone, the round was decided another way on that tick, and the player
    counts as alive at its end, as a player the bomb kills does.
    """
    seen, counted = set(), []
    for death in sorted(deaths, key=lambda death: (death.tick, death.victim)):
        if death.tick > rnd.end or death.victim in seen:
            continue
        seen.add(death.victim)
        counted.append(death)
    for side in SIDES:
        dead = {d.victim for d in counted if rnd.sides[d.victim] == side}
        if rnd.living(side, rnd.end, dead):
            counted = [
                d
                for d in counted
                if not (d.tick == rnd.end and rnd.sides[d.victim] == side)
            ]
    return counted


def kill_shares(rnd, death, kills):
    """Who shares a death's reward, as fractions that sum to 1.

    `kills` holds the round's earlier kills by an enemy, as (tick, killer,
    victim). Empty when nobody on the other side had a hand in the death.
    """
    side = rnd.sides[death.victim]
    enemy = other(side)
    killer = death.killer if rnd.sides.get(death.killer) == enemy else None
    parts = {}
    if killer is not None:
        parts["kill"] = {killer: 1.0}

    damage = defaultdict(float)
    for hit in rnd.damages:
        if (
            hit.victim == death.victim
            and rnd.sides.get(hit.attacker) == enemy
            and hit.tick <= death.tick
            and hit.health > 0
        ):
            damage[hit.attacker] += hit.health
    if damage:
        total = sum(damage.values())
        parts["damage"] = {player: dealt / total for player, dealt in damage.items()}
    elif killer is not None:
        parts["damage"] = {killer: 1.0}

    if killer is not None:
        traded = [
            dead
            for tick, by, dead in kills
            if by == death.victim
            and rnd.sides[dead] == enemy
            and dead != killer
            and 0 <= death.tick - tick <= TRADE_TICKS
        ]
        if traded:
            parts["traded"] = {dead: 1.0 / len(traded) for dead in traded}

    flashes = [
        blind
        for blind in rnd.blinds
        if blind.victim == death.victim
        and rnd.sides.get(blind.thrower) == enemy
        and blind.seconds > BLIND_SECONDS_MIN
        and blind.tick <= death.tick <= blind.tick + blind.seconds * TICKS_PER_SECOND
    ]
    if flashes:
        parts["flash"] = {max(flashes, key=lambda blind: blind.tick).thrower: 1.0}

    weight = sum(WEIGHTS[part] for part in parts)
    shares = defaultdict(float)
    for part, split in parts.items():
        for player, fraction in split.items():
            shares[player] += WEIGHTS[part] / weight * fraction
    return dict(shares)


def death_credit(rnd):
    """The round's credit from its deaths: {player: points}."""
    deaths = rnd.counted()
    credit = defaultdict(float)
    dead = set()
    last_death = {
        side: max((d.tick for d in deaths if rnd.sides[d.victim] == side), default=None)
        for side in SIDES
    }
    kills = []
    for tick in sorted({death.tick for death in deaths}):
        group = [death for death in deaths if death.tick == tick]
        before, after = rnd.p_ct(tick - 1), rnd.p_ct(tick)
        dead.update(death.victim for death in group)
        for side in SIDES:
            victims = [death for death in group if rnd.sides[death.victim] == side]
            if not victims:
                continue
            enemy = other(side)
            swing = for_side(after, enemy) - for_side(before, enemy)
            if not rnd.living(side, tick, dead) and last_death[side] == tick:
                # The side is gone. That wins the other side the round, even
                # with a bomb still to defuse; and when the round goes to the
                # side that died (the bomb), the last death cost it nothing.
                if rnd.winner == enemy:
                    swing = 1.0 - for_side(before, enemy)
                elif rnd.winner == side:
                    swing = 0.0
            # a kill never costs its makers, a death never pays the victim;
            # deaths of one side on one tick share the tick's change
            points = max(swing, 0.0) * POINTS / len(victims)
            for death in victims:
                shares = kill_shares(rnd, death, kills)
                if not shares:
                    # nobody on the other side had a hand in it: its living
                    # players share it equally
                    living = rnd.living(enemy, tick, dead)
                    shares = {player: 1.0 / len(living) for player in living}
                if not shares:
                    continue
                credit[death.victim] -= points
                for player, share in shares.items():
                    credit[player] += points * share
        for death in group:
            if rnd.sides.get(death.killer) == other(rnd.sides[death.victim]):
                kills.append((tick, death.killer, death.victim))
    return dict(credit)


def end_credit(rnd):
    """The round's credit for ending with players alive on both sides."""
    deaths = rnd.counted()
    credit = defaultdict(float)
    if rnd.winner not in SIDES:
        return {}
    winners, losers = rnd.survivors(rnd.winner), rnd.survivors(other(rnd.winner))
    if not winners or not losers:
        return {}
    # what the winners still lacked right after the last death (at the end of
    # the freeze time when nobody died)
    since = max((death.tick for death in deaths), default=rnd.freeze_end)
    left = 1.0 - for_side(rnd.p_ct(since), rnd.winner)
    points = max(left, 0.0) * POINTS
    for player in winners:
        credit[player] += points / len(winners)
    for player in losers:
        credit[player] -= points / len(losers)
    return dict(credit)


def save_credit(save):
    """A save's credit, booked to the round of the save."""
    credit = defaultdict(float)
    points = max(save.p_with - save.p_without, 0.0) * POINTS
    total = sum(save.carried.values())
    if total <= 0 or not save.payers:
        return {}  # nothing carried, or nobody to pay for it
    for player, value in save.carried.items():
        credit[player] += points * value / total
    for player in save.payers:
        credit[player] -= points / len(save.payers)
    return dict(credit)


def rate_round(rnd, save=None):
    """A round's rating for every player on a side: {player: points}."""
    rating = {player: 0.0 for player in rnd.sides}
    parts = [death_credit(rnd), end_credit(rnd)]
    if save is not None:
        parts.append(save_credit(save))
    for part in parts:
        for player, points in part.items():
            rating[player] = rating.get(player, 0.0) + points
    return rating


def match_rating(round_ratings):
    """A player's match rating: the average of their round ratings (0 with
    no rounds)."""
    return sum(round_ratings) / len(round_ratings) if round_ratings else 0.0
