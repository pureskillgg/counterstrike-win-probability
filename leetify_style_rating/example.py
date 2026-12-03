"""Worked rounds for the Leetify-style rating. Run: python example.py

The first block reproduces the kill splits Leetify's explainer prints, the
second rates one made-up round from start to finish, the third rates a save,
and the fourth shows the two edge rules. Every result is checked, so the file
doubles as a test.
"""

from rating import (
    CT,
    T,
    Blind,
    Damage,
    Death,
    Round,
    Save,
    counted_deaths,
    kill_shares,
    rate_round,
)

CTS = ["ct1", "ct2", "ct3", "ct4", "ct5"]
TS = ["t1", "t2", "t3", "t4", "t5"]
SIDES = {**{p: CT for p in CTS}, **{p: T for p in TS}}


def steps(start, changes, outcome, end):
    """P(CT wins): `start`, then each value from its tick on, then the outcome."""

    def p_ct(tick):
        if tick >= end:
            return outcome
        value = start
        for at, p in sorted(changes.items()):
            if tick >= at:
                value = p
        return value

    return p_ct


def close(got, want, tolerance=0.005):
    assert set(got) == set(want), (got, want)
    for player, value in want.items():
        assert abs(got[player] - value) <= tolerance, (player, got[player], value)


def splits():
    """Leetify's "Kill Credit Scenarios", as fractions of the kill's reward."""
    flat = steps(0.5, {}, 1.0, 9999)

    def shares(damages=(), blinds=(), kills=()):
        rnd = Round(
            SIDES, flat, 0, 9999, CT, damages=list(damages), blinds=list(blinds)
        )
        return kill_shares(rnd, Death(1500, "t1", "ct1"), list(kills))

    # 1. A kill made alone.
    close(shares([Damage(1490, "ct1", "t1", 100)]), {"ct1": 1.0})
    # 2. A teammate did 50 of the damage.
    close(
        shares([Damage(1400, "ct2", "t1", 50), Damage(1490, "ct1", "t1", 50)]),
        {"ct1": 0.769, "ct2": 0.231},
    )
    # 3. Three players did 35 each.
    close(
        shares([Damage(1300, t, "t1", 35) for t in ("ct2", "ct3", "ct1")]),
        {"ct1": 0.692, "ct2": 0.154, "ct3": 0.154},
    )
    # 4. A trade kill: t1 had killed ct2, who did 35 of the damage.
    close(
        shares(
            [Damage(1300, "ct2", "t1", 35), Damage(1490, "ct1", "t1", 65)],
            kills=[(1400, "t1", "ct2")],
        ),
        {"ct1": 0.641, "ct2": 0.359},
    )
    # 5. A trade kill, a flash by ct3, and half the damage by ct4 earlier.
    close(
        shares(
            [Damage(1100, "ct4", "t1", 50), Damage(1490, "ct1", "t1", 50)],
            blinds=[Blind(1450, "ct3", "t1", 3.0)],
            kills=[(1400, "t1", "ct2")],
        ),
        {"ct1": 0.50, "ct2": 0.20, "ct3": 0.15, "ct4": 0.15},
    )
    print("kill splits match Leetify's published scenarios")


def full_round():
    """A post-plant round the Ts win with players alive on both sides."""
    end = 9000
    # P(CT wins) after each event; a real model also drifts between events
    p_ct = steps(
        0.50,
        {
            2000: 0.33,  # t1 kills ct1: 4 CT against 5 T
            2128: 0.47,  # ct2 kills t1, two seconds later: 4 against 4
            5000: 0.30,  # the bomb is planted (no event, no credit)
            6000: 0.18,  # t2 kills ct2
            6500: 0.10,  # t2 kills ct3: 2 CT against 4 T
        },
        outcome=0.0,
        end=end,
    )
    rnd = Round(
        SIDES,
        p_ct,
        freeze_end=1000,
        end=end,
        winner=T,
        deaths=[
            Death(2000, "ct1", "t1"),
            Death(2128, "t1", "ct2"),
            Death(6000, "ct2", "t2"),
            Death(6500, "ct3", "t2"),
        ],
        damages=[
            Damage(1990, "t1", "ct1", 100),
            Damage(1995, "ct1", "t1", 40),  # ct1 hurt t1 before dying
            Damage(2128, "ct2", "t1", 60),
            Damage(5990, "t3", "ct2", 30),
            Damage(6000, "t2", "ct2", 70),
            Damage(6500, "t2", "ct3", 100),
        ],
        blinds=[Blind(6450, "t4", "ct3", 2.5)],  # t4 flashed ct3 for the last kill
    )
    rating = rate_round(rnd)
    for player in CTS + TS:
        print(f"  {player}: {rating[player]:+.2f}")
    close(
        rating,
        {
            # dies (-17), then 40 of the damage on t1 and the traded death
            "ct1": -17.0 + 14.0 * (0.30 * 0.4 + 0.20) / 0.85,
            # the trade kill (+), dies (-12)
            "ct2": 14.0 * (0.35 + 0.30 * 0.6) / 0.85 - 12.0,
            "ct3": -8.0,
            # alive at the end: the 10 points the Ts still lacked, shared by two
            "ct4": -5.0,
            "ct5": -5.0,
            # the opening kill (+17), dies (-14); dead at the end, so no share
            "t1": 17.0 - 14.0,
            # a kill with t3's 30 damage, a kill with t4's flash, the end
            "t2": 12.0 * (0.35 + 0.30 * 0.7) / 0.65 + 8.0 * 0.65 / 0.80 + 2.5,
            "t3": 12.0 * (0.30 * 0.3) / 0.65 + 2.5,
            "t4": 8.0 * 0.15 / 0.80 + 2.5,
            "t5": 2.5,
        },
    )
    assert abs(sum(rating.values())) < 1e-9  # the round's ratings sum to zero
    return rating


def save():
    """ct4 and ct5 saved; their gear lifts their next round from 30% to 40%."""
    credit = rate_round(
        Round(SIDES, steps(0.5, {}, 0.5, 9999), 0, 9999, None),
        Save(
            carried={"ct4": 6000, "ct5": 4000},
            payers=["t2", "t3", "t4", "t5"],
            p_with=0.40,
            p_without=0.30,
        ),
    )
    close(
        {p: v for p, v in credit.items() if v},
        {"ct4": 6.0, "ct5": 4.0, "t2": -2.5, "t3": -2.5, "t4": -2.5, "t5": -2.5},
    )
    print("the save: ct4 +6.00, ct5 +4.00, each of the four Ts alive -2.50")


def edges():
    """A player who left, and a death on the round's last tick."""
    end = 5000
    # t5 left the game early. CT kills the other four; the model moves 0.90 to
    # 0.95 on the last kill, but the side is gone, so it runs to the outcome.
    kills = [Death(1100 + 100 * i, t, "ct1") for i, t in enumerate(TS[:4])]
    rnd = Round(
        SIDES,
        steps(0.5, {1300: 0.90, 1400: 0.95}, 1.0, end),
        1000,
        end,
        CT,
        deaths=kills,
        left={"t5": 1050},
    )
    rating = rate_round(rnd)
    assert abs(rating["t4"] + 10.0) < 1e-9 and rnd.survivors(T) == []

    # The bomb goes off on the end tick and takes ct1; the other CTs live. The
    # death is not counted, so ct1 shares the end of the round as a survivor.
    blast = [Death(end, "ct1")]
    rnd = Round(SIDES, steps(0.3, {}, 0.0, end), 1000, end, T, deaths=blast)
    assert counted_deaths(rnd, blast) == [] and "ct1" in rnd.survivors(CT)
    close(rate_round(rnd), {**{p: -6.0 for p in CTS}, **{p: 6.0 for p in TS}})
    print("edge rules hold: a side ended by a leaver, and a death on the end tick")


if __name__ == "__main__":
    splits()
    print("the round:")
    full_round()
    save()
    edges()
