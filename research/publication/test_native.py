"""Check boundaries in the unscaled study and the secondary selection rule."""
from fractions import Fraction as F
from native_endpoint_check import bounds,winner
from native_single import choose
from native_analysis import ci,OLD
import numpy as np


def test_interval_at_exact_cutoff_and_either_sign():
    for sign in (1,-1):
        a,b=bounds(sign,399,1,1,1)
        assert a<=F(sign,20)<=b
        assert b-a<=F(1,2**44)
        a,b=bounds(2*sign,3,1,1,1)
        assert a==b==sign


def test_integer_winner_rounding_limit():
    # Width 2, maxima 4 and 5. A gap of 19 is exactly the conservative limit.
    assert winner(4,2,1,[3,35,16,2,5],3)==(0,0)
    assert winner(4,2,1,[3,36,16,2,5],3)==(2,F(1,8))
    assert winner(4,2,1,[3,34,16,2,5],3)[0]<0


def test_single_read_uses_distinct_seeds_before_count():
    summary=dict(by_fit={"1":dict(passes=True),"2":dict(passes=True),"3":dict(passes=False)},events=[])
    assert choose(summary)==OLD
    def add(u,seed,i):
        summary["events"].append(dict(unit=u,key=str(seed),seed=seed,i=i))
    for i in range(10):add(1,1,i)
    add(1,3,7)
    for u in (5,4):
        add(u,1,2)
        add(u,2,2)
    assert choose(summary)==4
    add(5,1,3)
    assert choose(summary)==5


def test_crossed_constant_interval():
    assert ci(np.ones((4,8)))==[1.,1.,1.]
