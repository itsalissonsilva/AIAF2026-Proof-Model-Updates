"""Small exact matrices for the centered bound and the quadratic separation test."""
from itertools import product
from fractions import Fraction as F
from math import sqrt
import numpy as np
from pair_dual import form, verify, block, opponent
from pair_decisions import order, root, screen


def problem(j):
    y,t,w,h,k=[np.array(list(map(F,v)),dtype=object) for v in
               [[4,3],[4,2],[1,-2],[j,1],[1,3]]]
    eps=F(1,16)
    r,s=y@y+eps,t@t+eps
    return (r,s,y@y,t@t,y@t,w@y,w@t,w@w,h@h,k@k,h@k,F(1,4),
            order(w@y,w@t,r,s)),(y,t,w,h,k,eps)


def test_square_roots_and_order():
    for v in (F(0),F(1,10**50),F(17,5),F(4),F(2**152,3)):
        assert root(v)**2<=v<=root(v,True)**2
    for a,c in product(range(-3,4),repeat=2):
        assert order(a,c,4,1)==((a>2*c)-(a<2*c))


def test_quadratic_bound_against_direct_matrix():
    for j in (-1,2,4):
        p,(y,t,w,h,k,eps)=problem(j)
        b,o=p[-2:]
        rec=screen(p[0],p[1],p[4],p[2],p[3],*p[5:])
        for values in product((-1,0,1),repeat=4):
            M=np.array(values,dtype=object).reshape(2,2)*F(1,8)
            yn,tn=y+M@h,t+M@k
            a,c=w@yn,w@tn
            r,s=yn@yn+eps,tn@tn+eps
            if rec["accepted"]: assert order(a,c,r,s)==o
            if rec["strong"]: assert 32*o*(float(a)/sqrt(r)-float(c)/sqrt(s))>.05
            for lam in [F(-1,10),F(0),F(1,10)]:
                q=F(7,6)
                lower=form(p,q,lam,F(4))
                assert lower is not None and lower<=o*(a-q*c)+lam*(r-q*q*s)
            assert (M*M).sum()<=b*b


def test_invalid_evidence():
    p,_=problem(3)
    assert not opponent(p,["0"]*6)
    assert not opponent(p,["1"]*6)
    assert not verify(p,{})
    assert not verify(p,{"proof":[["0",["0","1","1"]]]})
    assert not block(p,F(1),F(2),F(50),["0","0","0"])
    assert form(p,F(1),F(1),F(1,100)) is None


def test_border_and_no_change():
    p,_=problem(2)
    zero=screen(p[0],p[1],p[4],p[2],p[3],*p[5:-2],F(0),p[-1])
    assert zero["accepted"] and zero["strong"]
    tie=screen(*map(F,[1,1,0,0,0,0,0,1,1,1,0,0]),0)
    assert not tie["accepted"] and not tie["refuted"]
