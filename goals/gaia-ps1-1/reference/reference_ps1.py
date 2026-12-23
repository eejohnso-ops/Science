#!/usr/bin/env python3
"""Declared reference artifact for gaia-ps1-1 (anchor, deliberately simple):
rank by the LARGEST per-band mean-stack stdev. Pure-python, cap-trivial."""


def rank(train, test):
    # feature order (32): per band g,r,i,z,y -> mean,err,std,min,max,npt,
    # then nstackdetections, ndetections. std positions: 2, 8, 14, 20, 26.
    STD = (2, 8, 14, 20, 26)
    key = [max(x[j] for j in STD) for x in test]
    return sorted(range(len(test)), key=lambda i: -key[i])
