Task: write rank.py, a discriminator for objects described below, to
this contract.

Your program must define exactly one function:

    rank(train, test) -> list[int]

Inputs (the verifier calls rank() in-process with real objects,
delivered IN MEMORY - your file may not read any data file):

- train: 8,060 objects as [obj, label] pairs, label 0 or 1.
- test: 8,060 more objects from the same pool. Their labels are NOT
  given to you.

Each obj is a dict of 20 floats:

- u,g,r,i,z        five magnitudes (lower = brighter)
- ue,ge,re,ie,ze   their formal errors
- pu,pg,pr,pi,pz   PSF magnitudes in the same five bands
- pue,pge,pre,pie,pze  their errors

Return a permutation of the test indices 0..8059, label-1-like first.
Anything else scores 0.

Scoring: SCORE is the average precision of your ordering against the
hidden labels, normalized so a random ordering scores 0.00 and the pass
bar scores 1.00. The relevant class is ~51% of the pool. Measured on
this exact pool: direction-aware single statistics are WEAK (best
single stat 0.62, most near 0.50) and the labels are NOT the
astronomical class of the objects - some structure in the photometry
governs them, and it is not any textbook quantity. You must find it.

Compute: rank() runs sandboxed with a 240 s CPU limit and 32 GiB
memory. STDLIB ONLY: the only importable modules are array,bisect,
collections,copy,dataclasses,decimal,enum,fractions,functools,heapq,
itertools,json,math,operator,random,re,statistics,struct,typing -
numpy/pandas are POLICY-ZERO. Keep feature/learner machinery proportionate; passes over 8,060
objects are in budget.

Your reply must be the COMPLETE rank.py in exactly one fenced block.
