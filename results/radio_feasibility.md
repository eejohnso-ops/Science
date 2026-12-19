# Radio-search feasibility probe (2026-12-19/20)

Question for the next phase: can this harness contribute to a genuine
radio-pulsar search — re-mining a public archive the way the
literature still does (33 new Parkes pulsars announced 2025; 51 new
pulsars from a GBNCC reanalysis, arXiv 2610.17280, Oct 2026)? The
contribution shape in every such story is *verified algorithm ×
un-mined data × cheap confirmation*; the gate for a basement rig is
**data access**, so that is what was probed. No science claims here —
this is a feasibility record.

## Candidates probed

1. **Parkes HTRU/PMPS raw filterbanks (CSIRO Data Access Portal).**
   Public file collections exist (project P1050 reprocessing series)
   and the literature confirms ongoing harvests. Friction: the portal
   is a JS SPA — public REST probes (`/core/opensearch`, `/dap/ws/...`)
   now all return the SPA shell, not feed data, so automated bulk
   discovery of files from this machine failed. Human-in-the-loop
   download only. Not ruled out, but the automated path is closed.

2. **GBNCC (Green Bank North Celestial Cap).** Archive at NRAO
   Charlottesville; the community pipeline (`ryanslynch/GBNCC-search`,
   last updated 2013) needs MySQL + HPC + archive credentials. Scale is
   tens of TB. The Oct-2026 reanalysis proves the survey still yields,
   but that group had collaboration access. Not basement-accessible.

3. **LOFAR Long Term Archive.** Beamformed pulsar pipelines exist, but
   account-gated and TB-scale. No.

4. **Breakthrough Listen open data archive — GO.** Probed live from
   this machine on 2026-12-19:
   - `http://seti.berkeley.edu/opendata/api/query-files` answers
     unauthenticated queries (telescope/file-type/size filters work;
     the `size` field is bytes mislabeled GB — record the quirk).
   - File download over plain HTTP supports byte ranges (tested
     `Range: bytes=...` -> 206), measured ~6.3 MB/s, files ~1.15 GB
     each, genuine SIGPROC filterbank headers (Parkes 64-m L-band
     1284.5 MHz, 352 channels, 32-bit, 8-beam GUPPI products).
   - Volume at home scale: a single target family ("M") alone returned
     338 filterbank files ≈ 314 GB. Position queries exist (returned 0
     for a GC box — API quirk to investigate, not a blocker).
   - The archive is demonstrably still mined with real instruments
     attached (e.g. the deepest Galactic-Center X-band pulsar search,
     arXiv 2602.08922, used exactly these filterbank products).

## Design fit with the existing program

The BL path fits the harness shape end-to-end:

- **Offline (host, numpy):** SIGPROC filterbank reader + dedispersion
  + folding + periodicity search producing candidate snapshots —
  classical, CPU-only, outside the artifact sandbox by the same
  division used everywhere here.
- **Loop goal:** candidate *ranking* against a hidden split labeled
  known-pulsar (ATNF crossmatch) vs RFI — directly the goal-1 pattern
  (HTRU2 AP 0.92 detector already built there). Anchor suite: empty 0.00,
  memorizer 0.00, hand reference ≥0.90, plus BL diagnostic-pulsar
  observations as free real-pulsar anchors.
- **Deliverable:** a human-checkable ranked candidate list from
  targets with no prior published search — the checkable-object
  contribution, not a claimed discovery.

## Open questions gating goal 9

1. Which BL pointings are genuinely un-mined (target families without
   a published pulsar search)? — catalog walk, one evening.
2. CPU cost of folding: estimate for a 1.15 GB / 9-min file over
   DM × period trials at `nice -n 19`; sets how many files/night.
3. BL baseband vs filterbank products: filterbanks (mid-time-res)
   cover canonical/MSP rates with tsamp ~0.5 ms; confirm before
   committing to a blind period range.
