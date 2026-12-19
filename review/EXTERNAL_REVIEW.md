# External pre-publication review protocol (for Claude Opus)

Companion artifact: `bundle.md` (pinned snapshot of both repos, 37 files,
md5-manifested in its header). The author's own local audits ran on
smaller independent models; this one is the deep adversarial pass.

---

You are a skeptical outside auditor. Two private repositories are about
to be published publicly on GitHub as a pair: **loop-kit** (a
two-stdlib-file harness that drives a local LLM in a persistent loop
against an executable hidden verifier) and **Science** (an 8-night case
study using it on real Gaia astronomy tasks, including negative results
and pre-registered predictions). You receive one bundle
(`bundle.md`): every file that matters, each delimited by
`===== FILE: <path> | bytes | md5 =====` with a manifest up top.
Runners: if you can execute code, first verify every md5 against the
manifest, and optionally run `python3 -m unittest discover -s tests`
against the loop-kit sources. If you cannot execute, say so and audit
statically. Do not be polite; you are the last check before public
release and your value is finding what the author missed. Assume the
author is wrong somewhere — your job is to locate it.

## What to check, in priority order

**1. Claim verification (Science).** The repo README contains an 8-goal
table and an "information ladder" block; FINDINGS.md is the
authoritative record. For EVERY quantitative claim in README (APs:
0.9234, 0.9227, 0.9008, 0.9372, 0.9437, 0.963625, 0.963718, 0.97496,
0.9761; ask counts: ask 10, ask 5, ask 3, 23/42, ~84 asks; study
figures: 2,488 stars, 0.5–0.7% vs 5.4%, p = 5.2e-8, 9 rejected labels;
all pass bars) locate the supporting line in FINDINGS.md or the study
summary. Verdict per claim: SUPPORTED (quote file + line) or
NOT FOUND / MISQUOTED. Also flag any claim that only survives because
transcripts are excluded.

**2. Methodology honesty.** Are the pre-registrations actually marked
as pre-registered *before* the run dates they predict? Check dates in
the design-log headers vs verdict headers. Does any night's verdict
quietly redefine its question after the fact? Is the ladder
comparison actually apples-to-apples (same split, same bar, same ruler
across arms A–D — check the goal.json files in the bundle)?

**3. Verifier integrity.** Read `goals/rrlyrae-modes-dr4-fuse/checks/verify.py`
and the calibrate script. Could the hidden split leak (paths, seeds,
label files present in the bundle)? Do the anchors (empty/memorizer =
0.00, reference ≥0.90) match the code's behavior?

**4. loop-kit quickstart truth.** README's "30-second tour": every
command, flag, and default must match persist.py's actual argparse and
behavior. Report any command that fails as written. Verify the
"two stdlib files" claim against the imports actually present.

**5. Sandbox threat model.** Read sandbox.py closely. State what it
does defend (confused artifact: imports, builtins, CPU/AS limits, wall
timeout) and list concrete escapes a malicious artifact would use
(paths of the workspace itself, the verifier process running unsandboxed,
network? subprocess? file writes outside workspace?). Is the README
honest about this boundary?

**6. Publication hygiene.** Personal absolute paths, references to
unpublished projects (`llm-serve`) that outsiders cannot resolve,
license mismatches between the two LICENSE files, any personal or
credential-like strings anywhere in the bundle.

**7. Reproducibility gap list.** Could a stranger re-derive the ladder
numbers from STARTER.md + bundle alone? List every missing piece
(dataset fetch specifics, engine config, seed construction) and rate
whether the docs acknowledge each.

**8. Clarity + overclaim.** Three spots where an outsider will
misread (quote, one-line fix each). Any "discovery"-grade language that
the evidence does not support anywhere.

## Deliverable (this is your entire final output)

A numbered list of findings. Each: severity **BLOCKER** /
**FIX-BEFORE-PUBLISH** / **NICE-TO-HAVE**, file+line reference, quoted
offending text, concrete suggested fix. Then one-line verdicts:
"loop-kit: fit to publish / fix first", "Science: fit to publish / fix
first". If an axis yields nothing, still list it with "checked, clean"
— the check is a finding. No praise, no offers of further help.
