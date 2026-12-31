# Independent suite review

This diagnostic exercise asks whether the observed buggy-side failure demonstrates a requirement from the issue. It is separate from the paper’s 214 case-level judge decisions. No human ratings are included in this release.

## Selection

Use the retained v1.1 records. Keep evaluated original suites scoring F2P or P2F. Create twelve strata by crossing language (Python or TypeScript), generator (C1, C2 or C3) and outcome (F2P or P2F). Choose one suite per stratum before reading its evidence.

The [builder](../bench/build_phase1.py) ranks candidates by the SHA-256 digest of `BlindSpec/v1.1/diagnostic/01/pick/{instance_id}/{generator}` and takes the smallest digest. It uses the same rule with `order` in place of `pick` to order the selected suites. Selection is deterministic. The same issue can appear for multiple generators. There are 12 suites from 10 issues. This small balanced sample cannot estimate population precision or model agreement.

## Reviewer instructions

1. Run `.venv\Scripts\python.exe bench/build_phase1.py --review` with both local issue slices available. The builder writes under the ignored `bench/logs/review/` directory.
2. Give each reviewer only `review.html`. Keep the key, paper, dashboard and frozen logs separate until decisions are final. The form omits condition labels, fixed-side results and model judgments. Tests may still reveal clues about the generator.
3. Read the issue and inspect the suite and buggy-side trace as text. Never run embedded code. Give one rating per suite and cite the requirement and failure in the notes.
4. Export the JSON after all 12 decisions have evidence. Save each reviewer’s file separately. Use separate browser profiles for independent reviews. Stored answers are local to the browser.
5. After locking ratings, join the exported IDs to `private-key.csv`. Check for missing or duplicate IDs, state who rated the sample and whether they saw prior results, and retain disagreements. Report counts by stratum and discuss repeated issues. Keep human decisions separate from AI annotations and the frozen audit.

| Rating | Evidence |
| --- | --- |
| Supported | The observed failure directly exercises a stated expectation with a plausible fixture. |
| Unrelated | A setup error, broken test or other unrelated failure prevents a demonstration. |
| Mixed | The buggy run contains both supported and unrelated failures. |
| Insufficient | The evidence is ambiguous or incomplete, or the buggy side passed. |

A supported buggy-side failure can coexist with a failing fixed run. Record that distinction during analysis after unblinding. Do not overwrite frozen scores.
