# BlindSpec Statistical Analysis Report

- **Tasks loaded**: 21 (common evaluated across all 6 conditions: 19)
- **Model(s)**: gemini-3.5-flash-lite
- **Repos**: django/django (16), pallets/flask (1), sphinx-doc/sphinx (1), sympy/sympy (3)

## 1. 2×3 Ablation Summary (Evaluated Tasks per Condition)

| Condition | n | F2P (95% CI) | P2F (95% CI) | Precision (95% CI) | Avg Tokens | Gen / Filter Tok | Tok / F2P | F2P / 100k Tok |
| --- | ---: | --- | --- | --- | ---: | --- | ---: | ---: |
| `C1` | 20/21 | 25.0% [11.2%, 46.9%] | 60.0% [38.7%, 78.1%] | 29.4% [13.3%, 53.1%] | 17,030 | 17,030 / 0 | 68,122 | 1.47 |
| `C2` | 20/21 | 35.0% [18.1%, 56.7%] | 45.0% [25.8%, 65.8%] | 43.8% [23.1%, 66.8%] | 5,998 | 5,998 / 0 | 17,137 | 5.84 |
| `C3` | 21/21 | 23.8% [10.6%, 45.1%] | 61.9% [40.9%, 79.2%] | 27.8% [12.5%, 50.9%] | 6,850 | 6,850 / 0 | 28,771 | 3.48 |
| `C4_c1` | 20/21 | 20.0% [8.1%, 41.6%] | 20.0% [8.1%, 41.6%] | 50.0% [21.5%, 78.5%] | 21,368 | 17,030 / 4,338 | 106,840 | 0.94 |
| `C4_unit` | 20/21 | 30.0% [14.5%, 51.9%] | 10.0% [2.8%, 30.1%] | 75.0% [40.9%, 92.9%] | 10,825 | 5,998 / 4,827 | 36,084 | 2.77 |
| `C4_prop` | 21/21 | 38.1% [20.8%, 59.1%] | 4.8% [0.8%, 22.7%] | 88.9% [56.5%, 98.0%] | 11,794 | 6,850 / 4,944 | 30,960 | 3.23 |

## 2. Paired Exact McNemar's Tests

| Pair (A → B) | Metric | n | A only | B only | Δ (B−A) | Exact p | Sig. |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `C1` → `C4_c1` | `f2p_catch` | 20 | 1 | 0 | -5.0 pp | 1.000 | ns |
| `C1` → `C4_c1` | `p2f_false_positive` | 20 | 8 | 0 | -40.0 pp | 0.0078 | ** |
| `C2` → `C4_unit` | `f2p_catch` | 20 | 1 | 0 | -5.0 pp | 1.000 | ns |
| `C2` → `C4_unit` | `p2f_false_positive` | 20 | 7 | 0 | -35.0 pp | 0.016 | * |
| `C3` → `C4_prop` | `f2p_catch` | 21 | 1 | 4 | +14.3 pp | 0.375 | ns |
| `C3` → `C4_prop` | `p2f_false_positive` | 21 | 12 | 0 | -57.1 pp | <0.001 | *** |
| `C1` → `C2` | `f2p_catch` | 19 | 1 | 3 | +10.5 pp | 0.625 | ns |
| `C1` → `C2` | `p2f_false_positive` | 19 | 4 | 1 | -15.8 pp | 0.375 | ns |
| `C1` → `C3` | `f2p_catch` | 20 | 4 | 4 | +0.0 pp | 1.000 | ns |
| `C1` → `C3` | `p2f_false_positive` | 20 | 3 | 3 | +0.0 pp | 1.000 | ns |
| `C2` → `C3` | `f2p_catch` | 20 | 4 | 2 | -10.0 pp | 0.688 | ns |
| `C2` → `C3` | `p2f_false_positive` | 20 | 1 | 4 | +15.0 pp | 0.375 | ns |
| `C4_c1` → `C4_unit` | `f2p_catch` | 19 | 2 | 4 | +10.5 pp | 0.688 | ns |
| `C4_c1` → `C4_unit` | `p2f_false_positive` | 19 | 3 | 1 | -10.5 pp | 0.625 | ns |
| `C4_c1` → `C4_prop` | `f2p_catch` | 20 | 2 | 6 | +20.0 pp | 0.289 | ns |
| `C4_c1` → `C4_prop` | `p2f_false_positive` | 20 | 4 | 1 | -15.0 pp | 0.375 | ns |
| `C4_unit` → `C4_prop` | `f2p_catch` | 20 | 1 | 3 | +10.0 pp | 0.625 | ns |
| `C4_unit` → `C4_prop` | `p2f_false_positive` | 20 | 2 | 1 | -5.0 pp | 1.000 | ns |
| `C1` → `C4_prop` | `f2p_catch` | 20 | 2 | 5 | +15.0 pp | 0.453 | ns |
| `C1` → `C4_prop` | `p2f_false_positive` | 20 | 11 | 0 | -55.0 pp | <0.001 | *** |

### Holm-Bonferroni Adjusted Filter-Effect p-Values

- `f2p_catch`: `C3_vs_C4_prop` = 1.000, `C1_vs_C4_c1` = 1.000, `C2_vs_C4_unit` = 1.000
- `p2f_false_positive`: `C3_vs_C4_prop` = 0.0015, `C1_vs_C4_c1` = 0.016, `C2_vs_C4_unit` = 0.016

## 3. Common Evaluated Subset (All 6 Conditions OK)

Tasks (`n=19`): excluded django__django-11400, django__django-11885.

| Condition | F2P | P2F | Precision | Avg Tokens | Tok / F2P |
| --- | ---: | ---: | ---: | ---: | ---: |
| `C1` | 5/19 (26.3%) | 11/19 (57.9%) | 31.2% | 17,403 | 66,130 |
| `C2` | 7/19 (36.8%) | 8/19 (42.1%) | 46.7% | 5,403 | 14,664 |
| `C3` | 5/19 (26.3%) | 11/19 (57.9%) | 31.2% | 6,317 | 24,005 |
| `C4_c1` | 4/19 (21.1%) | 4/19 (21.1%) | 50.0% | 21,798 | 103,541 |
| `C4_unit` | 6/19 (31.6%) | 2/19 (10.5%) | 75.0% | 9,869 | 31,252 |
| `C4_prop` | 8/19 (42.1%) | 1/19 (5.3%) | 88.9% | 10,979 | 26,075 |

## 4. Per-Repository Breakdown

| Repo | n | `C1` F2P/P2F | `C2` F2P/P2F | `C3` F2P/P2F | `C4_c1` F2P/P2F | `C4_unit` F2P/P2F | `C4_prop` F2P/P2F |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| `django/django` | 16 | 4/9 (n=15) | 5/7 (n=15) | 4/10 (n=16) | 3/2 (n=15) | 5/1 (n=15) | 5/1 (n=16) |
| `sympy/sympy` | 3 | 1/2 (n=3) | 1/2 (n=3) | 0/2 (n=3) | 1/1 (n=3) | 0/1 (n=3) | 1/0 (n=3) |
| `pallets/flask` | 1 | 0/1 (n=1) | 1/0 (n=1) | 0/1 (n=1) | 0/1 (n=1) | 1/0 (n=1) | 1/0 (n=1) |
| `sphinx-doc/sphinx` | 1 | 0/0 (n=1) | 0/0 (n=1) | 1/0 (n=1) | 0/0 (n=1) | 0/0 (n=1) | 1/0 (n=1) |

## 5. Suite-Rescue Cases (`C3` failed on fixed → `C4_prop` true F2P): 4

- **`django__django-12050`** (1/1 confirmed): kept `test_resolve_lookup_value_list_preserves_type`
- **`django__django-13670`** (3/5 confirmed): kept `test_dateformat_y_with_three_digit_year`, `test_dateformat_y_with_two_digit_year`, `test_dateformat_y_with_single_digit_year`; dropped `test_dateformat_y_with_year_zero` (TEST_ERROR), `test_dateformat_y_matches_datetime_strftime` (TEST_ERROR)
- **`pallets__flask-5014`** (2/2 confirmed): kept `test_blueprint_empty_name_raises_value_error`, `test_blueprint_empty_name_property_raises_value_error`
- **`sympy__sympy-18199`** (1/1 confirmed): kept `test_property_nthroot_mod_multiple_of_p`

## 6. `C4_c1` vs `C4_prop` Outcome & Failure Modes

- **`both_miss`** (8): `django__django-11239`, `django__django-11885`, `django__django-13315`, `django__django-13807`, `django__django-15128`, `django__django-16136`, `django__django-16263`, `sympy__sympy-21612`
- **`both_true_f2p`** (2): `django__django-12050`, `django__django-13670`
- **`c4_c1_fp_only`** (1): `django__django-13741`
- **`c4_c1_only_f2p_c4_prop_miss`** (2): `django__django-15268`, `sympy__sympy-20916`
- **`c4_prop_fp_only`** (1): `django__django-13128`
- **`c4_prop_only_f2p_c4_c1_fp`** (3): `django__django-14155`, `pallets__flask-5014`, `sympy__sympy-18199`
- **`c4_prop_only_f2p_c4_c1_miss`** (3): `django__django-14238`, `django__django-14787`, `sphinx-doc__sphinx-11445`
- **`error_excluded`** (1): `django__django-11400`

## 7. Judge Verdict Breakdown

- **`C4_c1`**: 9 failing tests judged, quote verified 8 (88.9%), final verdicts={'CONFIRMED_BUG': 8, 'TEST_ERROR': 1}
- **`C4_unit`**: 21 failing tests judged, quote verified 10 (47.6%), final verdicts={'TEST_ERROR': 8, 'CONFIRMED_BUG': 10, 'AMBIGUOUS_SPEC': 3}
- **`C4_prop`**: 34 failing tests judged, quote verified 16 (47.1%), final verdicts={'AMBIGUOUS_SPEC': 7, 'CONFIRMED_BUG': 16, 'TEST_ERROR': 11}

## 8. Blinded Audit Template

- Blinded sample written to `paper/audit_sample.csv` (64/64 judged failing tests, seed=42).
- Unblinded mapping key written separately to `paper/audit_key.csv`.
