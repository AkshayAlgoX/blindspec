# BlindSpec Statistical Analysis Report

- **Tasks loaded**: 100 (common evaluated across all 6 conditions: 90)
- **Model(s)**: gemini-3.5-flash-lite
- **Repos**: astropy/astropy (2), darkreader/darkreader (1), django/django (19), matplotlib/matplotlib (4), mui/material-ui (27), mwaskom/seaborn (1), pallets/flask (1), psf/requests (1), pydata/xarray (3), pylint-dev/pylint (2), pytest-dev/pytest (2), scikit-learn/scikit-learn (3), sphinx-doc/sphinx (5), sympy/sympy (7), vuejs/core (22)

## 1. 2×3 Ablation Summary (Evaluated Tasks per Condition)

Token means and tokens per catch use evaluated rows only. Completed C4 includes generation and judge usage. The merged cost table averages all assigned rows, including errors and zero-cost skipped children. Failed parents retain their own cost.

| Condition | n | F2P (95% CI) | P2F (95% CI) | Precision (95% CI) | Avg Tokens | Gen / Filter Tok | Tok / F2P | F2P / 100k Tok |
| --- | ---: | --- | --- | --- | ---: | --- | ---: | ---: |
| `C1` | 93/100 | 35.5% [26.5%, 45.6%] | 46.2% [36.5%, 56.3%] | 43.4% [32.9%, 54.6%] | 19,246 | 19,246 / 0 | 54,239 | 1.84 |
| `C2` | 96/100 | 18.8% [12.2%, 27.7%] | 42.7% [33.3%, 52.7%] | 30.5% [20.3%, 43.1%] | 8,478 | 8,478 / 0 | 45,214 | 2.21 |
| `C3` | 95/100 | 14.7% [9.0%, 23.2%] | 49.5% [39.6%, 59.4%] | 23.0% [14.2%, 34.9%] | 9,052 | 9,052 / 0 | 61,427 | 1.63 |
| `C4_c1` | 93/100 | 22.6% [15.3%, 32.1%] | 16.1% [10.0%, 24.9%] | 58.3% [42.2%, 72.9%] | 25,694 | 19,246 / 6,448 | 113,788 | 0.88 |
| `C4_unit` | 96/100 | 14.6% [8.9%, 23.0%] | 6.2% [2.9%, 13.0%] | 70.0% [48.1%, 85.5%] | 13,658 | 8,478 / 5,181 | 93,657 | 1.07 |
| `C4_prop` | 95/100 | 9.5% [5.1%, 17.0%] | 10.5% [5.8%, 18.3%] | 47.4% [27.3%, 68.3%] | 12,997 | 9,052 / 3,944 | 137,186 | 0.73 |

## 2. Paired Exact McNemar's Tests

| Pair (A → B) | Metric | n | A only | B only | Δ (B−A) | Exact p | Sig. |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `C1` → `C4_c1` | `f2p_catch` | 93 | 13 | 1 | -12.9 pp | 0.0018 | ** |
| `C1` → `C4_c1` | `p2f_false_positive` | 93 | 28 | 0 | -30.1 pp | <0.001 | *** |
| `C2` → `C4_unit` | `f2p_catch` | 96 | 5 | 1 | -4.2 pp | 0.219 | ns |
| `C2` → `C4_unit` | `p2f_false_positive` | 96 | 35 | 0 | -36.5 pp | <0.001 | *** |
| `C3` → `C4_prop` | `f2p_catch` | 95 | 8 | 3 | -5.3 pp | 0.227 | ns |
| `C3` → `C4_prop` | `p2f_false_positive` | 95 | 37 | 0 | -38.9 pp | <0.001 | *** |
| `C1` → `C2` | `f2p_catch` | 91 | 21 | 6 | -16.5 pp | 0.0059 | ** |
| `C1` → `C2` | `p2f_false_positive` | 91 | 21 | 17 | -4.4 pp | 0.627 | ns |
| `C1` → `C3` | `f2p_catch` | 90 | 22 | 4 | -20.0 pp | <0.001 | *** |
| `C1` → `C3` | `p2f_false_positive` | 90 | 19 | 21 | +2.2 pp | 0.875 | ns |
| `C2` → `C3` | `f2p_catch` | 95 | 8 | 5 | -3.2 pp | 0.581 | ns |
| `C2` → `C3` | `p2f_false_positive` | 95 | 14 | 20 | +6.3 pp | 0.392 | ns |
| `C4_c1` → `C4_unit` | `f2p_catch` | 91 | 16 | 9 | -7.7 pp | 0.230 | ns |
| `C4_c1` → `C4_unit` | `p2f_false_positive` | 91 | 13 | 4 | -9.9 pp | 0.049 | * |
| `C4_c1` → `C4_prop` | `f2p_catch` | 90 | 17 | 6 | -12.2 pp | 0.035 | * |
| `C4_c1` → `C4_prop` | `p2f_false_positive` | 90 | 10 | 5 | -5.6 pp | 0.302 | ns |
| `C4_unit` → `C4_prop` | `f2p_catch` | 95 | 5 | 1 | -4.2 pp | 0.219 | ns |
| `C4_unit` → `C4_prop` | `p2f_false_positive` | 95 | 5 | 9 | +4.2 pp | 0.424 | ns |
| `C1` → `C4_prop` | `f2p_catch` | 90 | 26 | 3 | -25.6 pp | <0.001 | *** |
| `C1` → `C4_prop` | `p2f_false_positive` | 90 | 37 | 4 | -36.7 pp | <0.001 | *** |

### Holm-Bonferroni Adjusted Filter-Effect p-Values

- `f2p_catch`: `C1_vs_C4_c1` = 0.0055, `C2_vs_C4_unit` = 0.438, `C3_vs_C4_prop` = 0.438
- `p2f_false_positive`: `C3_vs_C4_prop` = <0.001, `C2_vs_C4_unit` = <0.001, `C1_vs_C4_c1` = <0.001

## 3. Common Evaluated Subset (All 6 Conditions OK)

Tasks (`n=90`): excluded django__django-11239, mui__material-ui-26460, mui__material-ui-29898, mui__material-ui-35088, mui__material-ui-35410, mui__material-ui-36056, mui__material-ui-37141, mui__material-ui-38182, pydata__xarray-3993, pylint-dev__pylint-4551.

| Condition | F2P | P2F | Precision | Avg Tokens | Tok / F2P |
| --- | ---: | ---: | ---: | ---: | ---: |
| `C1` | 32/90 (35.6%) | 42/90 (46.7%) | 43.2% | 18,514 | 52,072 |
| `C2` | 16/90 (17.8%) | 39/90 (43.3%) | 29.1% | 8,057 | 45,323 |
| `C3` | 14/90 (15.6%) | 44/90 (48.9%) | 24.1% | 9,451 | 60,754 |
| `C4_c1` | 20/90 (22.2%) | 14/90 (15.6%) | 58.8% | 24,319 | 109,436 |
| `C4_unit` | 12/90 (13.3%) | 6/90 (6.7%) | 66.7% | 12,722 | 95,418 |
| `C4_prop` | 9/90 (10.0%) | 9/90 (10.0%) | 50.0% | 13,532 | 135,317 |

## 4. Per-Repository Breakdown

| Repo | n | `C1` F2P/P2F | `C2` F2P/P2F | `C3` F2P/P2F | `C4_c1` F2P/P2F | `C4_unit` F2P/P2F | `C4_prop` F2P/P2F |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| `mui/material-ui` | 27 | 10/9 (n=22) | 1/11 (n=24) | 3/13 (n=24) | 9/2 (n=22) | 1/2 (n=24) | 2/5 (n=24) |
| `vuejs/core` | 22 | 3/11 (n=22) | 0/11 (n=22) | 0/15 (n=22) | 1/3 (n=22) | 0/0 (n=22) | 0/0 (n=22) |
| `django/django` | 19 | 6/11 (n=18) | 7/8 (n=19) | 5/6 (n=19) | 1/3 (n=18) | 7/1 (n=19) | 5/2 (n=19) |
| `sympy/sympy` | 7 | 3/4 (n=7) | 3/4 (n=7) | 3/3 (n=7) | 1/3 (n=7) | 2/1 (n=7) | 0/1 (n=7) |
| `sphinx-doc/sphinx` | 5 | 2/3 (n=5) | 2/2 (n=5) | 0/3 (n=5) | 3/1 (n=5) | 1/1 (n=5) | 0/0 (n=5) |
| `matplotlib/matplotlib` | 4 | 2/0 (n=4) | 1/1 (n=4) | 1/1 (n=4) | 1/0 (n=4) | 0/1 (n=4) | 0/0 (n=4) |
| `pydata/xarray` | 3 | 1/2 (n=3) | 2/1 (n=3) | 0/1 (n=2) | 1/2 (n=3) | 1/0 (n=3) | 0/1 (n=2) |
| `scikit-learn/scikit-learn` | 3 | 2/0 (n=3) | 1/0 (n=3) | 1/0 (n=3) | 0/0 (n=3) | 1/0 (n=3) | 1/0 (n=3) |
| `astropy/astropy` | 2 | 2/0 (n=2) | 0/1 (n=2) | 0/1 (n=2) | 2/0 (n=2) | 0/0 (n=2) | 0/0 (n=2) |
| `pylint-dev/pylint` | 2 | 0/1 (n=1) | 0/0 (n=1) | 0/0 (n=1) | 0/0 (n=1) | 0/0 (n=1) | 0/0 (n=1) |
| `pytest-dev/pytest` | 2 | 0/2 (n=2) | 0/1 (n=2) | 0/2 (n=2) | 0/1 (n=2) | 0/0 (n=2) | 0/1 (n=2) |
| `darkreader/darkreader` | 1 | 0/0 (n=1) | 0/1 (n=1) | 0/0 (n=1) | 0/0 (n=1) | 0/0 (n=1) | 0/0 (n=1) |
| `mwaskom/seaborn` | 1 | 0/0 (n=1) | 0/0 (n=1) | 0/1 (n=1) | 0/0 (n=1) | 0/0 (n=1) | 0/0 (n=1) |
| `pallets/flask` | 1 | 1/0 (n=1) | 1/0 (n=1) | 0/1 (n=1) | 1/0 (n=1) | 1/0 (n=1) | 1/0 (n=1) |
| `psf/requests` | 1 | 1/0 (n=1) | 0/0 (n=1) | 1/0 (n=1) | 1/0 (n=1) | 0/0 (n=1) | 0/0 (n=1) |

## 5. Suite-Rescue Cases (`C3` failed on fixed → `C4_prop` true F2P): 3

- **`django__django-12050`** (1/3 confirmed): kept `test_resolve_lookup_value_preserves_list`; dropped `test_resolve_lookup_value_list_property` (TEST_ERROR), `test_resolve_lookup_value_tuple_property` (TEST_ERROR)
- **`django__django-13837`** (1/3 confirmed): kept `test_get_child_arguments_module_other_than_django`; dropped `test_get_child_arguments_standard_argv` (TEST_ERROR), `test_get_child_arguments_module_django` (TEST_ERROR)
- **`pallets__flask-5014`** (1/2 confirmed): kept `test_blueprint_init_empty_name`; dropped `test_blueprint_init_non_empty_name_property` (AMBIGUOUS_SPEC)

## 6. `C4_c1` vs `C4_prop` Outcome & Failure Modes

- **`both_fp`** (4): `mui__material-ui-29297`, `pydata__xarray-4356`, `pytest-dev__pytest-5787`, `sympy__sympy-18199`
- **`both_miss`** (49): `darkreader__darkreader-6747`, `django__django-11133`, `django__django-11400`, `django__django-11885`, `django__django-13128`, `django__django-13315`, `django__django-14376`, `django__django-14787`, `django__django-15128`, `django__django-16263`, `matplotlib__matplotlib-13989`, `matplotlib__matplotlib-21568`, `matplotlib__matplotlib-26113`, `mui__material-ui-25974`, `mui__material-ui-30899`, `mui__material-ui-34478`, `mui__material-ui-35994`, `mui__material-ui-36399`, `mui__material-ui-36839`, `mui__material-ui-37070`, `mui__material-ui-37118`, `mui__material-ui-39108`, `mwaskom__seaborn-3187`, `pylint-dev__pylint-4604`, `pytest-dev__pytest-7236`, `scikit-learn__scikit-learn-12973`, `scikit-learn__scikit-learn-13124`, `sphinx-doc__sphinx-9461`, `sympy__sympy-13877`, `sympy__sympy-20916`, `sympy__sympy-21612`, `vuejs__core-10004`, `vuejs__core-10027`, `vuejs__core-10250`, `vuejs__core-10325`, `vuejs__core-10891`, `vuejs__core-11491`, `vuejs__core-11502`, `vuejs__core-11517`, `vuejs__core-11680`, `vuejs__core-11761`, `vuejs__core-11854`, `vuejs__core-11899`, `vuejs__core-8381`, `vuejs__core-8535`, `vuejs__core-8538`, `vuejs__core-9213`, `vuejs__core-9532`, `vuejs__core-9572`
- **`both_true_f2p`** (3): `mui__material-ui-33040`, `mui__material-ui-35477`, `pallets__flask-5014`
- **`c4_c1_fp_only`** (9): `django__django-15268`, `django__django-16136`, `mui__material-ui-34455`, `sphinx-doc__sphinx-8548`, `sympy__sympy-17630`, `sympy__sympy-18763`, `vuejs__core-11165`, `vuejs__core-11515`, `vuejs__core-8511`
- **`c4_c1_only_f2p_c4_prop_fp`** (3): `django__django-13670`, `mui__material-ui-34337`, `mui__material-ui-35364`
- **`c4_c1_only_f2p_c4_prop_miss`** (14): `astropy__astropy-14369`, `astropy__astropy-14539`, `matplotlib__matplotlib-24637`, `mui__material-ui-26470`, `mui__material-ui-32401`, `mui__material-ui-33820`, `mui__material-ui-34158`, `psf__requests-2931`, `pydata__xarray-3305`, `sphinx-doc__sphinx-11445`, `sphinx-doc__sphinx-7590`, `sphinx-doc__sphinx-7889`, `sympy__sympy-16597`, `vuejs__core-9442`
- **`c4_prop_fp_only`** (2): `django__django-13807`, `mui__material-ui-38167`
- **`c4_prop_only_f2p_c4_c1_fp`** (1): `django__django-13837`
- **`c4_prop_only_f2p_c4_c1_miss`** (5): `django__django-12050`, `django__django-13741`, `django__django-14155`, `django__django-14238`, `scikit-learn__scikit-learn-11310`
- **`error_excluded`** (10): `django__django-11239`, `mui__material-ui-26460`, `mui__material-ui-29898`, `mui__material-ui-35088`, `mui__material-ui-35410`, `mui__material-ui-36056`, `mui__material-ui-37141`, `mui__material-ui-38182`, `pydata__xarray-3993`, `pylint-dev__pylint-4551`

## 7. Judge Verdict Breakdown

- **`C4_c1`**: 70 failing tests judged, quote verified 40 (57.1%), final verdicts={'CONFIRMED_BUG': 39, 'AMBIGUOUS_SPEC': 17, 'TEST_ERROR': 14}
- **`C4_unit`**: 63 failing tests judged, quote verified 21 (33.3%), final verdicts={'TEST_ERROR': 19, 'AMBIGUOUS_SPEC': 23, 'CONFIRMED_BUG': 21}
- **`C4_prop`**: 81 failing tests judged, quote verified 24 (29.6%), final verdicts={'TEST_ERROR': 26, 'AMBIGUOUS_SPEC': 31, 'CONFIRMED_BUG': 24}

## 8. Blinded Audit Template

- Blinded sample written to `paper/audit_sample.csv` (214/214 judged failing tests, seed=42).
- Unblinded mapping key written separately to `paper/audit_key.csv`.
