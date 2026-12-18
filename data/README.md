# Data

## MADAR Corpus-6 (not included)

MADAR is distributed by CAMeL Lab (NYU Abu Dhabi) under a research-only licence that does not allow redistribution, so it is not in this repository.

1. Request MADAR v1.1 from the CAMeL Lab resources page (https://camel.abudhabi.nyu.edu/madar-parallel-corpus).
2. Put the per-city files (`MADAR.corpus.<CITY>.tsv`, columns `sentID.BTEC, split, lang, sent`) in `data/raw/MADAR/`.
3. Only rows whose `split` is `corpus-6-train`, `corpus-6-dev` or `corpus-6-test` are used: six varieties (BEI, CAI, DOH, MSA, RAB, TUN), 9,000 / 1,000 / 2,000 sentences each (54,000 / 6,000 / 12,000 in total).

Cleaning, identical for every model (`src/data.py`): tashkeel (U+0610–U+061A, U+064B–U+065F, U+0670) and tatweel are removed and spaces are collapsed; alef forms, ة and ى are kept.

## Our code-switched test set (included)

- `raw/codeswitch_115.xlsx`: 115 Darija (Rabat) sentences taken from the MADAR Corpus-6 **test** split, each rewritten twice by native speakers, once with French and once with English insertions, the way Moroccans write online.
- `processed/codeswitched.csv`: the 230 pairs used by the experiments.

| Column | Meaning |
|---|---|
| `original` | the MADAR Darija sentence |
| `codeswitched` | the same sentence with French or English insertions |
| `cs_lang` | `FR` or `EN` |
| `item`, `sent_id` | item number and MADAR sentence ID |
| `latin_share` | share of words written in Latin script (mean 0.40; FR 0.38, EN 0.41) |

Leakage check: none of the 115 original sentences appears in the MADAR training split (verified in every notebook).
