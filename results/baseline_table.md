| run | valid STL rate | exact spec rate | failures by stage | gen time (s) | tokens/s | peak GPU (GB) |
|---|---|---|---|---|---|---|
| baseline_original | 8/50 = 16% (8%-29%) | 3/50 = 6% (2%-16%) | syntax_error: 2, runtime_error: 40 | 9.3 | 27.1 | 3.12 |
| baseline_example | 50/50 = 100% (93%-100%) | 42/50 = 84% (71%-92%) | none | 2.8 | 27.8 | 3.13 |
