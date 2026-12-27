| Group | Test population | n | Members: mean (min-max) % | Ensemble % | Case-insensitive % | ECE % single → ensemble |
|---|---|--:|--:|--:|--:|--:|
| fold0 (5 seeds) | all | 7956 | 72.02 (71.78-72.31) | **74.61** | 86.44 | 2.60 → 4.57 |
| fold0 (5 seeds) | right-handed | 7956 | 72.02 (71.78-72.31) | **74.61** | 86.44 | 2.60 → 4.57 |
| fold1 (5 seeds) | all | 7590 | 70.07 (69.42-70.58) | **73.07** | 84.15 | 2.49 → 5.39 |
| fold1 (5 seeds) | right-handed | 7590 | 70.07 (69.42-70.58) | **73.07** | 84.15 | 2.49 → 5.39 |
| fold2 (5 seeds) | all | 7541 | 70.36 (69.74-70.88) | **73.01** | 85.08 | 3.27 → 5.14 |
| fold2 (5 seeds) | right-handed | 7541 | 70.36 (69.74-70.88) | **73.01** | 85.08 | 3.27 → 5.14 |
| fold3 (5 seeds) | all | 7353 | 62.33 (61.55-63.05) | **65.81** | 77.21 | 3.88 → 4.05 |
| fold3 (5 seeds) | right-handed | 7353 | 62.33 (61.55-63.05) | **65.81** | 77.21 | 3.88 → 4.05 |
| fold4 (5 seeds) | all | 8060 | 71.64 (71.25-72.34) | **73.86** | 86.20 | 2.81 → 3.10 |
| fold4 (5 seeds) | right-handed | 8060 | 71.64 (71.25-72.34) | **73.86** | 86.20 | 2.81 → 3.10 |

Splits: fold0: official both/indep/fold0, writer-independent; fold1: official both/indep/fold1, writer-independent; fold2: official both/indep/fold2, writer-independent; fold3: official both/indep/fold3, writer-independent; fold4: official both/indep/fold4, writer-independent. Model: cnn_bilstm_attn.

Case errors (a letter read as its own other case) against other errors, whole test set. Single model: mean over the members.

| Group | Model | Kind | n | Median confidence | Confidence ≥ 0.9 |
|---|---|---|--:|--:|--:|
| fold0 | single | right | 5730 | 0.860 | 40.4% |
| fold0 | single | case error | 960 | 0.630 | 5.5% |
| fold0 | single | other error | 1266 | 0.493 | 4.0% |
| fold0 | ensemble | right | 5936 | 0.821 | 33.6% |
| fold0 | ensemble | case error | 941 | 0.586 | 1.7% |
| fold0 | ensemble | other error | 1079 | 0.440 | 1.4% |
| fold1 | single | right | 5318 | 0.863 | 41.7% |
| fold1 | single | case error | 875 | 0.599 | 3.6% |
| fold1 | single | other error | 1397 | 0.443 | 3.9% |
| fold1 | ensemble | right | 5546 | 0.817 | 34.2% |
| fold1 | ensemble | case error | 841 | 0.552 | 1.0% |
| fold1 | ensemble | other error | 1203 | 0.374 | 1.4% |
| fold2 | single | right | 5306 | 0.847 | 38.1% |
| fold2 | single | case error | 929 | 0.627 | 4.5% |
| fold2 | single | other error | 1306 | 0.469 | 2.9% |
| fold2 | ensemble | right | 5506 | 0.802 | 31.3% |
| fold2 | ensemble | case error | 910 | 0.579 | 1.1% |
| fold2 | ensemble | other error | 1125 | 0.405 | 0.8% |
| fold3 | single | right | 4583 | 0.833 | 36.2% |
| fold3 | single | case error | 842 | 0.606 | 4.6% |
| fold3 | single | other error | 1928 | 0.406 | 3.2% |
| fold3 | ensemble | right | 4839 | 0.770 | 28.2% |
| fold3 | ensemble | case error | 838 | 0.548 | 1.2% |
| fold3 | ensemble | other error | 1676 | 0.349 | 1.3% |
| fold4 | single | right | 5774 | 0.867 | 41.7% |
| fold4 | single | case error | 1009 | 0.650 | 8.0% |
| fold4 | single | other error | 1277 | 0.506 | 4.6% |
| fold4 | ensemble | right | 5953 | 0.831 | 35.2% |
| fold4 | ensemble | case error | 995 | 0.604 | 4.7% |
| fold4 | ensemble | other error | 1112 | 0.455 | 1.5% |

Abstaining on the least confident predictions (ensemble):

| Group | Coverage | Accuracy kept % | Case errors withheld % | Other errors withheld % | Right answers withheld % | Case share of kept errors % |
|---|--:|--:|--:|--:|--:|--:|
| fold0 | 100% | 74.61 | 0.0 | 0.0 | 0.0 | 46.6 |
| fold0 | 90% | 78.69 | 8.9 | 38.0 | 5.1 | 56.2 |
| fold0 | 80% | 82.69 | 27.9 | 60.7 | 11.3 | 61.5 |
| fold0 | 70% | 85.98 | 47.3 | 73.6 | 19.3 | 63.5 |
| fold1 | 100% | 73.07 | 0.0 | 0.0 | 0.0 | 41.1 |
| fold1 | 90% | 78.22 | 8.0 | 40.6 | 3.7 | 52.0 |
| fold1 | 80% | 81.90 | 23.1 | 62.4 | 10.3 | 58.9 |
| fold1 | 70% | 85.47 | 47.9 | 72.2 | 18.1 | 56.7 |
| fold2 | 100% | 73.01 | 0.0 | 0.0 | 0.0 | 44.7 |
| fold2 | 90% | 77.24 | 8.7 | 36.5 | 4.8 | 53.8 |
| fold2 | 80% | 80.89 | 21.4 | 61.1 | 11.4 | 62.0 |
| fold2 | 70% | 84.32 | 42.2 | 73.2 | 19.2 | 63.5 |
| fold3 | 100% | 65.81 | 0.0 | 0.0 | 0.0 | 33.3 |
| fold3 | 90% | 70.35 | 4.7 | 30.6 | 3.8 | 40.7 |
| fold3 | 80% | 74.57 | 15.4 | 53.0 | 9.4 | 47.4 |
| fold3 | 70% | 78.69 | 29.8 | 69.6 | 16.3 | 53.6 |
| fold4 | 100% | 73.86 | 0.0 | 0.0 | 0.0 | 47.2 |
| fold4 | 90% | 78.01 | 9.9 | 37.1 | 4.9 | 56.2 |
| fold4 | 80% | 81.59 | 26.9 | 58.6 | 11.6 | 61.2 |
| fold4 | 70% | 84.83 | 45.4 | 71.9 | 19.6 | 63.4 |

Case errors whose second choice is the right answer (ensemble): fold0 90.5%; fold1 87.6%; fold2 86.9%; fold3 82.0%; fold4 90.3%.
