# Manuscript tables (subset: all; config config_V8.yaml; generated from outputs, 3 decimals)

Primary framing: estimation (PI decision 2026-12-04 after pilot). Primary set = LUTSeg (role primary); WoundTissue = exploratory only.

### 1. Reference standard: dataset characteristics

Proportions in brackets; % = share of wound area in the mask.

| set | images | patients | non-viable >=1% | necrosis >=1% | slough >=1% | debridement none / autolytic-enzymatic / sharp-surgical | % necrosis median (IQR) | % slough median (IQR) | heel-eschar exception applied |
|---|---|---|---|---|---|---|---|---|---|
| Primary (LUTSeg) | 141 | 39 | 112 (0.794) | 28 (0.199) | 106 (0.752) | 29 / 73 / 39 | 0.000 (0.000-0.000) | 12.360 (2.273-25.704) | 0 |
| Exploratory (WoundTissue) | 13 | unknown (13 image clusters) | 6 (0.462) | 2 (0.154) | 4 (0.308) | 7 / 1 / 5 | 0.000 (0.000-0.000) | 0.000 (0.000-3.512) | 0 |

### 2. Response status, all runs

V valid, R refusal/API error, H hedged, P parse failure. json_repaired = valid after the pre-specified trailing-comma repair (config V7).

| analysis_set | model_name | prompt | calls | V | R | H | P | json_repaired |
|---|---|---|---|---|---|---|---|---|
| exploratory_secondary | chatgpt | time_structured | 39 | 39 | 0 | 0 | 0 | 0 |
| exploratory_secondary | chatgpt | zero_shot | 39 | 39 | 0 | 0 | 0 | 0 |
| exploratory_secondary | claude | time_structured | 39 | 39 | 0 | 0 | 0 | 0 |
| exploratory_secondary | claude | zero_shot | 39 | 39 | 0 | 0 | 0 | 0 |
| exploratory_secondary | gemini | time_structured | 39 | 39 | 0 | 0 | 0 | 0 |
| exploratory_secondary | gemini | zero_shot | 39 | 39 | 0 | 0 | 0 | 0 |
| primary | chatgpt | time_structured | 423 | 423 | 0 | 0 | 0 | 1 |
| primary | chatgpt | zero_shot | 423 | 423 | 0 | 0 | 0 | 0 |
| primary | claude | time_structured | 423 | 422 | 0 | 0 | 1 | 5 |
| primary | claude | zero_shot | 423 | 423 | 0 | 0 | 0 | 0 |
| primary | gemini | time_structured | 423 | 423 | 0 | 0 | 0 | 30 |
| primary | gemini | zero_shot | 423 | 423 | 0 | 0 | 0 | 0 |

### 3. Primary outcome (estimation): paired accuracy difference, TIME - zero-shot, non-viable tissue present

Run 1; R/H/P counted as incorrect. patient-cluster percentile bootstrap, 2000 reps, seed 20261203; simultaneous = Bonferroni over 3 models.

| model | images | patients | accuracy zero-shot | accuracy TIME | difference | 95% CI | 98.33% simultaneous CI |
|---|---|---|---|---|---|---|---|
| chatgpt | 141 | 39 | 0.780 | 0.716 | -0.064 | -0.116 to -0.008 | -0.126 to 0.000 |
| claude | 141 | 39 | 0.809 | 0.787 | -0.021 | -0.079 to 0.035 | -0.093 to 0.047 |
| gemini | 141 | 39 | 0.752 | 0.773 | 0.021 | -0.033 to 0.075 | -0.047 to 0.090 |

### 4. Diagnostic accuracy, nonviable_present (run 1, primary set)

Wilson 95% CI; R/H/P counted as incorrect.

| model | prompt | n | prevalence | accuracy (95% CI) | sensitivity | specificity | PPV | NPV |
|---|---|---|---|---|---|---|---|---|
| chatgpt | time_structured | 141 | 0.794 | 0.716 (0.637 to 0.784) | 0.759 (0.672 to 0.829) | 0.552 (0.375 to 0.716) | 0.867 (0.786 to 0.921) | 0.372 (0.244 to 0.521) |
| chatgpt | zero_shot | 141 | 0.794 | 0.780 (0.705 to 0.841) | 0.848 (0.770 to 0.903) | 0.517 (0.344 to 0.686) | 0.872 (0.796 to 0.922) | 0.469 (0.309 to 0.636) |
| claude | time_structured | 141 | 0.794 | 0.787 (0.713 to 0.847) | 0.902 (0.833 to 0.944) | 0.345 (0.199 to 0.527) | 0.842 (0.766 to 0.896) | 0.476 (0.283 to 0.676) |
| claude | zero_shot | 141 | 0.794 | 0.809 (0.736 to 0.865) | 0.902 (0.833 to 0.944) | 0.448 (0.284 to 0.625) | 0.863 (0.789 to 0.914) | 0.542 (0.351 to 0.721) |
| gemini | time_structured | 141 | 0.794 | 0.773 (0.697 to 0.834) | 0.857 (0.780 to 0.910) | 0.448 (0.284 to 0.625) | 0.857 (0.780 to 0.910) | 0.448 (0.284 to 0.625) |
| gemini | zero_shot | 141 | 0.794 | 0.752 (0.674 to 0.816) | 0.795 (0.711 to 0.859) | 0.586 (0.407 to 0.745) | 0.881 (0.804 to 0.931) | 0.425 (0.285 to 0.578) |

### 4. Diagnostic accuracy, necrosis_present (run 1, primary set)

Wilson 95% CI; R/H/P counted as incorrect.

| model | prompt | n | prevalence | accuracy (95% CI) | sensitivity | specificity | PPV | NPV |
|---|---|---|---|---|---|---|---|---|
| chatgpt | time_structured | 141 | 0.199 | 0.872 (0.807 to 0.918) | 0.500 (0.326 to 0.674) | 0.965 (0.913 to 0.986) | 0.778 (0.548 to 0.910) | 0.886 (0.818 to 0.931) |
| chatgpt | zero_shot | 141 | 0.199 | 0.879 (0.815 to 0.923) | 0.571 (0.391 to 0.735) | 0.956 (0.901 to 0.981) | 0.762 (0.549 to 0.894) | 0.900 (0.833 to 0.942) |
| claude | time_structured | 141 | 0.199 | 0.879 (0.815 to 0.923) | 0.643 (0.458 to 0.793) | 0.938 (0.878 to 0.970) | 0.720 (0.524 to 0.857) | 0.914 (0.849 to 0.953) |
| claude | zero_shot | 141 | 0.199 | 0.865 (0.799 to 0.912) | 0.500 (0.326 to 0.674) | 0.956 (0.901 to 0.981) | 0.737 (0.512 to 0.882) | 0.885 (0.817 to 0.930) |
| gemini | time_structured | 141 | 0.199 | 0.858 (0.791 to 0.906) | 0.536 (0.358 to 0.705) | 0.938 (0.878 to 0.970) | 0.682 (0.473 to 0.836) | 0.891 (0.822 to 0.935) |
| gemini | zero_shot | 141 | 0.199 | 0.858 (0.791 to 0.906) | 0.679 (0.493 to 0.821) | 0.903 (0.834 to 0.945) | 0.633 (0.455 to 0.781) | 0.919 (0.853 to 0.957) |

### 4. Diagnostic accuracy, slough_present (run 1, primary set)

Wilson 95% CI; R/H/P counted as incorrect.

| model | prompt | n | prevalence | accuracy (95% CI) | sensitivity | specificity | PPV | NPV |
|---|---|---|---|---|---|---|---|---|
| chatgpt | time_structured | 141 | 0.752 | 0.688 (0.607 to 0.759) | 0.755 (0.665 to 0.827) | 0.486 (0.330 to 0.644) | 0.816 (0.728 to 0.881) | 0.395 (0.264 to 0.544) |
| chatgpt | zero_shot | 141 | 0.752 | 0.738 (0.659 to 0.803) | 0.840 (0.758 to 0.897) | 0.429 (0.280 to 0.591) | 0.817 (0.734 to 0.878) | 0.469 (0.309 to 0.636) |
| claude | time_structured | 141 | 0.752 | 0.759 (0.682 to 0.822) | 0.906 (0.835 to 0.948) | 0.314 (0.186 to 0.480) | 0.800 (0.720 to 0.862) | 0.524 (0.324 to 0.717) |
| claude | zero_shot | 141 | 0.752 | 0.766 (0.690 to 0.828) | 0.896 (0.824 to 0.941) | 0.371 (0.232 to 0.537) | 0.812 (0.732 to 0.872) | 0.542 (0.351 to 0.721) |
| gemini | time_structured | 141 | 0.752 | 0.730 (0.652 to 0.797) | 0.849 (0.769 to 0.905) | 0.371 (0.232 to 0.537) | 0.804 (0.720 to 0.867) | 0.448 (0.284 to 0.625) |
| gemini | zero_shot | 141 | 0.752 | 0.695 (0.615 to 0.765) | 0.764 (0.675 to 0.835) | 0.486 (0.330 to 0.644) | 0.818 (0.731 to 0.882) | 0.405 (0.270 to 0.555) |

### 4. Diagnostic accuracy, debridement_indicated (run 1, primary set)

Wilson 95% CI; R/H/P counted as incorrect.

| model | prompt | n | prevalence | accuracy (95% CI) | sensitivity | specificity | PPV | NPV |
|---|---|---|---|---|---|---|---|---|
| chatgpt | time_structured | 141 | 0.794 | 0.674 (0.593 to 0.746) | 0.670 (0.578 to 0.750) | 0.690 (0.508 to 0.827) | 0.893 (0.809 to 0.943) | 0.351 (0.240 to 0.481) |
| chatgpt | zero_shot | 141 | 0.794 | 0.780 (0.705 to 0.841) | 0.857 (0.780 to 0.910) | 0.483 (0.314 to 0.656) | 0.865 (0.789 to 0.916) | 0.467 (0.302 to 0.639) |
| claude | time_structured | 141 | 0.794 | 0.723 (0.644 to 0.791) | 0.786 (0.701 to 0.852) | 0.483 (0.314 to 0.656) | 0.854 (0.774 to 0.910) | 0.368 (0.234 to 0.527) |
| claude | zero_shot | 141 | 0.794 | 0.801 (0.728 to 0.859) | 0.902 (0.833 to 0.944) | 0.414 (0.255 to 0.593) | 0.856 (0.781 to 0.908) | 0.522 (0.330 to 0.708) |
| gemini | time_structured | 141 | 0.794 | 0.759 (0.682 to 0.822) | 0.830 (0.750 to 0.889) | 0.483 (0.314 to 0.656) | 0.861 (0.783 to 0.914) | 0.424 (0.272 to 0.592) |
| gemini | zero_shot | 141 | 0.794 | 0.745 (0.667 to 0.809) | 0.804 (0.720 to 0.867) | 0.517 (0.344 to 0.686) | 0.865 (0.787 to 0.918) | 0.405 (0.263 to 0.565) |

### 5. Secondary: McNemar tests and sensitivity analyses (primary set)

Holm across the 3 models within each PRIMARY/SENS analysis; secondary outcomes unadjusted.

| analysis | model | n pairs | acc zero | acc TIME | diff | 95% CI (cluster bootstrap) | b TIME only | c zero-shot only | p mid-p | p exact | p Holm (mid-p) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PRIMARY_run1_RHPwrong | chatgpt | 141 | 0.780 | 0.716 | -0.064 | -0.116 to -0.008 | 3 | 12 | 0.021 | 0.035 | 0.064 |
| PRIMARY_run1_RHPwrong | claude | 141 | 0.809 | 0.787 | -0.021 | -0.079 to 0.035 | 5 | 8 | 0.424 | 0.581 | 0.848 |
| PRIMARY_run1_RHPwrong | gemini | 141 | 0.752 | 0.773 | 0.021 | -0.033 to 0.075 | 8 | 5 | 0.424 | 0.581 | 0.848 |
| SENS_run1_RHPexcluded | chatgpt | 141 | 0.780 | 0.716 | -0.064 | -0.116 to -0.008 | 3 | 12 | 0.021 | 0.035 | 0.064 |
| SENS_run1_RHPexcluded | claude | 141 | 0.809 | 0.787 | -0.021 | -0.079 to 0.035 | 5 | 8 | 0.424 | 0.581 | 0.848 |
| SENS_run1_RHPexcluded | gemini | 141 | 0.752 | 0.773 | 0.021 | -0.033 to 0.075 | 8 | 5 | 0.424 | 0.581 | 0.848 |
| SENS_majority3_RHPwrong | chatgpt | 141 | 0.766 | 0.709 | -0.057 | -0.124 to 0.007 | 4 | 12 | 0.049 | 0.077 | 0.147 |
| SENS_majority3_RHPwrong | claude | 141 | 0.816 | 0.787 | -0.028 | -0.071 to 0.007 | 1 | 5 | 0.125 | 0.219 | 0.250 |
| SENS_majority3_RHPwrong | gemini | 141 | 0.773 | 0.773 | 0.000 | -0.052 to 0.049 | 5 | 5 | 1.000 | 1.000 | 1.000 |
| SENS_majority3_RHPexcluded | chatgpt | 141 | 0.766 | 0.709 | -0.057 | -0.124 to 0.007 | 4 | 12 | 0.049 | 0.077 | 0.147 |
| SENS_majority3_RHPexcluded | claude | 141 | 0.816 | 0.787 | -0.028 | -0.071 to 0.007 | 1 | 5 | 0.125 | 0.219 | 0.250 |
| SENS_majority3_RHPexcluded | gemini | 141 | 0.773 | 0.773 | 0.000 | -0.052 to 0.049 | 5 | 5 | 1.000 | 1.000 | 1.000 |
| SENS_threshold_gt0 | chatgpt | 141 | 0.787 | 0.723 | -0.064 | -0.116 to -0.008 | 3 | 12 | 0.021 | 0.035 | 0.064 |
| SENS_threshold_gt0 | claude | 141 | 0.816 | 0.794 | -0.021 | -0.079 to 0.035 | 5 | 8 | 0.424 | 0.581 | 0.424 |
| SENS_threshold_gt0 | gemini | 141 | 0.745 | 0.780 | 0.035 | -0.021 to 0.091 | 9 | 4 | 0.180 | 0.267 | 0.359 |
| SENS_threshold_ge5 | chatgpt | 141 | 0.745 | 0.709 | -0.035 | -0.091 to 0.022 | 5 | 10 | 0.210 | 0.302 | 0.539 |
| SENS_threshold_ge5 | claude | 141 | 0.773 | 0.738 | -0.035 | -0.084 to 0.008 | 4 | 9 | 0.180 | 0.267 | 0.539 |
| SENS_threshold_ge5 | gemini | 141 | 0.716 | 0.738 | 0.021 | -0.033 to 0.075 | 8 | 5 | 0.424 | 0.581 | 0.539 |
| SECONDARY_necrosis_present | chatgpt | 141 | 0.879 | 0.872 | -0.007 | -0.032 to 0.020 | 1 | 2 | 0.625 | 1.000 |  |
| SECONDARY_necrosis_present | claude | 141 | 0.865 | 0.879 | 0.014 | -0.020 to 0.047 | 4 | 2 | 0.453 | 0.688 |  |
| SECONDARY_necrosis_present | gemini | 141 | 0.858 | 0.858 | 0.000 | -0.051 to 0.056 | 5 | 5 | 1.000 | 1.000 |  |
| SECONDARY_slough_present | chatgpt | 141 | 0.738 | 0.688 | -0.050 | -0.103 to 0.008 | 4 | 11 | 0.077 | 0.118 |  |
| SECONDARY_slough_present | claude | 141 | 0.766 | 0.759 | -0.007 | -0.063 to 0.053 | 6 | 7 | 0.791 | 1.000 |  |
| SECONDARY_slough_present | gemini | 141 | 0.695 | 0.730 | 0.035 | -0.022 to 0.093 | 10 | 5 | 0.210 | 0.302 |  |
| SECONDARY_debridement_indicated | chatgpt | 141 | 0.780 | 0.674 | -0.106 | -0.200 to -0.008 | 7 | 22 | 0.005 | 0.008 |  |
| SECONDARY_debridement_indicated | claude | 141 | 0.801 | 0.723 | -0.078 | -0.137 to -0.017 | 3 | 14 | 0.008 | 0.013 |  |
| SECONDARY_debridement_indicated | gemini | 141 | 0.745 | 0.759 | 0.014 | -0.016 to 0.048 | 4 | 2 | 0.453 | 0.688 |  |

### 6. Repeatability across 3 runs (Fleiss kappa, valid answers)

Patient-cluster bootstrap CI.

| set | model | prompt | outcome | images (all runs valid) | kappa (95% CI) | % identical all runs |
|---|---|---|---|---|---|---|
| exploratory_secondary | chatgpt | time_structured | nonviable_present | 13 | 1.000 (1.000 to 1.000) | 1.000 |
| exploratory_secondary | chatgpt | time_structured | necrosis_present | 13 | 1.000 (1.000 to 1.000) | 1.000 |
| exploratory_secondary | chatgpt | time_structured | slough_present | 13 | 1.000 (1.000 to 1.000) | 1.000 |
| exploratory_secondary | chatgpt | time_structured | debridement_indicated | 13 | 1.000 (1.000 to 1.000) | 1.000 |
| exploratory_secondary | chatgpt | zero_shot | nonviable_present | 13 | 0.889 (0.639 to 1.000) | 0.923 |
| exploratory_secondary | chatgpt | zero_shot | necrosis_present | 13 | 1.000 (1.000 to 1.000) | 1.000 |
| exploratory_secondary | chatgpt | zero_shot | slough_present | 13 | 0.897 (0.639 to 1.000) | 0.923 |
| exploratory_secondary | chatgpt | zero_shot | debridement_indicated | 13 | 0.896 (0.639 to 1.000) | 0.923 |
| exploratory_secondary | claude | time_structured | nonviable_present | 13 | 0.894 (0.576 to 1.000) | 0.923 |
| exploratory_secondary | claude | time_structured | necrosis_present | 13 | 1.000 (1.000 to 1.000) | 1.000 |
| exploratory_secondary | claude | time_structured | slough_present | 13 | 0.894 (0.576 to 1.000) | 0.923 |
| exploratory_secondary | claude | time_structured | debridement_indicated | 13 | 0.897 (0.675 to 1.000) | 0.923 |
| exploratory_secondary | claude | zero_shot | nonviable_present | 13 | 1.000 (1.000 to 1.000) | 1.000 |
| exploratory_secondary | claude | zero_shot | necrosis_present | 13 | 1.000 (1.000 to 1.000) | 1.000 |
| exploratory_secondary | claude | zero_shot | slough_present | 13 | 0.873 (0.473 to 1.000) | 0.923 |
| exploratory_secondary | claude | zero_shot | debridement_indicated | 13 | 1.000 (1.000 to 1.000) | 1.000 |
| exploratory_secondary | gemini | time_structured | nonviable_present | 13 | 0.897 (0.639 to 1.000) | 0.923 |
| exploratory_secondary | gemini | time_structured | necrosis_present | 13 | 1.000 (1.000 to 1.000) | 1.000 |
| exploratory_secondary | gemini | time_structured | slough_present | 13 | 0.894 (0.576 to 1.000) | 0.923 |
| exploratory_secondary | gemini | time_structured | debridement_indicated | 13 | 1.000 (1.000 to 1.000) | 1.000 |
| exploratory_secondary | gemini | zero_shot | nonviable_present | 13 | 1.000 (1.000 to 1.000) | 1.000 |
| exploratory_secondary | gemini | zero_shot | necrosis_present | 13 | 1.000 (1.000 to 1.000) | 1.000 |
| exploratory_secondary | gemini | zero_shot | slough_present | 13 | 1.000 (1.000 to 1.000) | 1.000 |
| exploratory_secondary | gemini | zero_shot | debridement_indicated | 13 | 0.897 (0.589 to 1.000) | 0.923 |
| primary | chatgpt | time_structured | nonviable_present | 141 | 0.869 (0.787 to 0.945) | 0.915 |
| primary | chatgpt | time_structured | necrosis_present | 141 | 0.912 (0.817 to 0.979) | 0.972 |
| primary | chatgpt | time_structured | slough_present | 141 | 0.869 (0.787 to 0.945) | 0.915 |
| primary | chatgpt | time_structured | debridement_indicated | 141 | 0.852 (0.762 to 0.920) | 0.894 |
| primary | chatgpt | zero_shot | nonviable_present | 141 | 0.880 (0.814 to 0.941) | 0.936 |
| primary | chatgpt | zero_shot | necrosis_present | 141 | 0.947 (0.863 to 1.000) | 0.979 |
| primary | chatgpt | zero_shot | slough_present | 141 | 0.908 (0.845 to 0.964) | 0.950 |
| primary | chatgpt | zero_shot | debridement_indicated | 141 | 0.850 (0.767 to 0.921) | 0.922 |
| primary | claude | time_structured | nonviable_present | 140 | 0.871 (0.758 to 0.961) | 0.950 |
| primary | claude | time_structured | necrosis_present | 140 | 0.983 (0.935 to 1.000) | 0.993 |
| primary | claude | time_structured | slough_present | 140 | 0.871 (0.758 to 0.961) | 0.950 |
| primary | claude | time_structured | debridement_indicated | 140 | 0.805 (0.672 to 0.901) | 0.886 |
| primary | claude | zero_shot | nonviable_present | 141 | 0.901 (0.770 to 0.981) | 0.957 |
| primary | claude | zero_shot | necrosis_present | 141 | 0.958 (0.881 to 1.000) | 0.986 |
| primary | claude | zero_shot | slough_present | 141 | 0.901 (0.770 to 0.981) | 0.957 |
| primary | claude | zero_shot | debridement_indicated | 141 | 0.896 (0.756 to 0.979) | 0.957 |
| primary | gemini | time_structured | nonviable_present | 141 | 0.817 (0.720 to 0.904) | 0.908 |
| primary | gemini | time_structured | necrosis_present | 141 | 0.874 (0.754 to 0.962) | 0.950 |
| primary | gemini | time_structured | slough_present | 141 | 0.817 (0.720 to 0.904) | 0.908 |
| primary | gemini | time_structured | debridement_indicated | 141 | 0.862 (0.785 to 0.929) | 0.922 |
| primary | gemini | zero_shot | nonviable_present | 141 | 0.892 (0.826 to 0.946) | 0.936 |
| primary | gemini | zero_shot | necrosis_present | 141 | 0.898 (0.810 to 0.967) | 0.950 |
| primary | gemini | zero_shot | slough_present | 141 | 0.872 (0.806 to 0.931) | 0.922 |
| primary | gemini | zero_shot | debridement_indicated | 141 | 0.895 (0.828 to 0.953) | 0.943 |

### 7a. Debridement type vs reference (run 1, valid answers)

Weighted kappa CI: patient-cluster bootstrap (same reps and seed as the analysis). Matches debridement_type sheet: chatgpt/time_structured=0.267, chatgpt/zero_shot=0.339, claude/time_structured=0.388, claude/zero_shot=0.336, gemini/time_structured=0.239, gemini/zero_shot=0.248

| set | model | prompt | n | exact agreement | quadratic weighted kappa (95% CI) | under-call of sharp/surgical |
|---|---|---|---|---|---|---|
| primary | chatgpt | time_structured | 141 | 0.489 | 0.267 (0.137 to 0.393) | 34 |
| primary | chatgpt | zero_shot | 141 | 0.574 | 0.339 (0.188 to 0.480) | 30 |
| primary | claude | time_structured | 141 | 0.560 | 0.388 (0.187 to 0.550) | 18 |
| primary | claude | zero_shot | 141 | 0.596 | 0.336 (0.130 to 0.516) | 24 |
| primary | gemini | time_structured | 141 | 0.560 | 0.239 (0.037 to 0.426) | 26 |
| primary | gemini | zero_shot | 141 | 0.539 | 0.248 (0.056 to 0.424) | 26 |
| secondary | chatgpt | time_structured | 13 | 0.538 | 0.177 (-0.158 to 0.581) | 5 |
| secondary | chatgpt | zero_shot | 13 | 0.538 | 0.485 (0.035 to 0.833) | 4 |
| secondary | claude | time_structured | 13 | 0.692 | 0.651 (0.170 to 0.952) | 2 |
| secondary | claude | zero_shot | 13 | 0.692 | 0.504 (0.015 to 0.930) | 3 |
| secondary | gemini | time_structured | 13 | 0.923 | 0.955 (0.835 to 1.000) | 1 |
| secondary | gemini | zero_shot | 13 | 0.846 | 0.780 (0.328 to 1.000) | 1 |

### 7b. Confusion matrix, primary | chatgpt | time_structured

|  | pred: none | pred: autolytic_or_enzymatic | pred: sharp_or_surgical |
|---|---|---|---|
| ref: none | 20 | 9 | 0 |
| ref: autolytic_or_enzymatic | 27 | 44 | 2 |
| ref: sharp_or_surgical | 10 | 24 | 5 |

### 7b. Confusion matrix, primary | chatgpt | zero_shot

|  | pred: none | pred: autolytic_or_enzymatic | pred: sharp_or_surgical |
|---|---|---|---|
| ref: none | 14 | 13 | 2 |
| ref: autolytic_or_enzymatic | 13 | 58 | 2 |
| ref: sharp_or_surgical | 3 | 27 | 9 |

### 7b. Confusion matrix, primary | claude | time_structured

|  | pred: none | pred: autolytic_or_enzymatic | pred: sharp_or_surgical |
|---|---|---|---|
| ref: none | 14 | 8 | 7 |
| ref: autolytic_or_enzymatic | 23 | 44 | 6 |
| ref: sharp_or_surgical | 1 | 17 | 21 |

### 7b. Confusion matrix, primary | claude | zero_shot

|  | pred: none | pred: autolytic_or_enzymatic | pred: sharp_or_surgical |
|---|---|---|---|
| ref: none | 12 | 10 | 7 |
| ref: autolytic_or_enzymatic | 11 | 57 | 5 |
| ref: sharp_or_surgical | 0 | 24 | 15 |

### 7b. Confusion matrix, primary | gemini | time_structured

|  | pred: none | pred: autolytic_or_enzymatic | pred: sharp_or_surgical |
|---|---|---|---|
| ref: none | 14 | 6 | 9 |
| ref: autolytic_or_enzymatic | 16 | 52 | 5 |
| ref: sharp_or_surgical | 3 | 23 | 13 |

### 7b. Confusion matrix, primary | gemini | zero_shot

|  | pred: none | pred: autolytic_or_enzymatic | pred: sharp_or_surgical |
|---|---|---|---|
| ref: none | 15 | 5 | 9 |
| ref: autolytic_or_enzymatic | 19 | 48 | 6 |
| ref: sharp_or_surgical | 3 | 23 | 13 |

### 7b. Confusion matrix, secondary | chatgpt | time_structured

|  | pred: none | pred: autolytic_or_enzymatic | pred: sharp_or_surgical |
|---|---|---|---|
| ref: none | 6 | 1 | 0 |
| ref: autolytic_or_enzymatic | 0 | 1 | 0 |
| ref: sharp_or_surgical | 3 | 2 | 0 |

### 7b. Confusion matrix, secondary | chatgpt | zero_shot

|  | pred: none | pred: autolytic_or_enzymatic | pred: sharp_or_surgical |
|---|---|---|---|
| ref: none | 5 | 2 | 0 |
| ref: autolytic_or_enzymatic | 0 | 1 | 0 |
| ref: sharp_or_surgical | 1 | 3 | 1 |

### 7b. Confusion matrix, secondary | claude | time_structured

|  | pred: none | pred: autolytic_or_enzymatic | pred: sharp_or_surgical |
|---|---|---|---|
| ref: none | 5 | 2 | 0 |
| ref: autolytic_or_enzymatic | 0 | 1 | 0 |
| ref: sharp_or_surgical | 1 | 1 | 3 |

### 7b. Confusion matrix, secondary | claude | zero_shot

|  | pred: none | pred: autolytic_or_enzymatic | pred: sharp_or_surgical |
|---|---|---|---|
| ref: none | 6 | 1 | 0 |
| ref: autolytic_or_enzymatic | 0 | 1 | 0 |
| ref: sharp_or_surgical | 2 | 1 | 2 |

### 7b. Confusion matrix, secondary | gemini | time_structured

|  | pred: none | pred: autolytic_or_enzymatic | pred: sharp_or_surgical |
|---|---|---|---|
| ref: none | 7 | 0 | 0 |
| ref: autolytic_or_enzymatic | 0 | 1 | 0 |
| ref: sharp_or_surgical | 0 | 1 | 4 |

### 7b. Confusion matrix, secondary | gemini | zero_shot

|  | pred: none | pred: autolytic_or_enzymatic | pred: sharp_or_surgical |
|---|---|---|---|
| ref: none | 6 | 0 | 1 |
| ref: autolytic_or_enzymatic | 0 | 1 | 0 |
| ref: sharp_or_surgical | 0 | 1 | 4 |

### 8. Exploratory set (WoundTissue, 13 cut-out images): non-viable tissue present, run 1

Descriptive only; patient identity unknown (each image its own cluster). Paired diff: chatgpt 0.000 (b=1, c=1), claude -0.077 (b=1, c=2), gemini 0.000 (b=0, c=0)

| model | prompt | n | accuracy (95% CI) | sensitivity | specificity |
|---|---|---|---|---|---|
| chatgpt | time_structured | 13 | 0.846 (0.578 to 0.957) | 0.833 | 0.857 |
| chatgpt | zero_shot | 13 | 0.846 (0.578 to 0.957) | 1.000 | 0.714 |
| claude | time_structured | 13 | 0.692 (0.424 to 0.873) | 0.833 | 0.571 |
| claude | zero_shot | 13 | 0.769 (0.497 to 0.918) | 0.667 | 0.857 |
| gemini | time_structured | 13 | 1.000 (0.772 to 1.000) | 1.000 | 1.000 |
| gemini | zero_shot | 13 | 1.000 (0.772 to 1.000) | 1.000 | 1.000 |

### 9a. Tokens per call (mean) and latency

output = as reported by provider (OpenAI/Anthropic include reasoning; Google does not); output_incl_thinking is comparable.

| model_name | prompt | calls | input | output | thinking | output_incl_thinking | latency_median_s |
|---|---|---|---|---|---|---|---|
| chatgpt | time_structured | 462 | 1400.019 | 251.000 | 51.335 | 251.000 | 9.480 |
| chatgpt | zero_shot | 462 | 1295.019 | 82.677 | 19.091 | 82.677 | 4.170 |
| claude | time_structured | 462 | 1655.403 | 462.392 | 33.225 | 462.392 | 4.530 |
| claude | zero_shot | 462 | 1494.403 | 89.082 | 10.660 | 89.082 | 1.855 |
| gemini | time_structured | 462 | 1466.130 | 185.346 | 549.015 | 734.361 | 8.600 |
| gemini | zero_shot | 462 | 1358.130 | 71.823 | 358.866 | 430.688 | 6.310 |

### 9b. Model versions served and query dates (UTC)

| model_name | model_id_requested | served | all_served_equal_requested | finish_reasons | first_query_utc | last_query_utc |
|---|---|---|---|---|---|---|
| chatgpt | gpt-6.2-sol | gpt-6.2-sol | True | stop 924 | 2026-12-04T10:50:19.711759+00:00 | 2026-12-04T16:22:49.982145+00:00 |
| claude | claude-sonnet-5-5 | claude-sonnet-5-5 | True | end_turn 924 | 2026-12-04T10:50:02.662277+00:00 | 2026-12-04T16:23:36.616827+00:00 |
| gemini | gemini-3.8-flash | gemini-3.8-flash | True | FinishReason.STOP 924 | 2026-12-04T10:50:08.832784+00:00 | 2026-12-04T16:23:30.497698+00:00 |

### 10. Model settings logged

| model_name | model_id_requested | model_id_served | temperature | top_p | max_output_tokens | thinking_enabled | thinking_effort | thinking_budget_tokens | web_access | channel |
|---|---|---|---|---|---|---|---|---|---|---|
| claude | claude-sonnet-5-5 | claude-sonnet-5-5 | default | default | 4000 | True | high | default | off | API |
| gemini | gemini-3.8-flash | gemini-3.8-flash | default | default | 4000 | default | default | default | off | API |
| chatgpt | gpt-6.2-sol | gpt-6.2-sol | default | default | 4000 | default | default | default | off | API |
