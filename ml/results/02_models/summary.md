# Stage 4: model comparison (nested GridSearchCV)

Mean ± std over outer folds (A: 3 folds = one held-out player each; B: 5 stratified folds).
Train = best pipeline refit on the outer-training data; validation = mean inner-CV score of the chosen settings (GridSearchCV `best_score_`); **test = outer fold, never used for tuning**.

| Model | Scheme | Train acc | Train F1 | Val acc | Val F1 | **Test acc** | **Test F1** | Test precision | Test recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Decision tree | A (new player) | 0.975 ± 0.010 | 0.975 ± 0.010 | 0.732 ± 0.069 | 0.694 ± 0.089 | **0.758 ± 0.104** | **0.739 ± 0.113** | 0.778 ± 0.103 | 0.756 ± 0.103 |
| Decision tree | B (player seen) | 0.962 ± 0.015 | 0.961 ± 0.015 | 0.922 ± 0.026 | 0.920 ± 0.027 | **0.912 ± 0.059** | **0.908 ± 0.065** | 0.920 ± 0.053 | 0.911 ± 0.060 |
| KNN | A (new player) | 0.978 ± 0.031 | 0.978 ± 0.031 | 0.796 ± 0.087 | 0.782 ± 0.095 | **0.632 ± 0.152** | **0.607 ± 0.182** | 0.732 ± 0.114 | 0.632 ± 0.148 |
| KNN | B (player seen) | 0.992 ± 0.016 | 0.992 ± 0.016 | 0.960 ± 0.011 | 0.960 ± 0.011 | **0.944 ± 0.060** | **0.942 ± 0.063** | 0.949 ± 0.059 | 0.943 ± 0.061 |
| Random forest | A (new player) | 0.989 ± 0.015 | 0.989 ± 0.016 | 0.827 ± 0.076 | 0.810 ± 0.094 | **0.792 ± 0.086** | **0.780 ± 0.090** | 0.814 ± 0.085 | 0.791 ± 0.085 |
| Random forest | B (player seen) | 0.992 ± 0.012 | 0.992 ± 0.012 | 0.952 ± 0.007 | 0.951 ± 0.008 | **0.920 ± 0.062** | **0.916 ± 0.069** | 0.925 ± 0.064 | 0.919 ± 0.063 |

F1, precision and recall are macro averages over the three shot types.

## Most common best hyperparameters (count = outer folds that chose the value)

| Model | Scheme | Best parameters |
| --- | --- | --- |
| Decision tree | A (new player) | k=10 (2/3), max_depth=2 (3/3), min_samples_leaf=1 (2/3), criterion=gini (3/3) |
| Decision tree | B (player seen) | k=10 (4/5), max_depth=2 (4/5), min_samples_leaf=8 (2/5), criterion=gini (4/5) |
| KNN | A (new player) | k=10 (2/3), n_neighbors=1 (2/3), weights=uniform (3/3), p=1 (2/3) |
| KNN | B (player seen) | k=all (4/5), n_neighbors=1 (3/5), weights=uniform (4/5), p=1 (4/5) |
| Random forest | A (new player) | k=40 (2/3), n_estimators=50 (3/3), max_depth=None (3/3), min_samples_leaf=1 (2/3) |
| Random forest | B (player seen) | k=all (4/5), n_estimators=50 (5/5), max_depth=None (4/5), min_samples_leaf=1 (3/5) |
