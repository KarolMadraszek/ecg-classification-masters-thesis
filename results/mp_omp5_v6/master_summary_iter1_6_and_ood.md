| Iteracja / Model                                                      | Macro AUC (95% CI)      | Micro AUC   | Macro F1 (95% CI)       |
|:----------------------------------------------------------------------|:------------------------|:------------|:------------------------|
| Iteracja 1 (zamrożone wagi, próg 0,50): Baseline CNN (omp_25)         | 0,7777                  | —           | 0,4688                  |
| Iteracja 2 (fine-tuning, próg 0,50): Baseline CNN (omp_25)            | 0,7517 [0;7380; 0;7643] | 0,7894      | 0,3981 [0;3777; 0;4172] |
| Iteracja 2 (fine-tuning, próg 0,50): DenseNet121 (omp_25)             | 0,6924 [0;6798; 0;7085] | —           | —                       |
| Iteracja 3 (Focal Loss + Youden): Baseline CNN (mp_25)                | 0,7370 [0,7233; 0,7497] | 0,7537      | 0,4971 [0,4799; 0,5135] |
| Iteracja 4 (+ [age, sex], Youden): DenseNet121 + [age, sex] (omp_25)  | 0,7581 [0,7450; 0,7709] | 0,7519      | 0,5120 [0,4961; 0,5280] |
| Iteracja 4 (+ [age, sex], Youden): Baseline CNN + [age, sex] (omp_25) | 0,7581 [0,7450; 0,7709] | 0,7519      | 0,5120 [0,4961; 0,5280] |
| Iteracja 4 (+ [age, sex], Youden): Baseline CNN + [age, sex] (mp_25)  | 0,7571 [0,7439; 0,7693] | 0,7588      | 0,5170 [0,5023; 0,5310] |
| Iteracja 5 (Optuna + Youden): v5_optuna_omp_25                        | 0,7805 [0,7685; 0,7927] | 0,8033      | 0,5313 [0,5168; 0,5469] |
| Iteracja 5 (Optuna + Youden): v5_optuna_mp_25                         | 0,7846 [0,7733; 0,7961] | 0,7684      | 0,5423 [0,5287; 0,5566] |
| Iteracja 6 (Zespół, Fold 10): 0,46 MP_25 + 0,54 OMP_25                | 0,8004 [0,7895; 0,8119] | 0,8061      | 0,5540 [0,5399; 0,5682] |
| (OOD - aparat AT-6 6): ood_ensemble (0,34 MP + 0,66 OMP)              | 0,7955 [0,7838; 0,8072] | 0,8094      | 0,5482 [0,5333; 0,5626] |