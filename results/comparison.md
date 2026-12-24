Découpage : `signer_random` — seed 42

| Modèle | Accuracy | F1 macro | Top-3 | Paramètres | Latence CPU (ms) | Entraînement (s) |
|---|---|---|---|---|---|---|
| mlp | 0.733 | 0.649 | 0.971 | 296,461 | 0.47 | 23 |
| lstm | 0.905 | 0.877 | 0.990 | 770,701 | 1.40 | 69 |
| gru | 0.905 | 0.879 | 0.990 | 605,837 | 4.83 | 80 |
| cnn1d | 0.857 | 0.840 | 0.981 | 233,357 | 1.10 | 29 |
| transformer | 0.943 | 0.914 | 1.000 | 326,925 | 0.60 | 37 |
