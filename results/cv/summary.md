| Réglage | Modèle | Accuracy (CV) | F1 macro (CV) | Acc. entraînement | Écart | Paramètres modifiés |
|---|---|---|---|---|---|---|
| base | transformer | 0.920 ± 0.020 | 0.913 ± 0.026 | 0.995 ± 0.009 | +0.075 | - |
| regularisation | transformer | 0.941 ± 0.008 | 0.938 ± 0.012 | 1.000 ± 0.000 | +0.059 | training.dropout=0.5 training.weight_decay=0.05 |
| augmentation | transformer | 0.936 ± 0.028 | 0.934 ± 0.032 | 0.997 ± 0.007 | +0.061 | training.augment.mirror=0.5 training.augment.rotation_deg=15 training.augment.speed=[0.7,1.3] training.augment.jitter=0.006 training.augment.hand_dropout=0.1 |
| reg+aug | transformer | 0.943 ± 0.009 | 0.942 ± 0.011 | 0.998 ± 0.003 | +0.055 | training.dropout=0.5 training.weight_decay=0.05 training.augment.mirror=0.5 training.augment.rotation_deg=15 training.augment.speed=[0.7,1.3] training.augment.jitter=0.006 training.augment.hand_dropout=0.1 |
| reg+petit | transformer | 0.924 ± 0.014 | 0.918 ± 0.024 | 1.000 ± 0.000 | +0.076 | training.dropout=0.5 training.weight_decay=0.05 training.hidden=64 |
| reg-fort+aug | transformer | 0.939 ± 0.032 | 0.934 ± 0.047 | 0.987 ± 0.020 | +0.048 | training.dropout=0.6 training.weight_decay=0.1 training.augment.mirror=0.5 training.augment.rotation_deg=15 training.augment.speed=[0.7,1.3] training.augment.jitter=0.006 training.augment.hand_dropout=0.1 |
