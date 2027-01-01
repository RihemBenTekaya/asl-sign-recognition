# ASL Sign Recognition — Landmark Tracking

Projet semestriel 4 · Génie Informatique DS · **Sujet 5.5 : Sign Language Recognition**

Système qui reconnaît un vocabulaire limité de **signes ASL dynamiques** à partir du suivi
temporel des landmarks des **mains et du haut du corps**, puis les **convertit en texte**,
en temps réel (webcam) ou sur une vidéo enregistrée.

```
caméra / vidéo ─► MediaPipe (mains + corps, mode tracking)
               ─► suivi temporel : lissage One Euro + comblement des pertes de détection
               ─► features invariantes (repère corporel + forme des mains + vitesses)
               ─► fenêtre glissante de 30 frames ─► classifieur séquentiel (GRU / Transformer…)
               ─► logique de décision (lissage des probabilités, stabilité, seuil, rejet, anti-répétition)
               ─► gloses ─► phrase en anglais ─► affichage + synthèse vocale
```

## Livrables

- **Rapport technique** : `docs/rapport.pdf`
- **Démonstration** : en direct à la webcam lors de la soutenance — `python apps/web_app.py`, puis ouvrir http://127.0.0.1:8000
- **Équipe** : Hiba Ibraham, Rihem Ben Tekaya

## Résultats

Entraînement sur le dataset public [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/)
(578 vidéos, 44 signeurs). Test sur **7 signeurs jamais vus** pendant l'entraînement (105 séquences) :

| Modèle | Accuracy | F1 macro | Latence CPU |
|---|---|---|---|
| MLP (baseline) | 73,3 % | 0,649 | 0,47 ms |
| LSTM | 90,5 % | 0,877 | 1,40 ms |
| GRU | 90,5 % | 0,879 | 4,83 ms |
| CNN 1D | 85,7 % | 0,840 | 1,10 ms |
| **Transformer** (retenu) | **94,3 %** | **0,914** | 0,60 ms |

Validation croisée par signeur (5 plis, 44 signeurs) du Transformer : **94,3 % ± 0,9** d'accuracy,
contre 92,0 % ± 2,0 avant les réglages anti-surapprentissage (dropout 0,5, weight decay 0,05,
augmentation renforcée). Détail des réglages testés : `results/cv/summary.md`.

Détails : `results/comparison.md`, matrices de confusion et erreurs dans `results/<modèle>/`.
Démonstration : `python apps/live_app.py --checkpoint models/transformer/best.pt`.

## Vocabulaire (13 classes)

| Glose | Exécution (résumé — à vérifier sur un dictionnaire vidéo ASL) |
|---|---|
| `hello` | main plate, salut partant du front vers l'extérieur |
| `thank_you` | bout des doigts de la main plate au menton, puis vers l'avant |
| `please` | main plate sur la poitrine, mouvement circulaire |
| `yes` | poing (S) qui « hoche » au niveau du poignet |
| `no` | index et majeur qui se referment sur le pouce |
| `help` | poing pouce levé posé sur la paume de l'autre main, les deux montent |
| `sorry` | poing (A) en cercle sur la poitrine |
| `eat` | doigts réunis (O plat) qui tapotent la bouche |
| `drink` | main en C inclinée vers la bouche (comme un verre) |
| `more` | bouts des doigts des deux mains (O plat) qui se touchent deux fois |
| `me` | index pointé vers sa poitrine |
| `you` | index pointé vers l'interlocuteur |
| `nothing` | **classe de rejet** : repos, mains baissées, se gratter, gestes quelconques |

Références conseillées pour apprendre les signes : Lifeprint (lifeprint.com) et Handspeak (handspeak.com).
Le vocabulaire se modifie dans `config.yaml` (liste `signs`).

## Installation

```bash
python -m venv .venv
source .venv/bin/activate            # Windows : .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                      # optionnel (les scripts fonctionnent sans)
pytest                                # 22 tests, sans caméra
```

Python 3.10 à 3.12 recommandé. Les modèles MediaPipe (`hand_landmarker.task`,
`pose_landmarker_lite.task`) sont téléchargés automatiquement dans `models/mediapipe/`
au premier lancement. Un CPU suffit : pas de GPU requis.

## Utilisation pas à pas

### 1. Collecte des données (les deux membres du binôme)

```bash
python scripts/collect.py --signer ahmed
python scripts/collect.py --signer salma
```

Pour chaque signe : `ESPACE` démarre la série ; les séquences s'enchaînent (compte à rebours
puis 30 frames). `r` refait la dernière séquence, `p` pause, `n` signe suivant, `q` quitter.
Par défaut, 40 séquences par signe, soit environ 20 minutes par personne.

Conseils pour une bonne généralisation :
- variez **la lumière, le fond, la distance, la tenue et l'angle** d'une série à l'autre ;
- commencez et terminez chaque signe **mains baissées** ;
- pour `nothing`, enregistrez du repos, des mains qui bougent sans signer, se gratter, ajuster ses lunettes…

Vous pouvez aussi filmer des clips au téléphone (un clip = un signe) :
`data/videos/<signeur>/<signe>/clip.mp4`, puis lancer `python scripts/extract_from_videos.py`.

#### Option sans enregistrement : dataset public ASL Citizen

[ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) (Microsoft Research) :
environ 83 000 vidéos de 2 700 signes, faites par 52 signeurs filmés à leur webcam. Le script ne télécharge
que les vidéos des signes du vocabulaire, pas l'archive complète de 42,8 Go :

```bash
python scripts/download_asl_citizen.py --check     # vérifie que les 12 signes existent (rapport)
python scripts/download_asl_citizen.py             # télécharge (~ quelques centaines de Mo)
python scripts/extract_from_videos.py              # vidéos -> landmarks (data/raw/)
```

La classe `nothing` est construite à partir d'autres signes du dataset (hors vocabulaire).
`data/asl_citizen/manifest.csv` garde la trace de chaque vidéo (signeur, glose, split officiel).
Avec ce dataset, gardez `split.mode: signer_random` : les signeurs de test ne sont jamais vus à l'entraînement.
Licence : Microsoft Research (usage de recherche, non commercial), à citer dans le rapport.

### 2. Contrôle qualité

```bash
python scripts/inspect_dataset.py
```

Ce script produit `results/dataset/` : effectifs par signe et par signeur, taux de détection
des mains, **séquences suspectes à réenregistrer** et trajectoires moyennes par signe.

### 3. Entraînement et étude comparative

```bash
python -m slr.train --model gru                 # un modèle (+ évaluation sur le test)
python scripts/compare_models.py                # mlp, lstm, gru, cnn1d, transformer
```

(Sans `pip install -e .`, préfixez par `PYTHONPATH=src`.)

Sorties :
- `models/<modèle>/` : `best.pt`, courbes, découpage ;
- `results/<modèle>/` : métriques, rapport par classe, **matrice de confusion**, liste des erreurs ;
- `results/comparison.md` : tableau prêt pour le rapport.

**Généralisation inter-signeur** (recommandée pour le rapport) : dans `config.yaml`, mettez
`split.mode: signer` et `test_signers: ["salma"]`. Le modèle est alors entraîné sur un membre
du binôme et testé sur l'autre.

### 4. Application

```bash
python apps/web_app.py                                                        # interface web : http://127.0.0.1:8000
python apps/live_app.py --checkpoint models/transformer/best.pt                       # webcam
python apps/live_app.py --checkpoint models/transformer/best.pt --source test.mp4 --save out.mp4
streamlit run apps/streamlit_app.py                                           # interface web (vidéo)
```

- **web_app** est l'interface principale : webcam en direct dans le navigateur, mode entraînement
  (un signe est demandé, l'application vérifie qu'il est bien fait), analyse d'une vidéo avec chronologie
  et courbes de confiance, et comparaison des modèles.
- **live_app** affiche les landmarks, l'état (repos, signe en cours, mot validé), le top 5 des
  probabilités, les gloses et le texte. Touches : `c` effacer, `u` annuler, `s` lire à voix haute,
  `h` afficher/masquer le **guide des signes**.
- Le **guide des signes** (affiché par défaut) liste les 12 signes et comment les faire : une personne
  qui ne connaît pas l'ASL (le jury) peut tester directement à la webcam. Le signe en cours de
  reconnaissance y est surligné en orange, le dernier mot validé en vert. Les descriptions se
  modifient dans `signs_guide.yaml` ; elles apparaissent aussi pendant la collecte et dans l'interface web.
- **streamlit_app** prend une vidéo inédite et affiche la transcription, la chronologie des signes,
  les courbes de confiance, le WER si l'on saisit la référence, et la vidéo annotée téléchargeable.

### 5. Évaluation sur vidéos inédites (protocole de soutenance)

Filmez des phrases (ex. « HELLO ME HELP YOU ») dans `data/test_videos/` et annotez-les comme dans
`data/test_videos/annotations_example.csv`, puis lancez :

```bash
python scripts/eval_videos.py --checkpoint models/transformer/best.pt \
       --annotations data/test_videos/annotations.csv --save-videos
```

Le script calcule le **WER** (taux d'erreur de mots), les substitutions, suppressions et insertions,
le taux de phrases exactes, le FPS et le taux de détection des mains, **globalement et par condition**
(lumière, fond, distance…).

> ⚠️ Réglez les seuils (`inference` dans `config.yaml`) sur des vidéos de **validation**, jamais sur
> les vidéos de test : sinon, le résultat est optimiste.

## Métriques suivies

| Niveau | Métrique |
|---|---|
| Signes isolés | accuracy, F1 macro, top-3, matrice de confusion, rapport par classe |
| Généralisation | accuracy inter-signeur (`split.mode: signer`) |
| Flux continu | WER, S/D/I, phrases exactes, par condition de tournage |
| Temps réel | FPS de bout en bout, latence du modèle (ms), taux de détection des mains |

## Structure du dépôt

```
config.yaml               paramètres (vocabulaire, données, tracking, entraînement, décision)
signs_guide.yaml          description de chaque signe (guide affiché dans les applications)
src/slr/
  landmarks.py            extraction MediaPipe (mains + corps) et attribution gauche/droite
  tracking.py             suivi temporel : filtre One Euro + comblement des pertes
  features.py             normalisation (repère corporel, forme de main) + vitesses
  augment.py              augmentations (rotation, bruit, vitesse, décalage, pertes, miroir)
  dataset.py              scan, découpage train/val/test, Dataset PyTorch, négatifs partiels
  models.py               MLP (baseline), LSTM, GRU, CNN 1D, Transformer
  train.py / evaluate.py  entraînement (early stopping) et évaluation
  inference.py            moteur temps réel : fenêtre glissante + logique de décision
  sentence.py             gloses -> texte
  metrics.py              WER / distance d'édition
  pipeline.py             traitement d'une vidéo complète, annotation
  visualization.py        dessin des landmarks, du panneau et du guide des signes
  sign_help.py            chargement du guide des signes
scripts/                  collecte, dataset ASL Citizen, validation croisée, extraction de clips, contrôle qualité, comparaison, éval vidéos
apps/                     web_app.py + web/ (interface web), live_app.py (OpenCV), streamlit_app.py
tests/                    tests unitaires et de bout en bout (données synthétiques)
docs/methodologie.md      justification des choix et plan de rapport
```

## Confidentialité

Seuls les landmarks (`.npy`) sont nécessaires à l'entraînement. Les vidéos brutes sont exclues
du dépôt par `.gitignore`. Obtenez l'accord de toute personne filmée.
