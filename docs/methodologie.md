# Méthodologie et justification des choix

Ce document sert de base au rapport et à la soutenance (§3.2 et §6.3 du cahier des charges).

## 1. Problématique

Les personnes sourdes qui signent en ASL ont souvent du mal à communiquer avec des personnes
qui ne connaissent pas la langue des signes. L'objectif est de reconnaître, à partir d'une webcam
ordinaire et en temps réel sur CPU, un vocabulaire limité de signes ASL **dynamiques**, puis
d'afficher la phrase correspondante en texte, voire de la lire à voix haute.

Ce qui rend le problème difficile :
- un signe est défini par la **forme de la main**, sa **position par rapport au corps** et son **mouvement** ;
- en flux continu, il faut savoir **quand** un signe commence et finit, et rejeter les gestes parasites ;
- le système doit fonctionner sur un **signeur et une vidéo inédits**.

## 2. Étude comparative des approches

| Approche | Avantages | Inconvénients | Retenue ? |
|---|---|---|---|
| CNN 3D / vidéo brute (I3D, SlowFast) | état de l'art sur les grands datasets | GPU nécessaire, milliers de vidéos, sensible au fond et à l'éclairage | Non |
| Classification d'images (CNN 2D sur une frame) | simple | ignore le mouvement ; ne convient qu'à l'alphabet statique | Non |
| **Landmarks + modèle séquentiel** | léger (CPU), invariant au fond et aux vêtements, peu de données nécessaires | dépend de la qualité de détection des mains | **Oui** |

Choix de l'extracteur de landmarks :

| Outil | Mains (21 pts) | Corps | Temps réel CPU | Commentaire |
|---|---|---|---|---|
| **MediaPipe Hands + Pose** | oui | oui (33 pts) | oui | préentraîné, mode *tracking* vidéo |
| OpenPose | oui | oui | non (GPU) | lourd, licence non commerciale |
| YOLOv8-pose (Ultralytics) | non (corps seul) | oui (17 pts) | oui | pas de doigts, insuffisant pour la langue des signes |

**Pas de fine-tuning de MediaPipe** : les landmarks sont suffisamment précis pour la tâche, et
l'adaptation porte sur le classifieur entraîné sur nos propres données (§4.2 : fine-tuning
seulement s'il est justifié).

## 3. Suivi temporel (cœur du sujet « Landmark Tracking »)

1. **Tracking MediaPipe** (mode VIDEO) : après la première détection, la main est suivie d'une
   image à l'autre au lieu d'être redétectée. C'est plus rapide et plus stable.
2. **Attribution gauche/droite par le corps** : chaque main est associée au poignet de la pose le
   plus proche. Cette méthode est robuste que la vidéo soit en miroir ou non, contrairement à
   l'étiquette *handedness* de MediaPipe.
3. **Filtre One Euro** (Casiez et al., CHI 2012) : il lisse fortement quand la main est lente
   (supprime le tremblement) et faiblement quand elle est rapide (peu de latence).
4. **Comblement des pertes** : une main perdue pendant 5 frames au plus garde sa dernière position.
   Au-delà, elle est déclarée absente.

Expérience conseillée pour le rapport : mesurer le jitter (écart-type de la position du poignet
main immobile) avec et sans filtre, et l'impact sur l'accuracy et le WER.

## 4. Représentation (features)

- **Repère corporel** : origine au milieu des épaules, unité égale à la largeur des épaules.
  Le signe est ainsi invariant à la position du signeur dans l'image et à sa distance à la caméra.
- **Position des mains** dans ce repère : où le signe est fait (bouche pour EAT, poitrine pour PLEASE).
- **Forme de la main** relative au poignet et normalisée par la taille de la main : configuration des doigts.
- **Vitesses** (différences entre frames) : dynamique du mouvement.
- Coordonnées exprimées en hauteurs d'image : distances isotropes quel que soit le format vidéo.

## 5. Modèles comparés

| Modèle | Rôle dans l'étude |
|---|---|
| MLP sur statistiques temporelles | **baseline** sans modélisation de l'ordre temporel |
| LSTM / GRU bidirectionnels | modèles récurrents classiques |
| CNN 1D dilaté | convolutions temporelles, rapide |
| Transformer (2 couches) | attention, plus de paramètres |

Le script `scripts/compare_models.py` produit le tableau comparatif : accuracy, F1, nombre de
paramètres, latence et temps d'entraînement.

## 6. Logique applicative (au-delà de l'affichage des landmarks)

- Fenêtre glissante de 30 frames, prédiction toutes les 2 frames.
- **Classe de rejet `nothing`** et **négatifs partiels** à l'entraînement (fenêtres ne contenant que
  le début ou la fin d'un signe) : on réduit les fausses détections pendant les transitions.
- Validation d'un mot : moyenne des probabilités ≥ seuil, même classe plusieurs fois de suite,
  période réfractaire, pas de répétition sans pause.
- Construction de la phrase (gloses puis texte anglais), annulation et effacement, synthèse vocale.

## 7. Données

- Données propres : 2 signeurs × 13 classes × 40 séquences ≈ 1 040 séquences, en conditions
  variées. Les conditions de collecte (date, lieu, lumière, caméra, FPS) sont à documenter dans
  le rapport.
- Contrôle qualité automatique (`inspect_dataset.py`).
- Option de comparaison : un sous-ensemble de WLASL pour les mêmes gloses (vérifier la licence).
- Augmentations : rotation, bruit, vitesse, décalage temporel, pertes de main, miroir (gaucher).

## 8. Protocole d'évaluation

1. **Signes isolés**, découpage stratifié : accuracy, F1 macro, matrice de confusion.
2. **Inter-signeur** : entraînement sur A, test sur B (puis l'inverse) ; c'est le vrai indicateur
   de généralisation.
3. **Phrases continues sur vidéos inédites**, avec un WER par condition (lumière normale,
   contre-jour, fond chargé, 2 m de distance, autre caméra).
4. **Performance** : FPS de bout en bout sur la machine de démonstration.
5. **Analyse d'erreurs** : paires confondues (ex. EAT/DRINK, ME/YOU), causes probables (main
   hors champ, occlusion main-visage, flou de mouvement) et pistes d'amélioration.

## 9. Limites connues (à discuter honnêtement)

- Vocabulaire fermé : un signe hors vocabulaire est soit rejeté (`nothing`), soit mal classé.
- Expressions faciales non utilisées, alors qu'elles portent du sens grammatical en ASL.
- Traduction mot à mot : la grammaire ASL n'est pas celle de l'anglais.
- Sensibilité aux occlusions main-visage et aux mouvements très rapides (flou).
- Les deux signeurs ne sont pas des signeurs natifs.

## 10. Plan de rapport suggéré

1. Introduction et problématique
2. État de l'art et étude comparative
3. Architecture du système
4. Données : collecte, annotation, qualité
5. Suivi temporel et features
6. Modèles et entraînement
7. Expérimentations et résultats (tableaux, matrices de confusion, WER)
8. Analyse d'erreurs et limites
9. Interface et démonstration
10. Conclusion et perspectives (plus de signes, expressions faciales, modèle CTC pour le signage continu)
11. Contributions de chaque membre du binôme
