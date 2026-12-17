# Nouveaux sprites Pokémon avec un DCGAN

Projet final du module **IA générative** (ESEO, 2026–2027), sujet 03 « GAN ou VAE — nouveaux sprites ».

**Auteur :** Clément (travail individuel)

> ⚠️ Les sections marquées **À COMPLÉTER** attendent les résultats de l'entraînement complet sur le vrai dataset.

## 1. Problématique

L'objectif est de générer des **créatures originales façon Pokémon en 32 × 32 pixels**, à partir d'un vecteur
aléatoire, après avoir appris la distribution des sprites existants.

- **Entrée :** un vecteur latent `z ~ N(0, I)` (dimension 100 par défaut).
- **Sortie :** une image RGB 32 × 32.
- **Usage visé :** inspiration rapide pour des icônes ou des créatures de jeu en pixel art.

**Pourquoi un GAN (DCGAN) plutôt qu'un VAE ?** Un VAE optimise une reconstruction pixel à pixel (MSE/BCE), ce qui
moyenne les détails et produit des images floues, un défaut très visible sur du pixel art. Le GAN n'a pas de perte de
reconstruction : le discriminateur pénalise directement les images peu réalistes, ce qui donne des contours plus nets.
En contrepartie, l'entraînement adversarial est instable et peut s'effondrer sur quelques modes (*mode collapse*),
risque accru par la petite taille du dataset. L'évaluation ci-dessous vérifie donc explicitement la diversité et la
nouveauté des sorties. Le DCGAN (Radford et al., 2016) est l'architecture convolutionnelle de référence, simple et
bien documentée, adaptée à de petites images.

## 2. Données

| | |
|---|---|
| Dataset | [Pokemon Images Dataset (kvpratama)](https://www.kaggle.com/datasets/kvpratama/pokemon-images-dataset), version 2 |
| Contenu | 819 images PNG 256 × 256 à fond transparent (+ copies JPG non utilisées) |
| Licence déclarée sur Kaggle | CC0 : Public Domain |
| Origine indiquée par l'auteur | principalement [veekun.com](https://veekun.com/dex/downloads) |

### Licence et droits

La licence CC0 a été choisie par la personne qui a publié le dataset sur Kaggle. Les créatures et leurs
illustrations restent toutefois la propriété de Nintendo / Creatures Inc. / GAME FREAK inc. ; une licence posée
par un tiers ne peut pas lever ces droits. En conséquence :

- **aucune image du dataset n'est versionnée dans ce dépôt** (`data/` est ignoré par git) : le script les télécharge
  directement depuis Kaggle ;
- le projet est un travail pédagogique, non commercial ;
- seules des images *générées* et de petites planches d'exemples de test (32 × 32) figurent dans `results/` à des
  fins d'analyse.

### Préparation (`sprites_gan/prepare_data.py`)

1. Suppression des fichiers strictement identiques (hash SHA-256), pour éviter qu'un même sprite se retrouve à la
   fois en train et en test.
2. **Séparation train / test (90 % / 10 %, graine 42) sur les noms de fichiers, avant toute transformation.** La liste
   est enregistrée dans `data/processed/split.json`.
3. Composition sur fond blanc (la transparence est perdue), redimensionnement en 32 × 32 (filtre Lanczos).
4. Sauvegarde en `uint8` dans `train.npy` / `test.npy` ; normalisation en [-1, 1] au chargement (sortie `tanh`).

Augmentation pendant l'entraînement : symétrie horizontale aléatoire (p = 0,5), désactivable.

## 3. Modèle

DCGAN pour images 32 × 32 (`sprites_gan/model.py`) :

| Générateur | Discriminateur |
|---|---|
| `z` (100) → ConvT 4×4 → 256 × 4 × 4, BN, ReLU | 3 × 32 × 32 → Conv 4×4 s2 → 64 × 16 × 16, LeakyReLU(0,2) |
| ConvT 4×4 s2 → 128 × 8 × 8, BN, ReLU | Conv 4×4 s2 → 128 × 8 × 8, BN, LeakyReLU |
| ConvT 4×4 s2 → 64 × 16 × 16, BN, ReLU | Conv 4×4 s2 → 256 × 4 × 4, BN, LeakyReLU |
| ConvT 4×4 s2 → 3 × 32 × 32, Tanh | Conv 4×4 → 1 logit |
| ≈ 1,07 M paramètres | ≈ 0,66 M paramètres |

- **Perte :** entropie croisée binaire (`BCEWithLogitsLoss`). Le discriminateur maximise
  `log D(x) + log(1 − D(G(z)))` ; le générateur utilise la version *non saturante* `max log D(G(z))`, qui donne de
  meilleurs gradients en début d'entraînement.
- **Lissage unilatéral des étiquettes :** cible 0,9 pour les vraies images, afin de limiter la sur-confiance du
  discriminateur sur un petit dataset.
- **Optimisation :** Adam, lr = 2e-4, β = (0,5 ; 0,999), batch 64, 500 époques, initialisation N(0 ; 0,02).
- Tous les hyperparamètres sont dans `configs/*.yaml` ; une clé inconnue fait échouer le chargement.

### Réglages comparés

| Config | Changement par rapport à `baseline` | Question étudiée |
|---|---|---|
| `baseline` | — | Référence |
| `latent_16` | dimension latente 16 au lieu de 100 | Un espace latent plus petit réduit-il la diversité ? |
| `no_flip` | pas de symétrie horizontale | L'augmentation limite-t-elle le sur-apprentissage du discriminateur et la copie ? |
| `diffaugment` | DiffAugment (couleur, translation, cutout) sur toutes les entrées du discriminateur | Empêcher le discriminateur de mémoriser les 737 sprites améliore-t-il les échantillons ? |

**DiffAugment** (Zhao et al., 2020, `sprites_gan/diff_augment.py`) applique les *mêmes* transformations aléatoires
aux images réelles et générées à chaque passage dans le discriminateur, y compris lors de la mise à jour du
générateur. Les opérations étant différentiables, le gradient remonte jusqu'au générateur. Augmenter seulement les
vraies images apprendrait au générateur à produire des images « augmentées » (décalées, découpées) ; augmenter les
deux empêche surtout le discriminateur de reconnaître les images d'entraînement par cœur.

## 4. Installation

Python 3.10 ou plus récent. Avec un GPU NVIDIA, installer d'abord la version CUDA de PyTorch en suivant
[pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/).

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate   |   Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
```

Le dataset est public : `kagglehub` le télécharge sans compte. Si Kaggle demande une authentification, créer un jeton
API sur kaggle.com (Settings → API) et le placer dans `~/.kaggle/kaggle.json`. Alternative : télécharger le zip à la
main, le décompresser, puis passer `--raw-dir <dossier>`.

## 5. Exécution

Toutes les commandes se lancent depuis la racine du dépôt.

```bash
# 1. Télécharger, séparer et redimensionner les données
python -m sprites_gan.prepare_data --download

# 2. Entraîner les trois réglages (runs/<nom>/)
python -m sprites_gan.train --config configs/baseline.yaml
python -m sprites_gan.train --config configs/latent_16.yaml
python -m sprites_gan.train --config configs/no_flip.yaml
python -m sprites_gan.train --config configs/diffaugment.yaml

# 3. Évaluer chaque run (results/<nom>/) puis les comparer (results/comparison.md)
python -m sprites_gan.evaluate --run runs/baseline
python -m sprites_gan.evaluate --run runs/latent_16
python -m sprites_gan.evaluate --run runs/no_flip
python -m sprites_gan.evaluate --run runs/diffaugment
python -m sprites_gan.compare results/baseline results/latent_16 results/no_flip results/diffaugment

# 4. Générer de nouveaux sprites (outputs/)
python -m sprites_gan.generate --checkpoint results/baseline/generator.pt --num 64 --seed 123 --save-individual
python -m sprites_gan.generate --checkpoint results/baseline/generator.pt --interpolate 6 --seed 123
```

Démo interactive : `jupyter notebook notebooks/demo.ipynb` (utilise les poids de `results/`, sans dataset ni GPU).

Test rapide de la chaîne complète : ajouter `--epochs 2` à la commande d'entraînement.

### Reproductibilité

- Graines fixées (`seed` dans la config) pour Python, NumPy et PyTorch ; noyaux cuDNN déterministes
  (`deterministic: true`). Les résultats sont reproductibles sur une même machine ; ils peuvent légèrement différer
  d'un GPU ou d'une version de PyTorch à l'autre.
- Chaque run enregistre sa configuration (`config.yaml`), le journal des pertes par itération (`training_log.csv`),
  les courbes (`loss_curves.png`), la machine et la durée (`run_info.json`).
- L'évaluation utilise toujours les mêmes vecteurs latents (graine 2027), différents du bruit d'entraînement.

## 6. Évaluation

La qualité visuelle seule ne prouve pas la nouveauté : un GAN qui recopie le dataset produit de « belles » images.
`sprites_gan/evaluate.py` génère 1 000 sprites et calcule, en RMSE par pixel sur des valeurs dans [0, 1] :

1. **Distance au plus proche voisin d'entraînement** (sprites miroirs inclus, car le modèle a pu les voir). Elle est
   comparée à la même distance pour les **sprites de test**, jamais vus : c'est l'écart attendu pour un « nouveau
   Pokémon ». Une distribution générée nettement plus proche que celle du test signale de la mémorisation.
2. **Taux de copies suspectes :** part des sprites générés plus proches de l'entraînement que 95 % des sprites de test
   (seuil = 5ᵉ centile des distances test → train).
3. **Diversité :** distance moyenne entre paires d'images générées, comparée à celle des sprites réels. Une valeur
   bien plus faible indique un effondrement de modes.

Figures produites : 64 échantillons **non sélectionnés** (`samples_unselected.png`), plus proches voisins
(`nearest_neighbours.png`), histogramme des distances, courbes de pertes et progression au fil des époques.

**Limites de ces mesures.** La distance pixel à pixel est sensible au décalage et aux couleurs : deux sprites
identiques décalés de deux pixels paraissent éloignés, deux silhouettes différentes sur un même fond blanc paraissent
proches. Elle ne mesure ni la plausibilité ni le « style Pokémon ». Une mesure perceptuelle (FID, LPIPS) reposerait sur
un réseau pré-entraîné sur des photos (ImageNet), peu adapté à des sprites 32 × 32, et serait très bruitée avec
seulement ~80 images de test.

## 7. Résultats — **À COMPLÉTER**

<!-- Insérer ici results/comparison.md, results/loss_comparison.png et, pour chaque run,
     samples_unselected.png, nearest_neighbours.png et loss_curves.png, puis les commenter. -->

## 8. Analyse critique, limites et pistes — **À COMPLÉTER**

<!-- À rédiger à partir des résultats observés. Points à discuter :
     - stabilité de l'entraînement (oscillations, D(x) proche de 1 => discriminateur dominant) ;
     - mode collapse éventuel et effet de la dimension latente ;
     - effet de la symétrie horizontale sur la copie et la diversité ;
     - perte d'information au passage 256 -> 32 px et fond blanc ;
     - échecs observés (formes informes, couleurs moyennées).
     Pistes : DiffAugment, spectral normalization, WGAN-GP, GAN conditionnel par type,
     palette de couleurs quantifiée pour un vrai rendu pixel art. -->

## 9. Structure du dépôt

```
configs/        hyperparamètres et graines des quatre réglages
sprites_gan/    code : préparation, modèle, entraînement, génération, évaluation
notebooks/      demo.ipynb, démonstration interactive
results/        poids du générateur, figures et mesures de chaque run
```

## 10. Contributions et outils utilisés

- **Clément :** choix du sujet et du dataset, entraînements, analyse des résultats, rédaction. **À COMPLÉTER**
- **Assistant IA :** le code initial et la structure de ce README ont été rédigés avec l'aide de Claude (Anthropic),
  puis relus et validés par l'auteur.
- Références : S. Zhao et al., *Differentiable Augmentation for Data-Efficient GAN Training*, NeurIPS 2020 ;
  A. Radford, L. Metz, S. Chintala, *Unsupervised Representation Learning with Deep Convolutional
  Generative Adversarial Networks*, ICLR 2016 ; I. Goodfellow et al., *Generative Adversarial Nets*, NeurIPS 2014 ;
  tutoriel DCGAN de PyTorch.

## Licence du code

Le code est sous licence MIT (voir `LICENSE`). Cette licence ne couvre pas les données d'entraînement.
