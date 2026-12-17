# Nouveaux sprites Pokémon avec un DCGAN

Projet final du module **IA générative** (ESEO, 2026–2027), sujet 03 « GAN ou VAE — nouveaux sprites ».

**Auteur :** Clément (travail individuel)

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
python -m sprites_gan.generate --checkpoint results/diffaugment/generator.pt --num 64 --seed 123 --save-individual
python -m sprites_gan.generate --checkpoint results/diffaugment/generator.pt --interpolate 6 --seed 123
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

## 7. Résultats

Entraînement sur une NVIDIA GeForce RTX 4060 Laptop GPU (PyTorch 2.11, CUDA 12.8, Windows 11) :
737 sprites d'entraînement, 82 de test, 500 époques (5 500 itérations), environ 2 minutes par run.

### Tableau comparatif

Mesures sur 1 000 sprites générés (graine d'évaluation 2027). Distances en RMSE par pixel, valeurs dans [0, 1].

| Run | Latent | Flip | DiffAugment | Temps (min) | Distance au plus proche voisin, médiane (générés / test) | Copies suspectes | Diversité (générés / test) | D(x) / D(G(z)) à l'époque 500 |
|---|---|---|---|---|---|---|---|---|
| baseline | 100 | oui | non | 1,85 | 0,202 / 0,195 | 5,9 % | 0,281 / 0,286 | 0,88 / 0,03 |
| latent_16 | 16 | oui | non | 1,79 | 0,199 / 0,195 | 8,0 % | 0,290 / 0,286 | 0,88 / 0,03 |
| no_flip | 100 | non | non | 1,58 | 0,197 / 0,195 | 4,1 % | 0,241 / 0,286 | 0,89 / 0,01 |
| **diffaugment** | 100 | oui | couleur, translation, cutout | 2,15 | 0,204 / 0,195 | **2,8 %** | 0,284 / 0,286 | **0,52 / 0,39** |

Tableau brut généré par le script : [`results/comparison.md`](results/comparison.md).

### Échantillons (64 premiers, non sélectionnés)

| baseline | diffaugment |
|---|---|
| ![baseline](results/baseline/samples_unselected.png) | ![diffaugment](results/diffaugment/samples_unselected.png) |

| latent_16 | no_flip |
|---|---|
| ![latent_16](results/latent_16/samples_unselected.png) | ![no_flip](results/no_flip/samples_unselected.png) |

Sprites réels du jeu de test, au même format, pour comparaison : [`results/baseline/real_test_sprites.png`](results/baseline/real_test_sprites.png).

### Courbes d'entraînement

![Comparaison des pertes](results/loss_comparison.png)

![Courbes du run diffaugment](results/diffaugment/loss_curves.png)

### Plus proches voisins (run diffaugment)

Chaque ligne : un sprite généré, puis ses trois plus proches voisins dans l'entraînement.

![Plus proches voisins](results/diffaugment/nearest_neighbours.png)

### Interpolation dans l'espace latent (run diffaugment)

Chaque ligne passe linéairement d'un vecteur latent aléatoire à un autre
(`python -m sprites_gan.generate --checkpoint results/diffaugment/generator.pt --interpolate 6 --seed 123`).
Les transitions de forme et de couleur sont progressives, sans saut brusque : le générateur a appris un espace
continu, ce qui va dans le sens de l'absence de mémorisation.

![Interpolation](results/diffaugment/interpolation.png)

La progression au fil des époques est visible dans `results/<run>/training_progress/`.

## 8. Analyse critique, limites et pistes

### Ce que le modèle a appris

Tous les runs ont appris la structure globale d'un sprite : un fond blanc, une silhouette centrée et compacte, et des
zones de couleur. En revanche, **aucun run ne produit de créature réellement lisible** : pas d'yeux, de membres ni de
contours nets, et des textures encore bruitées. Le résultat ressemble davantage à des « taches » au style Pokémon qu'à
de nouveaux Pokémon. Avec 737 images très différentes les unes des autres (un exemplaire par espèce), le modèle dispose
de peu d'exemples pour apprendre des parties récurrentes.

### Nouveauté et diversité

- **Pas de mémorisation.** La distance médiane d'un sprite généré à son plus proche voisin d'entraînement (0,197 à
  0,204) est du même ordre que celle d'un vrai sprite de test, jamais vu (0,195). Le taux de copies suspectes
  (2,8 % à 8 %) est proche des 5 % attendus par construction du seuil. La figure des plus proches voisins le confirme :
  les voisins trouvés n'ont qu'une vague ressemblance de couleur ou de silhouette.
- **Pas d'effondrement de modes**, sauf partiellement pour `no_flip` : la diversité des sprites générés est égale à
  celle des sprites réels (0,28 à 0,29) pour trois runs, mais plus faible sans symétrie (0,241).
- **Nuance importante :** l'absence de copie est ici facile à obtenir, car des images floues sont loin de tout. Ces
  mesures écartent la mémorisation, mais elles ne prouvent pas la qualité.

### Effet des réglages

- **Dimension latente (`latent_16`)** : pas de différence notable avec `baseline`. Seize dimensions suffisent pour
  ce dataset ; la dimension latente n'est pas le facteur limitant.
- **Symétrie horizontale (`no_flip`)** : sans elle, le discriminateur prend le dessus plus tôt : à l'époque 250,
  D(G(z)) vaut déjà 0,04 contre 0,13 pour `baseline`. Les échantillons sont plus bruités, avec un fond gris, et
  moins divers. Doubler artificiellement
  les 737 images aide donc nettement.
- **DiffAugment** : c'est le changement le plus marqué. Sans lui, les trois runs montrent le même symptôme : à la fin,
  le discriminateur reconnaît presque parfaitement les vraies images (D(x) ≈ 0,88, pour une cible maximale de 0,9
  à cause du lissage des étiquettes) et rejette les fausses
  (D(G(z)) ≈ 0,01 à 0,03). La perte du générateur remonte alors, avec des pics d'instabilité. C'est le sur-apprentissage
  typique d'un discriminateur sur peu de données. Avec DiffAugment, l'équilibre s'établit dès l'époque 100 environ et
  reste stable (D(x) ≈ 0,52, D(G(z)) ≈ 0,39, pertes plates). Visuellement, les sprites sont plus lisses, le fond est
  plus propre et chaque créature a une palette plus cohérente, à diversité égale (0,284). C'est le meilleur réglage :
  le notebook de démo l'utilise par défaut.

### Limites

- **Résolution** : passer de 256 à 32 pixels avec un filtre Lanczos produit des images lissées, qui ne sont pas du
  vrai pixel art (pas de palette limitée, contours anti-crénelés). Le modèle apprend donc à imiter des miniatures
  floues.
- **Taille du dataset** : 737 images, une par espèce, c'est très peu pour un GAN entraîné de zéro.
- **Évaluation** : la distance pixel ne mesure pas la qualité perçue. Aucune mesure automatique ne dit « c'est un
  Pokémon crédible » ; le jugement visuel reste nécessaire, et il est subjectif.
- **Une seule graine par réglage** : les écarts faibles (par exemple entre `baseline` et `latent_16`) peuvent venir
  du hasard. Il faudrait répéter chaque run avec plusieurs graines pour conclure.
- **Fond blanc** : la transparence est perdue, et un sprite blanc se confond avec le fond.

### Pistes d'amélioration

- **Spectral normalization** ou **WGAN-GP** pour stabiliser encore l'entraînement.
- **GAN conditionnel par type** (feu, eau, plante…) pour contrôler la génération, à partir d'un fichier de types.
- **Vrai pixel art** : partir de sprites de jeu natifs (par exemple 96 × 96 recadrés) et quantifier les couleurs
  générées sur une palette réduite.
- **Plusieurs graines par réglage** pour mesurer la variance des résultats.
- Un modèle plus récent (diffusion légère) produirait probablement des formes plus nettes, au prix d'un temps
  d'entraînement plus long.

## 9. Structure du dépôt

```
configs/        hyperparamètres et graines des quatre réglages
sprites_gan/    code : préparation, modèle, entraînement, génération, évaluation
notebooks/      demo.ipynb, démonstration interactive
results/        poids du générateur, figures et mesures de chaque run
```

## 10. Contributions et outils utilisés

- **Clément (auteur, travail individuel) :** choix du sujet 03, du dataset et du modèle (DCGAN plutôt que VAE) ;
  choix des réglages à comparer, dont l'ajout de DiffAugment après observation du sur-apprentissage du discriminateur ;
  exécution de toute la chaîne sur sa machine (préparation des données, quatre entraînements, évaluation,
  comparaison) et publication des résultats ; relecture et validation du rendu.
- **Assistant IA (Claude, Anthropic) :** écriture du code (`sprites_gan/`), du notebook de démonstration et du
  README, y compris une première rédaction des sections Résultats et Analyse à partir des résultats produits par
  l'auteur. Le code a été testé par l'assistant sur des données factices, puis exécuté sur le vrai dataset par l'auteur.
- Références : S. Zhao et al., *Differentiable Augmentation for Data-Efficient GAN Training*, NeurIPS 2020 ;
  A. Radford, L. Metz, S. Chintala, *Unsupervised Representation Learning with Deep Convolutional
  Generative Adversarial Networks*, ICLR 2016 ; I. Goodfellow et al., *Generative Adversarial Nets*, NeurIPS 2014 ;
  tutoriel DCGAN de PyTorch.

## Licence du code

Le code est sous licence MIT (voir `LICENSE`). Cette licence ne couvre pas les données d'entraînement.
