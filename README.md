# Classification de l'alignement de connecteurs industriels

## Présentation du projet

Ce projet de Computer Vision vise à classifier des images de connecteurs industriels afin de déterminer si les connecteurs sont correctement alignés ou non alignés.

L'objectif est d'explorer l'utilisation du Deep Learning et de la classification d'images pour automatiser l'inspection visuelle de l'alignement de connecteurs dans un contexte industriel.

## Problématique

Dans un environnement industriel, le contrôle de l'alignement des connecteurs constitue une étape importante dans le contrôle qualité des assemblages.

Ce projet explore la mise en place d'un modèle de Deep Learning capable de distinguer deux catégories à partir d'images :

- **Aligned :** connecteur correctement aligné.
- **Not Aligned :** connecteur non correctement aligné.

## Architecture du modèle

Le modèle utilisé est **EfficientNet-B2**, initialisé à partir de poids pré-entraînés, dans une approche de Transfer Learning.

Une couche de classification personnalisée a été ajoutée afin d'adapter le modèle à une tâche de classification binaire.

- **Architecture :** EfficientNet-B2
- **Framework :** PyTorch
- **Poids pré-entraînés :** utilisés
- **Couche de sortie :** couche Linear personnalisée avec une sortie
- **Fonction de perte :** BCEWithLogitsLoss

## Dataset

Le dataset est organisé en deux classes :

- `aligned`
- `not_aligned`

Les données sont réparties en trois ensembles :

- Train
- Validation
- Test

Une classe personnalisée `InspectionDataset`, basée sur `torch.utils.data.Dataset`, a été implémentée pour le chargement et le traitement des images.

## Prétraitement et augmentation des images

Les images sont redimensionnées à **224 × 224 pixels** et normalisées avant d'être transmises au modèle.

Les techniques d'augmentation appliquées aux données d'entraînement comprennent :

- Horizontal Flip
- Vertical Flip

Le pipeline de prétraitement et d'augmentation est implémenté à l'aide de la bibliothèque Albumentations.

## Configuration de l'entraînement

| Paramètre | Valeur |
|---|---|
| Modèle | EfficientNet-B2 |
| Taille du batch | 32 |
| Learning rate | 0.0001 |
| Nombre d'epochs prévu | 60 |
| Optimiseur | Adam |
| Fonction de perte | BCEWithLogitsLoss |
| Taille des images | 224 × 224 |
| Mixed Precision | CUDA AMP |

## Résultats de validation

Les accuracies suivantes ont été observées au cours du processus d'entraînement :

| Évaluation | Accuracy de validation |
|---|---:|
| Évaluation initiale | 58,82 % |
| Progression de l'entraînement | 72,06 % |
| Progression de l'entraînement | 77,94 % |
| Dernière mesure rapportée | 94,12 % |

La dernière accuracy de validation visible dans le notebook partagé est de **94,12 %**.

Ces valeurs correspondent aux évaluations effectuées sur l'ensemble de validation au cours de l'entraînement et ne représentent pas une performance finale confirmée sur l'ensemble de test.

## Technologies utilisées

- Python
- PyTorch
- EfficientNet
- timm
- Albumentations
- NumPy
- Pandas
- Matplotlib
- Jupyter Notebook

## Structure du projet

```text
project_stage/
├── CODE_AI.ipynb
└── dataset/
```

## Notebook

Le notebook contient le pipeline de chargement des données, le prétraitement des images, la définition du modèle, le processus d'entraînement ainsi que l'évaluation de l'accuracy sur l'ensemble de validation.
