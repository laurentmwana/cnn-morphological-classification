# Comparaison: CNN vs Méthodes Morphologiques pour la Classification d'Images

## 📋 Description du Projet

Ce projet implémente une comparaison entre deux approches de classification d'images:

1. **Méthode morphologique classique** utilisant des opérations de morphologie mathématique et un classificateur SVM
2. **Réseau de Neurones Convolutionnels (CNN)** utilisant l'apprentissage profond

Le projet s'inscrit dans le cadre du cours de Traitement d'Images (Master 1 IA et Big Data), sujet 19.

## 🎯 Objectifs

- Comprendre les principes des méthodes morphologiques
- Implémenter un système de classification basé sur des caractéristiques morphologiques
- Comparer avec une approche moderne par CNN
- Analyser les avantages et limitations de chaque méthode

## 📁 Structure du Projet

```

projet_classification/
│
├── main.py # Script principal
├── dataset/ # Dossier des images (optionnel)
│ ├── class0/
│ └── class1/
│
├── images/ # Images individuelles (optionnel)
│ ├── image1.png
│ └── image2.png
│
├── requirements.txt # Dépendances
├── README.md # Documentation
└── comparison_results.png # Graphiques générés

```

## 🔧 Installation

### 1. Prérequis

- Python 3.8+
- pip (gestionnaire de paquets Python)

### 2. Installation des dépendances

```bash
pip install -r requirements.txt
```

**requirements.txt:**

```
opencv-python>=4.5.0
numpy>=1.19.0
scikit-learn>=0.24.0
scikit-image>=0.18.0
matplotlib>=3.3.0
tensorflow>=2.5.0
```

### 3. Téléchargement des données

- Placez vos images dans le dossier `dataset/` organisées par classe
- Ou placez des images individuelles dans le dossier `images/`

## 🚀 Utilisation

### Exécution du script

```bash
python main.py
```

### Configuration

1. **Pour la méthode morphologique:**

   - Modifiez la liste `sample_images` dans la fonction `main()`
   - Ajustez les labels dans `y_morph.append(i % 2)`

2. **Pour le CNN:**
   - Organisez vos images dans `dataset/class0/` et `dataset/class1/`
   - Ou modifiez la variable `dataset_dir` pour pointer vers votre dossier

## 📊 Étapes du Processus

### A. Méthode Morphologique

#### 1. **Prétraitement des Images**

- Chargement en niveaux de gris
- Redimensionnement à 64x64 pixels
- Normalisation des intensités

#### 2. **Opérations Morphologiques**

- **Seuillage adaptatif**: Conversion en image binaire
- **Ouverture**: Érosion suivie de dilatation (élimine le bruit)
- **Fermeture**: Dilatation suivie d'érosion (remplit les trous)
- **Gradient**: Différence entre dilatation et érosion (contours)
- **Top-Hat**: Différence entre l'image originale et son ouverture

#### 3. **Extraction des Caractéristiques**

- **Moments de Hu**: 7 invariants de rotation, translation et échelle
- **Moments centraux**: μ₂₀ et μ₀₂
- **Caractéristiques géométriques**:
  - Surface de l'objet
  - Périmètre
  - Compacité (rapport périmètre²/surface)

#### 4. **Classification**

- **Algorithme**: SVM (Support Vector Machine) avec noyau RBF
- **Validation**: Division 70/30 avec stratification
- **Métrique**: Précision, rappel, F1-score

### B. Réseau de Neurones Convolutionnel

#### 1. **Architecture du CNN**

```
Couches:
1. Conv2D (32 filtres, 3x3) + ReLU
2. MaxPooling (2x2)
3. Conv2D (64 filtres, 3x3) + ReLU
4. MaxPooling (2x2)
5. Conv2D (64 filtres, 3x3) + ReLU
6. Flatten
7. Dense (64 neurones) + ReLU + Dropout(0.5)
8. Dense (N classes) + Softmax
```

#### 2. **Augmentation des Données**

- Rotation (±10°)
- Translation horizontale/verticale (10%)
- Zoom (10%)
- Normalisation (0-1)

#### 3. **Entraînement**

- **Optimiseur**: Adam
- **Fonction de coût**: Entropie croisée catégorielle
- **Batch size**: 32
- **Époques**: 10

## 📈 Résultats et Analyse

### Métriques de Performance

- **Précision**: Pourcentage de bonnes classifications
- **Rapport détaillé**: Précision, rappel, F1-score par classe
- **Courbes d'apprentissage**: Suivi de l'évolution de la précision

### Visualisation

Le script génère automatiquement:

1. **Courbe d'apprentissage du CNN**: Évolution de la précision
2. **Comparaison des méthodes**: Diagramme en barres des précisions

## 🎓 Concepts Clés Expliqués

### 1. Morphologie Mathématique

- **Élément structurant**: Forme utilisée pour analyser l'image
- **Érosion**: Réduit les objets, élimine les petits éléments
- **Dilatation**: Agrandit les objets, remplit les trous
- **Ouverture/Fermeture**: Combinaisons pour le nettoyage d'images

### 2. Moments de Hu

7 invariants calculés à partir des moments d'ordre supérieur:

```
I₁ = η₂₀ + η₀₂
I₂ = (η₂₀ - η₀₂)² + 4η₁₁²
...
```

où η sont les moments centrés normalisés.

### 3. Support Vector Machine (SVM)

- Recherche de l'hyperplan optimal séparant les classes
- Noyau RBF pour la séparation non-linéaire
- Maximisation de la marge entre les classes

### 4. CNN et Apprentissage Profond

- **Convolution**: Extraction de motifs locaux
- **Pooling**: Réduction de dimension, invariance translationnelle
- **Apprentissage hiérarchique**: Des motifs simples aux complexes

## 🔍 Comparaison Détailée

| Critère                  | Méthode Morphologique    | CNN                             |
| ------------------------ | ------------------------ | ------------------------------- |
| **Complexité**           | Faible                   | Élevée                          |
| **Besoins en données**   | Faibles                  | Importants                      |
| **Interprétabilité**     | Élevée                   | Faible                          |
| **Temps d'entraînement** | Rapide                   | Lent                            |
| **Performance**          | Bonne sur tâches simples | Excellente sur tâches complexes |
| **Ressources**           | Faibles                  | GPU recommandé                  |

## 💡 Applications Pratiques

### Méthode Morphologique Recommandée pour:

- Images médicales (cellules, tissus)
- Images industrielles (contrôle qualité)
- Images avec peu d'échantillons
- Systèmes embarqués

### CNN Recommandé pour:

- Reconnaissance d'objets complexes
- Grandes bases de données
- Applications grand public
- Images naturelles

## 🛠️ Personnalisation

### Pour adapter à votre problème:

1. **Modifier les caractéristiques** dans `extract_morphological_features()`
2. **Changer l'architecture CNN** dans `create_cnn_model()`
3. **Ajuster les paramètres SVM**: C, gamma, noyau
4. **Modifier l'augmentation des données** selon vos besoins

## 📚 Références

1. Gonzalez & Woods, "Digital Image Processing"
2. Serra, "Image Analysis and Mathematical Morphology"
3. Goodfellow et al., "Deep Learning"
4. Scikit-image Documentation
5. TensorFlow Tutorials

## 👥 Auteurs

- Projet réalisé dans le cadre du Master 1 IA et Big Data
- Encadré par Prof. Felicien MASAKUNA
- Traitement d'Images - Sujet 19

## 📝 Licence

Ce projet est fourni à des fins éducatives dans le cadre du cours de Traitement d'Images.

---

_Note: Ce code est une démonstration. Pour des applications réelles, des ajustements supplémentaires peuvent être nécessaires selon la nature spécifique des images à traiter._

```

## 📦 Fichiers supplémentaires à créer

**requirements.txt:**
```

opencv-python==4.8.1
numpy==1.24.3
scikit-learn==1.3.0
scikit-image==0.21.0
matplotlib==3.7.2
tensorflow==2.13.0

````

**structure des dossiers (optionnelle):**
```bash
mkdir -p dataset/class0 dataset/class1 images
````
