# Reconnaissance et Classification Automatique de Signaux Sonores

> **Projet 3 — Introduction au Traitement du Signal**  
> **École Nationale Supérieure Polytechnique de Douala (ENSPD)**  
> *Génie Informatique et Télécommunication / Sciences des Données et Intelligence Artificielle*

---

## Présentation du projet

Ce dépôt contient l'implémentation Python, le rapport technique LaTeX et la présentation de soutenance Beamer d'une chaîne complète de traitement numérique du signal audio :

1. **Numérisation & Normalisation :** fichiers `.wav` PCM 16 bits mono ($f_e = 44\,100\text{ Hz}$, durée $T = 1{,}5\text{ s}$, $N = 66\,150$ échantillons, $\Delta f = 0{,}667\text{ Hz}$), conformes au critère de Shannon-Nyquist ($f_{\text{Nyquist}} = 22\,050\text{ Hz} > 20\text{ kHz}$).
2. **Analyse Temporelle & Fréquentielle :** tracé conjoint de la forme d'onde $s(t)$ et du spectre d'amplitude $|S(f)|$ via Transformée de Fourier Rapide (`np.fft.rfft`).
3. **Extraction de Descripteurs (réduction $66\,150 \rightarrow 4$ scalaires) :**
   - **RMS** (*Root Mean Square*) : énergie/puissance moyenne du signal.
   - **ZCR** (*Zero Crossing Rate*) : taux de passage par zéro (passages/s).
   - **Fréquence dominante ($f_{\text{dom}}$)** : fréquence du pic maximal du spectre.
   - **Centroïde spectral ($C$)** : centre de gravité énergétique du spectre.
4. **Classification Supervisée :** algorithme des $k$-plus proches voisins ($k$-NN, $k = 1$, distance euclidienne) sur un partitionnement stratifié **80 % apprentissage** (16 sons) / **20 % test** (4 sons).

---

## Structure du dépôt

```text
├── projet_classification_sons.py   # Script complet (génération dataset, FFT, tracés, k-NN)
├── audio_dataset/                  # 20 fichiers .wav synthétiques (5 par classe)
├── images/
│   └── image1.png                  # Figure d'analyse temporelle et spectrale intégrée aux documents
├── analyse_signal_et_spectre.png   # Planche graphique générée par le script Python
├── main.tex                        # Source LaTeX du rapport technique complet
├── main.pdf                        # Rapport technique compilé
├── presentation.tex                # Source LaTeX Beamer (format 16:9, 8 diapositives)
├── presentation.pdf                # Présentation de soutenance compilée
└── .gitignore
```

---

## Classes sonores & Résultats

Le jeu de données couvre **4 classes acoustiques** contrastées (5 enregistrements chacune) :

| Classe | RMS | ZCR (pass./s) | Fréq. Dom. (Hz) | Centroïde (Hz) |
| :--- | :---: | :---: | :---: | :---: |
| **Sifflement** | `0,3464` | `3 789 – 4 585` | `1 876 – 2 276` | `1 906 – 2 306` |
| **Applaudissements** | `0,035 – 0,057` | `1 279 – 2 265` | `24 – 313` | `5 333 – 5 436` |
| **Voix / Parole** | `0,197 – 0,236` | `1 143 – 1 699` | `630 – 760` | `678 – 704` |
| **Claquement** | `0,024 – 0,034` | `100 – 200` | `2 493 – 2 502` | `3 089 – 3 090` |

- **Matrice de confusion sur le jeu de test (4/4) :** parfaitement diagonale.
- **Exactitude globale (Accuracy) :** **100 %** (Précision = `1,00`, Rappel = `1,00`, Score F1 = `1,00`).

---

## Exécution du script Python

### Prérequis

```bash
pip install numpy scipy matplotlib pandas scikit-learn
```

### Lancement

```bash
python projet_classification_sons.py
```

Le script génère le dossier `audio_dataset/`, sauvegarde la figure `analyse_signal_et_spectre.png`, affiche la matrice des descripteurs et imprime la matrice de confusion ainsi que le rapport de classification.

---

## Équipe & Encadrement

- **Auteurs :** DONGTSAGUE MIGUEL, MBONJO ETIA, TEUDA MPOUPE
- **Encadrant :** M. MPOH LOBE
- **Année Académique :** 2026/2027
