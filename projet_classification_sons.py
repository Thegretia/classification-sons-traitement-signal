import os
import numpy as np
import scipy.io.wavfile as wav
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix

# ==============================================================================
# ÉTAPE 1 : GÉNÉRATION DU DATASET AUDIO (.wav)
# ==============================================================================
def generer_dataset(output_dir="audio_dataset", fe=44100, duree=1.5):
    """Génère 20 fichiers WAV synthétiques (5 par classe)."""
    os.makedirs(output_dir, exist_ok=True)
    classes = ['sifflement', 'applaudissement', 'voix', 'claquement']
    t = np.linspace(0, duree, int(fe * duree), endpoint=False)
    
    print("Génération du jeu de données audio...")
    for c in classes:
        for i in range(1, 6):
            if c == 'sifflement':
                freq = 1800 + i * 100
                signal = 0.5 * np.sin(2 * np.pi * freq * t) + 0.02 * np.random.randn(len(t))
            elif c == 'applaudissement':
                enveloppe = np.sum([np.exp(-((t - pos)**2)/(2*0.02**2)) for pos in np.linspace(0.1, 1.3, 10)], axis=0)
                signal = 0.4 * np.random.randn(len(t)) * enveloppe
            elif c == 'voix':
                f0 = 120 + i * 20
                signal = (0.4 * np.sin(2 * np.pi * f0 * t) + 
                          0.3 * np.sin(2 * np.pi * 2 * f0 * t) + 
                          0.2 * np.sin(2 * np.pi * 3 * f0 * t) + 
                          0.02 * np.random.randn(len(t)))
            elif c == 'claquement':
                decay = np.exp(-t / 0.01)
                signal = 0.8 * (2 * np.random.rand(len(t)) - 1) * decay
                
            signal_norm = np.int16(signal / np.max(np.abs(signal)) * 32767)
            filename = os.path.join(output_dir, f"{c}_{i:02d}.wav")
            wav.write(filename, fe, signal_norm)
            
    print(f"-> 20 fichiers WAV sauvegardés dans '{output_dir}/'\n")

# ==============================================================================
# ÉTAPE 2 : FONCTIONS D'EXTRACTION DE CARACTÉRISTIQUES (FEATURES)
# ==============================================================================
def calculer_rms(signal):
    """Calcul de la valeur efficace (puissance)."""
    return np.sqrt(np.mean(signal**2))

def calculer_zcr(signal, fe):
    """Calcul du Taux de Passage par Zéro (Zero Crossing Rate)."""
    zero_crossings = np.where(np.diff(np.signbit(signal)))[0]
    duree = len(signal) / fe
    return len(zero_crossings) / duree

def calculer_features_spectrales(signal, fe):
    """Calcul de la TFD (FFT), fréquence dominante et centroïde spectral."""
    N = len(signal)
    fft_vals = np.fft.rfft(signal)
    spectre = np.abs(fft_vals)
    freqs = np.fft.rfftfreq(N, 1/fe)
    
    idx_max = np.argmax(spectre)
    freq_dominante = freqs[idx_max]
    
    somme_spectre = np.sum(spectre)
    centroide = np.sum(freqs * spectre) / somme_spectre if somme_spectre != 0 else 0
    
    return freq_dominante, centroide, freqs, spectre

# ==============================================================================
# ÉTAPE 3 : VISUALISATION TEMPORELLE ET FRÉQUENTIELLE
# ==============================================================================
def afficher_analyses(dataset_dir="audio_dataset"):
    """Affiche la forme d'onde t et le spectre FFT pour un exemple de chaque classe."""
    classes = ['sifflement', 'applaudissement', 'voix', 'claquement']
    fig, axes = plt.subplots(4, 2, figsize=(12, 10))
    fig.suptitle("Analyse Temporelle s(t) et Fréquentielle |S(f)| par Classe", fontsize=14, fontweight='bold')
    
    for idx, c in enumerate(classes):
        filepath = os.path.join(dataset_dir, f"{c}_01.wav")
        fe, signal = wav.read(filepath)
        signal = signal / 32768.0
        t = np.linspace(0, len(signal)/fe, len(signal))
        
        freq_dom, centroide, freqs, spectre = calculer_features_spectrales(signal, fe)
        
        axes[idx, 0].plot(t, signal, color='navy', alpha=0.8)
        axes[idx, 0].set_title(f"Classe : {c.capitalize()} - Signal Temporel s(t)")
        axes[idx, 0].set_xlabel("Temps (s)")
        axes[idx, 0].set_ylabel("Amplitude")
        axes[idx, 0].grid(True, linestyle='--', alpha=0.5)
        
        axes[idx, 1].plot(freqs, spectre, color='crimson', alpha=0.8)
        axes[idx, 1].axvline(centroide, color='black', linestyle=':', label=f'Centroïde: {int(centroide)} Hz')
        axes[idx, 1].set_title(f"Spectre FFT |S(f)| (Pic = {int(freq_dom)} Hz)")
        axes[idx, 1].set_xlabel("Fréquence (Hz)")
        axes[idx, 1].set_ylabel("Magnitude")
        axes[idx, 1].set_xlim(0, 8000)
        axes[idx, 1].legend()
        axes[idx, 1].grid(True, linestyle='--', alpha=0.5)
        
    plt.tight_layout()
    plt.savefig("analyse_signal_et_spectre.png")
    print("Graphique d'analyse sauvegardé sous 'analyse_signal_et_spectre.png'.")
    plt.show()

# ==============================================================================
# ÉTAPE 4 : EXTRACTION ET CLASSIFICATION (k-NN)
# ==============================================================================
def executer_classification(dataset_dir="audio_dataset"):
    files = [f for f in os.listdir(dataset_dir) if f.endswith('.wav')]
    data = []
    
    for f in sorted(files):
        label = f.split('_')[0]
        fe, signal = wav.read(os.path.join(dataset_dir, f))
        signal = signal / 32768.0
        
        rms = calculer_rms(signal)
        zcr = calculer_zcr(signal, fe)
        f_dom, centroide, _, _ = calculer_features_spectrales(signal, fe)
        
        data.append({
            'Fichier': f,
            'Classe': label,
            'RMS': rms,
            'ZCR': zcr,
            'Freq_Dominante': f_dom,
            'Centroide': centroide
        })
        
    df = pd.DataFrame(data)
    print("=== MATRICE DES DESCRIPTEURS (FEATURES) ===")
    print(df.to_string(index=False))
    print("\n" + "="*50 + "\n")
    
    X = df[['RMS', 'ZCR', 'Freq_Dominante', 'Centroide']]
    y = df['Classe']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    model = KNeighborsClassifier(n_neighbors=1)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    print("=== RÉSULTATS DU CLASSIFICATEUR k-NN ===")
    print("Matrice de Confusion :")
    print(confusion_matrix(y_test, y_pred))
    print("\nRapport de Classification :")
    print(classification_report(y_test, y_pred))

# ==============================================================================
# EXECUTION DU PROGRAMME
# ==============================================================================
if __name__ == "__main__":
    generer_dataset()
    afficher_analyses()
    executer_classification()
