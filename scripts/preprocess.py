import librosa
import numpy as np
import os   

def extract_enhanced_features(file_path, sr=22050, duration=3):
    try:
        y, sr = librosa.load(file_path, sr=sr, duration=duration, offset=0.5)
        y_trimmed, _ = librosa.effects.trim(y, top_db=20)

        features = []

        # MFCC
        mfcc = librosa.feature.mfcc(y=y_trimmed, sr=sr, n_mfcc=13)
        features.extend([np.mean(mfcc, axis=1), np.std(mfcc, axis=1), np.max(mfcc, axis=1), np.min(mfcc, axis=1)])

        # Delta MFCC
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
        features.extend([np.mean(delta, axis=1), np.mean(delta2, axis=1)])

        # Chroma
        chroma = librosa.feature.chroma_stft(y=y_trimmed, sr=sr)
        features.extend([np.mean(chroma, axis=1), np.std(chroma, axis=1)])

        # Mel
        mel = librosa.feature.melspectrogram(y=y_trimmed, sr=sr, n_mels=128)
        mel_log = librosa.power_to_db(mel)
        features.extend([np.mean(mel_log, axis=1), np.std(mel_log, axis=1)])

        # Spectral features
        spectral_centroids = librosa.feature.spectral_centroid(y=y_trimmed, sr=sr)
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y_trimmed, sr=sr)
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y_trimmed, sr=sr)
        zero_crossing_rate = librosa.feature.zero_crossing_rate(y_trimmed)
        features.extend([
            np.mean(spectral_centroids), np.std(spectral_centroids),
            np.mean(spectral_rolloff), np.std(spectral_rolloff),
            np.mean(spectral_bandwidth), np.std(spectral_bandwidth),
            np.mean(zero_crossing_rate), np.std(zero_crossing_rate)
        ])

        # HPS + Tempo
        y_harmonic, y_percussive = librosa.effects.hpss(y_trimmed)
        features.extend([
            np.mean(y_harmonic), np.std(y_harmonic),
            np.mean(y_percussive), np.std(y_percussive)
        ])
        tempo, _ = librosa.beat.beat_track(y=y_trimmed, sr=sr)
        features.append(tempo)

        # Spectral contrast + Tonnetz
        contrast = librosa.feature.spectral_contrast(y=y_trimmed, sr=sr)
        tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(y_trimmed), sr=sr)
        features.extend([np.mean(contrast, axis=1), np.std(contrast, axis=1)])
        features.extend([np.mean(tonnetz, axis=1), np.std(tonnetz, axis=1)])

        return np.hstack([np.array(f).flatten() for f in features])
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None