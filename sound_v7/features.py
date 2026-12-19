
import numpy as np



def describe(log_mel):
    """Summarize frequency patterns within the audible portion of one clip."""
    peak = log_mel.max(axis=0)
    active = log_mel[:, peak >= peak.max() - 30]
    spectrum = np.percentile(active, [25, 50, 90], axis=1)
    change = np.abs(np.diff(active, axis=1, prepend=active[:, :1]))
    spectral_contrast = active[1:-1] - (active[:-2] + active[2:]) / 2
    return np.concatenate([
        spectrum.ravel(), active.std(axis=1), change.mean(axis=1),
        np.percentile(spectral_contrast, 80, axis=1),
        np.percentile(peak, [10, 50, 90]),
    ])


from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = ['dog', 'car_horn', 'rain', 'other']
DISPLAY = ['Dog bark', 'Car horn', 'Rain', 'Other / Unknown']


def extract(source):
    import librosa, soundfile as sf
    with sf.SoundFile(source) as f:
        sr = f.samplerate
        y = f.read(sr*5, dtype='float32', always_2d=True).mean(axis=1)
    if not y.size or not np.isfinite(y).all():
        raise ValueError('Invalid recording')
    if np.max(np.abs(y)) < 1e-6:
        return None
    y = librosa.resample(y, orig_sr=sr, target_sr=22050)
    y = librosa.util.fix_length(y, size=110250)
    power = librosa.feature.melspectrogram(y=y, sr=22050, n_fft=1024,
                                            hop_length=256, n_mels=64)
    m = librosa.power_to_db(power, ref=np.max)
    mf = librosa.feature.mfcc(S=m, n_mfcc=20)
    delta = librosa.feature.delta(mf)
    env = m.max(axis=0)
    rhythm = [np.std(env[k:] - env[:-k]) for k in (1, 4, 12, 30, 60)]
    return np.r_[describe(m), mf.std(axis=1), delta.std(axis=1), rhythm]


