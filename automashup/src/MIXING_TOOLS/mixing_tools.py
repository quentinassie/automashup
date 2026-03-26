from pedalboard import Pedalboard, Reverb #reverb tool
import numpy as np

# msg enhancer
def apply_msg_to_audio(audio, sr, msg_repo_dir, msg_python, checkpoint_path, tmp_dir="/tmp/automashup_msg", preserve_stereo=False):
    """
    Envoie un audio à MSG et récupère le wav produit.

    Version simple et robuste :
    - sauvegarde un wav temporaire
    - lance MSG
    - cherche récursivement le wav le plus récent créé par MSG
    - resample si besoin
    - recale la longueur
    - option preserve_stereo :
        * si audio stéréo, applique MSG sur le mid et réinjecte le side d'origine
    """

    import os
    import time
    import uuid
    import subprocess
    import librosa
    import soundfile as sf

    os.makedirs(tmp_dir, exist_ok=True)

    # -------------------------------------------------
    # Cas stéréo préservé (mid/side), utile surtout pour le vocal
    # -------------------------------------------------
    if preserve_stereo and audio.ndim == 2 and audio.shape[1] == 2:
        left = audio[:, 0]
        right = audio[:, 1]

        mid = (left + right) / 2.0
        side = (left - right) / 2.0

        mid_msg = apply_msg_to_audio(
            mid,
            sr,
            msg_repo_dir,
            msg_python,
            checkpoint_path,
            tmp_dir=tmp_dir,
            preserve_stereo=False,
        )
        
        left_new = mid_msg + side
        right_new = mid_msg - side

        y = np.stack([left_new, right_new], axis=1)

        # recaler la longueur par sécurité
        target_len = len(audio)
        if y.shape[0] > target_len:
            y = y[:target_len, :]
        elif y.shape[0] < target_len:
            y = np.pad(y, ((0, target_len - y.shape[0]), (0, 0)))

        return y

    # -------------------------------------------------
    # 1) Sauvegarder l'audio temporaire
    # -------------------------------------------------
    uid = uuid.uuid4().hex
    in_wav = os.path.join(tmp_dir, f"msg_input_{uid}.wav")
    sf.write(in_wav, audio, sr)

    # -------------------------------------------------
    # 2) Marquer le temps avant exécution
    # -------------------------------------------------
    start_time = time.time()

    # -------------------------------------------------
    # 3) Lancer MSG
    # -------------------------------------------------
    cmd = [
        msg_python,
        os.path.join(msg_repo_dir, "Run_Inference.py"),
        "-a", in_wav,
        "-g", checkpoint_path
    ]

    print("Running MSG...")
    print("CMD:", " ".join(cmd))

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=msg_repo_dir
    )

    print("===== MSG STDOUT =====")
    print(result.stdout)
    print("===== MSG STDERR =====")
    print(result.stderr)

    if result.returncode != 0:
        raise RuntimeError("MSG crashed")

    # -------------------------------------------------
    # 4) Chercher le wav produit
    # -------------------------------------------------
    wav_files = []

    for root, _, files in os.walk(msg_repo_dir):
        for f in files:
            if f.lower().endswith(".wav"):
                full_path = os.path.join(root, f)
                try:
                    if os.path.getmtime(full_path) >= start_time:
                        wav_files.append(full_path)
                except OSError:
                    pass

    if len(wav_files) == 0:
        raise FileNotFoundError(f"MSG n'a produit aucun fichier wav dans {msg_repo_dir}")

    out_wav = max(wav_files, key=os.path.getmtime)
    print("MSG output found:", out_wav)

    # -------------------------------------------------
    # 5) Recharger audio
    # -------------------------------------------------
    y, ysr = librosa.load(out_wav, sr=None, mono=False)

    # format librosa -> (samples, channels)
    if y.ndim == 2:
        y = y.T

    # -------------------------------------------------
    # 6) Resample si MSG a changé le sample rate
    # -------------------------------------------------
    if ysr != sr:
        print(f"Resampling MSG output from {ysr} Hz to {sr} Hz")

        if y.ndim == 1:
            y = librosa.resample(y, orig_sr=ysr, target_sr=sr)
        else:
            channels = []
            for ch in range(y.shape[1]):
                channels.append(librosa.resample(y[:, ch], orig_sr=ysr, target_sr=sr))
            y = np.stack(channels, axis=1)

    # -------------------------------------------------
    # 7) Recaler la longueur sur l'entrée
    # -------------------------------------------------
    target_len = len(audio)

    if y.ndim == 1:
        if len(y) > target_len:
            y = y[:target_len]
        elif len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))
    else:
        if y.shape[0] > target_len:
            y = y[:target_len, :]
        elif y.shape[0] < target_len:
            y = np.pad(y, ((0, target_len - y.shape[0]), (0, 0)))

    # -------------------------------------------------
    # 8) Si entrée stéréo et sortie MSG mono, remettre en stéréo
    # -------------------------------------------------
    if audio.ndim == 2 and y.ndim == 1:
        y = np.stack([y, y], axis=1)

    return y


# reverb tool
def apply_reverb(audio, sr):
    board = Pedalboard([
        Reverb(
            room_size=0.4,
            damping=0.5,
            wet_level=0.3,
            dry_level=0.8
        )
    ])
    return board(audio, sr)