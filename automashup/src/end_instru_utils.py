import numpy as np
import librosa


def detect_vocal_end_by_long_silence(
    audio,
    sr,
    bpm,
    silence_threshold_db=1.0,
    min_silence_downbeats=8, #peut poser pb si morceau A a des longues pause dans le morceau (solo d'instrument par ex)
    frame_length=2048,
    hop_length=512,
):
    """
    Retourne le sample où commence un silence long.
    On considère la voix terminée si le niveau reste sous seuil
    pendant au moins min_silence_downbeats downbeats.
    """
    if audio.ndim == 2:
        mono = np.mean(audio, axis=1)
    else:
        mono = audio

    rms = librosa.feature.rms(
        y=mono,
        frame_length=frame_length,
        hop_length=hop_length
    )[0]

    rms_db = librosa.amplitude_to_db(rms + 1e-10, ref=np.max)
    silent = rms_db < silence_threshold_db

    # 1 downbeat = 1 mesure
    seconds_per_downbeat = 4 * 60.0 / bpm
    min_silence_seconds = min_silence_downbeats * seconds_per_downbeat
    min_silence_frames = int(np.ceil(min_silence_seconds * sr / hop_length))

    run_start = None
    run_len = 0

    for i, is_silent in enumerate(silent):
        if is_silent:
            if run_start is None:
                run_start = i
                run_len = 1
            else:
                run_len += 1

            if run_len >= min_silence_frames:
                return run_start * hop_length
        else:
            run_start = None
            run_len = 0

    return None


def get_end_sample_4_downbeats_after_true_vocal_end(
    vocal_audio,
    downbeats,
    sr,
    bpm,
    silence_threshold_db=-40.0,
    min_silence_downbeats=4,
):
    """
    Coupe 4 downbeats après le début d'un silence long dans la voix.
    vocal_audio : vocal déjà cropé au premier downbeat
    downbeats   : downbeats absolus du morceau vocal original
    """
    silence_start_sample = detect_vocal_end_by_long_silence(
        audio=vocal_audio,
        sr=sr,
        bpm=bpm,
        silence_threshold_db=silence_threshold_db,
        min_silence_downbeats=min_silence_downbeats,
    )

    if silence_start_sample is None:
        return len(vocal_audio)

    silence_start_time = silence_start_sample / sr

    mashup_start_time = downbeats[0]
    downbeats_rel = [db - mashup_start_time for db in downbeats if db >= mashup_start_time]

    first_db_after_silence = None
    for i, db in enumerate(downbeats_rel):
        if db > silence_start_time:
            first_db_after_silence = i
            break

    if first_db_after_silence is None:
        return len(vocal_audio)

    target_idx = first_db_after_silence + 1

    if target_idx >= len(downbeats_rel):
        cut_time = downbeats_rel[-1]
    else:
        cut_time = downbeats_rel[target_idx]

    return int(cut_time * sr)