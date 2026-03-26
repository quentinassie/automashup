import numpy as np
from pedalboard import (
    Pedalboard,
    Reverb,
    Compressor,
    HighpassFilter,
    LowpassFilter,
    Delay,
    Distortion,
    Gain,
)



#helpers stereo / mono
import numpy as np

def _to_pedalboard_shape(audio):
    """
    Pedalboard attend souvent (channels, samples).
    Ici on convertit depuis:
    - mono: (samples,)
    - stéréo: (samples, channels)
    """
    if audio.ndim == 1:
        return audio[np.newaxis, :]
    elif audio.ndim == 2:
        return audio.T
    else:
        raise ValueError(f"Audio shape not supported: {audio.shape}")

def _from_pedalboard_shape(audio_pb):
    """
    Retour vers:
    - mono: (samples,)
    - stéréo: (samples, channels)
    """
    if audio_pb.ndim == 2 and audio_pb.shape[0] == 1:
        return audio_pb[0]
    elif audio_pb.ndim == 2:
        return audio_pb.T
    return audio_pb



def apply_vocal_fx_basic(
    audio,
    sr,
    hp_cutoff=100.0,
    lp_cutoff=15000.0,
    comp_threshold_db=-18.0,
    comp_ratio=2.5,
    distortion_db=3.0,
    reverb_room_size=0.25,
    reverb_damping=0.55,
    reverb_wet=0.12,
    reverb_dry=0.95,
    delay_seconds=0.085,
    delay_feedback=0.12,
    delay_mix=0.08,
    makeup_gain_db=0.0,
):
    """
    Chaîne simple pour arrondir une voix mashup/post-separation.
    """

    x = _to_pedalboard_shape(audio)

    board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=hp_cutoff),

        Compressor(
            threshold_db=comp_threshold_db,
            ratio=comp_ratio,
            attack_ms=10.0,
            release_ms=120.0,
        ),

        # saturation légère pour casser le côté trop "numérique"
        Distortion(drive_db=distortion_db),

        # slap très discret
        Delay(
            delay_seconds=delay_seconds,
            feedback=delay_feedback,
            mix=delay_mix,
        ),

        # reverb courte
        Reverb(
            room_size=reverb_room_size,
            damping=reverb_damping,
            wet_level=reverb_wet,
            dry_level=reverb_dry,
            width=0.8,
        ),

        # lisser le haut du spectre si artefacts de repitch
        LowpassFilter(cutoff_frequency_hz=lp_cutoff),

        Gain(gain_db=makeup_gain_db),
    ])

    y = board(x, sr)
    y = _from_pedalboard_shape(y)

    # sécurité clipping
    y = np.clip(y, -1.0, 1.0)
    return y

def apply_vocal_fx_preset(audio, sr, preset="natural"):
    if preset == "natural":
        return apply_vocal_fx_basic(
            audio, sr,
            hp_cutoff=100.0,
            lp_cutoff=12000.0,
            comp_threshold_db=-16.0,
            comp_ratio=2.0,
            distortion_db=2.0,
            reverb_room_size=0.20,
            reverb_wet=0.1,
            delay_mix=0.04,
        )
    elif preset == "artifact_hiding":
        return apply_vocal_fx_basic(
            audio, sr,
            hp_cutoff=120.0,
            lp_cutoff=7500.0,
            comp_threshold_db=-20.0,
            comp_ratio=3.0,
            distortion_db=4.0,
            reverb_room_size=0.30,
            reverb_wet=0.16,
            delay_mix=0.10,
        )
    else:
        raise ValueError(f"Unknown preset: {preset}")