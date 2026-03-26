import automashup.src.duration_utils as duration_utils
import numpy as np

def additive_mix(vocal_audio, instrumental_tracks_audios, padding_type='constant'):
    padded_vocal, padded_instr_tracks = duration_utils.adapt_all_stems_durations(vocal_audio, instrumental_tracks_audios, padding_type=padding_type)
    mixed_audio = padded_vocal + additive_mix_instrumentals(padded_instr_tracks)

    #DEBUG ICI
    print("vocal:", padded_vocal.shape)
    for i, a in enumerate(padded_instr_tracks):
        print(f"instru {i}:", a.shape)

    mixed_instr = additive_mix_instrumentals(padded_instr_tracks)
    print("mix instru:", mixed_instr.shape)

    mixed_audio = padded_vocal + mixed_instr
    print("final mix:", mixed_audio.shape)


    return mixed_audio

def additive_mix_instrumentals(instrumental_tracks_audios):
    assert np.all([len(audio) == len(instrumental_tracks_audios[0]) for audio in instrumental_tracks_audios])
    mixed_audio = np.sum(instrumental_tracks_audios, axis=0)
    return mixed_audio