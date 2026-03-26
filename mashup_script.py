import os
from IPython.display import Audio, display

import automashup.src.preprocessing as preprocessing
import automashup.src.postprocessing as postprocessing
import automashup.src.mixing as mixing
import automashup.src.utils as utils
from automashup.src.track import Track
import automashup.src.mashup as mashupper
from automashup.src import tempo_utils

from copy import deepcopy

default_data_path = "/home/quentin/Documents/song"
default_music_path = f"{default_data_path}/audio"
default_stored_data_path = f"{default_data_path}/intermediate_data"
default_save_mashup_path = f"{default_data_path}/mashups_created"




def check_metadata(metadata, song_name): #checkmetada 
    if metadata is None:
        raise ValueError(f"Métadonnées absentes pour {song_name}")

    if metadata.get("downbeats") is None or len(metadata.get("downbeats")) == 0:
        raise ValueError(f"Aucun downbeat détecté pour {song_name}")

    if metadata.get("segments") is None or len(metadata.get("segments")) == 0:
        raise ValueError(f"Aucun segment détecté pour {song_name}")

    if metadata.get("beats") is None or len(metadata.get("beats")) == 0:
        raise ValueError(f"Aucun beat détecté pour {song_name}")
    


def mashup_script(song_path_1, song_path_2, stored_data_folder = default_stored_data_path, mashup_save_folder = default_save_mashup_path, verbose = True):

    # Create the stored data folder if it doesn't exist
    os.makedirs(stored_data_folder, exist_ok=True)

    if verbose:
        print("Processing the first song...")
        print("Estimating key, structure, and everything else.")
    song_name_1 = utils.extract_filename_from_path(song_path_1)
    # Estimate key, structure, and everything else
    metadata_1 = preprocessing.song_info_estimation(song_path_1, default_stored_data_path)
    check_metadata(metadata_1, song_name_1)


    if verbose:
        print("Source separation.")
    # Do 2 stems music source separation - vocals/instrumental
    # vocals_1, instru_1 = preprocessing.load_or_compute_source_separated_songs(song_path_1, default_stored_data_path, two_stems=True)
    # Do 4 stems music source separation - vocals/bass/drums/other. I would prefer 2 stems, but 4 stems is already done by Allin1
    vocals_4stems_1, bass_4stems_1, drums_4stems_1, other_4stems_1 = preprocessing.load_or_compute_source_separated_songs(song_path_1, default_stored_data_path, two_stems = False, model = 'htdemucs', verbose = True)

    if verbose:
        print("Initializing the Track object.")
    mashup_vocals = Track(song_name_1, 'vocals', vocals_4stems_1[0], vocals_4stems_1[1], metadata_1['bpm'], metadata_1['beats'], metadata_1['downbeats'], metadata_1['key'], metadata_1['segments'], metadata_1['path'])

    if verbose:
        print("Estimating key, structure, and everything else.")
    song_name_2 = utils.extract_filename_from_path(song_path_2)
    # Estimate key, structure, and everything else
    metadata_2 = preprocessing.song_info_estimation(song_path_2, default_stored_data_path)
    check_metadata(metadata_2, song_name_1)

    if verbose:
        print("Source separation.")
    # Do 2 stems music source separation - vocals/instrumental
    # vocals_2, instru_2 = preprocessing.load_or_compute_source_separated_songs(song_path_2, default_stored_data_path, two_stems=True)
    # Do 4 stems music source separation - vocals/bass/drums/other. I would prefer 2 stems, but 4 stems is already done by Allin1
    vocals_4stems_2, bass_4stems_2, drums_4stems_2, other_4stems_2 = preprocessing.load_or_compute_source_separated_songs(song_path_2, default_stored_data_path, two_stems = False, model = 'htdemucs', verbose = True)

    if verbose:
        print("Initializing the Track object.")
    mashup_bass = Track(song_name_2, 'bass', bass_4stems_2[0], bass_4stems_2[1], metadata_2['bpm'], metadata_2['beats'], metadata_2['downbeats'], metadata_2['key'], metadata_2['segments'], metadata_2['path'])
    mashup_drums = Track(song_name_2, 'drums', drums_4stems_2[0], drums_4stems_2[1], metadata_2['bpm'], metadata_2['beats'], metadata_2['downbeats'], metadata_2['key'], metadata_2['segments'], metadata_2['path'])
    mashup_other = Track(song_name_2, 'other', other_4stems_2[0], other_4stems_2[1], metadata_2['bpm'], metadata_2['beats'], metadata_2['downbeats'], metadata_2['key'], metadata_2['segments'], metadata_2['path'])

    if verbose:
        print("Vocals attributes:")
        print(f"  BPM: {mashup_vocals.bpm}")
        print(f"  Key: {mashup_vocals.key}")
        print(f"  Beat frames: {mashup_vocals.beats}")
        print(f"  Audio shape: {mashup_vocals.audio.shape}")
        print(f"  Sampling Frequency: {mashup_vocals.sr}")
        print()
        print("Bass attributes:")
        print(f"  BPM: {mashup_bass.bpm}")
        print(f"  Key: {mashup_bass.key}")
        print(f"  Beat frames: {mashup_bass.beats}")
        print(f"  Audio shape: {mashup_bass.audio.shape}")
        print(f"  Sampling Frequency: {mashup_bass.sr}")

    if verbose:
        print("Creating ONE mashup with MSG (structure alignment + downbeats + repitch instrumental->vocals).")

    mashup_result = mashupper.mashup_adjust_by_section(
        vocal_track_in=mashup_vocals,
        instrumental_tracks_in=[mashup_bass, mashup_drums, mashup_other],
        time_adapt_method='downbeats',
        repitch="instrumental_to_vocals",
        save_folder_path=mashup_save_folder,
        add_to_save_name="result1"
    )

    if verbose:
        print("Done.")
        print("Saved to:", mashup_result.path)

    return mashup_result



if __name__ == "__main__":
    
    default_song_name_1 = 'tournervide.wav'    
    default_song_name_2 = 'Lorde - Team.wav'

    song_path_1 = f"{default_music_path}/{default_song_name_1}"
    song_path_2 = f"{default_music_path}/{default_song_name_2}"

    mashup_script(song_path_1, song_path_2)