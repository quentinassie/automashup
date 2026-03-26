import os
import shutil
import tempfile
import gradio as gr

import automashup.src.preprocessing as preprocessing
import automashup.src.utils as utils
from automashup.src.track import Track
import automashup.src.mashup as mashupper


DEFAULT_OUTPUT_DIR = "/home/quentin/Documents/song/mashups_created"
DEFAULT_STORED_DATA_DIR = "/home/quentin/Documents/song/intermediate_data"


CUSTOM_CSS = """
:root {
    --bg-main: #000000;
    --bg-panel: #0b0b0b;
    --bg-input: #111111;
    --border-color: #2a2a2a;
    --text-main: #ffffff;
    --button-blue: #87ceeb;
}

/* global */
html, body, .gradio-container {
    background: var(--bg-main) !important;
    color: var(--text-main) !important;
}

/* texte */
.gradio-container * {
    color: var(--text-main) !important;
}

/* blocs */
.gradio-container .block,
.gradio-container fieldset {
    background: var(--bg-panel) !important;
    border: 1px solid var(--border-color) !important;
    box-shadow: none !important;
}

/* inputs */
.gradio-container input,
.gradio-container textarea {
    background: var(--bg-input) !important;
    border: 1px solid var(--border-color) !important;
}

/* dropdown */
.gradio-container .wrap,
.gradio-container [role="listbox"],
.gradio-container [data-testid="dropdown"] {
    background: var(--bg-panel) !important;
    border-color: var(--border-color) !important;
}

/* bouton */
.gradio-container button.primary {
    background: var(--button-blue) !important;
    color: #000 !important;
    border: none !important;
    box-shadow: none !important;
}

/* titres upload */
.upload-title {
    font-size: 15px;
    margin-bottom: 8px;
}

/* nettoyage upload */
.uploader-clean,
.uploader-clean * {
    background: var(--bg-panel) !important;
    border-color: var(--border-color) !important;
}

.uploader-clean legend {
    display: none !important;
}

/* spinner */
.spinner-wrap {
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 20px;
}

.spinner {
    width: 36px;
    height: 36px;
    border: 4px solid #1b1b1b;
    border-top: 4px solid #0b3d91;
    border-radius: 50%;
    animation: spin 0.9s linear infinite;
}

.spinner-text {
    margin-left: 12px;
    color: #87ceeb !important;
}

@keyframes spin {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}
"""


TECHNIQUE_OPTIONS = [
    ("Adjust songscale — sans repitch", "adjust_songscale__none"),
    ("Adjust songscale — voix vers instrumentale", "adjust_songscale__vocals_to_instrumental"),
    ("Adjust songscale — instrumentale vers voix", "adjust_songscale__instrumental_to_vocals"),
    ("Section alignment BPM — sans repitch", "section_bpm__none"),
    ("Section alignment BPM — instrumentale vers voix", "section_bpm__instrumental_to_vocals"),
    ("Section alignment downbeats — sans repitch", "section_downbeats__none"),
    ("Section alignment downbeats — instrumentale vers voix", "section_downbeats__instrumental_to_vocals"),
]


def check_metadata(metadata, song_name):
    if metadata is None:
        raise ValueError(f"Métadonnées absentes pour {song_name}")

    if metadata.get("downbeats") is None or len(metadata.get("downbeats")) == 0:
        raise ValueError(f"Aucun downbeat détecté pour {song_name}")

    if metadata.get("segments") is None or len(metadata.get("segments")) == 0:
        raise ValueError(f"Aucun segment détecté pour {song_name}")

    if metadata.get("beats") is None or len(metadata.get("beats")) == 0:
        raise ValueError(f"Aucun beat détecté pour {song_name}")


def show_spinner():
    return gr.update(visible=True)


def hide_spinner():
    return gr.update(visible=False)


def build_vocal_track(song_path, stored_data_folder, bpm_override=None, verbose=True):
    song_name = utils.extract_filename_from_path(song_path)

    if verbose:
        print(f"Processing vocal source: {song_name}")
        print("Estimating metadata...")

    metadata = preprocessing.song_info_estimation(song_path, stored_data_folder)
    check_metadata(metadata, song_name)

    if bpm_override is not None:
        metadata["bpm"] = float(bpm_override)
        print(f"[BPM OVERRIDE VOCAL] {song_name} -> {metadata['bpm']}")

    if verbose:
        print("Source separation (4 stems)...")

    vocals_4stems, bass_4stems, drums_4stems, other_4stems = preprocessing.load_or_compute_source_separated_songs(
        song_path,
        stored_data_folder,
        two_stems=False,
        model="htdemucs",
        verbose=verbose,
    )

    if verbose:
        print("Initializing vocal Track...")

    vocal_track = Track(
        song_name,
        "vocals",
        vocals_4stems[0],
        vocals_4stems[1],
        metadata["bpm"],
        metadata["beats"],
        metadata["downbeats"],
        metadata["key"],
        metadata["segments"],
        metadata["path"],
    )

    return vocal_track


def build_instrumental_tracks(song_path, stored_data_folder, bpm_override=None, verbose=True):
    song_name = utils.extract_filename_from_path(song_path)

    if verbose:
        print(f"Processing instrumental source: {song_name}")
        print("Estimating metadata...")

    metadata = preprocessing.song_info_estimation(song_path, stored_data_folder)
    check_metadata(metadata, song_name)

    if bpm_override is not None:
        metadata["bpm"] = float(bpm_override)
        print(f"[BPM OVERRIDE INSTRU] {song_name} -> {metadata['bpm']}")

    if verbose:
        print("Source separation (4 stems)...")

    vocals_4stems, bass_4stems, drums_4stems, other_4stems = preprocessing.load_or_compute_source_separated_songs(
        song_path,
        stored_data_folder,
        two_stems=False,
        model="htdemucs",
        verbose=verbose,
    )

    if verbose:
        print("Initializing instrumental Tracks...")

    bass_track = Track(
        song_name,
        "bass",
        bass_4stems[0],
        bass_4stems[1],
        metadata["bpm"],
        metadata["beats"],
        metadata["downbeats"],
        metadata["key"],
        metadata["segments"],
        metadata["path"],
    )
    drums_track = Track(
        song_name,
        "drums",
        drums_4stems[0],
        drums_4stems[1],
        metadata["bpm"],
        metadata["beats"],
        metadata["downbeats"],
        metadata["key"],
        metadata["segments"],
        metadata["path"],
    )
    other_track = Track(
        song_name,
        "other",
        other_4stems[0],
        other_4stems[1],
        metadata["bpm"],
        metadata["beats"],
        metadata["downbeats"],
        metadata["key"],
        metadata["segments"],
        metadata["path"],
    )

    return [bass_track, drums_track, other_track]


def run_selected_mashup(vocal_track, instrumental_tracks, technique_code, output_dir):
    if technique_code == "adjust_songscale__none":
        return mashupper.mashup_adjust_songscale(
            vocal_track_in=vocal_track,
            instrumental_tracks_in=instrumental_tracks,
            repitch=None,
            save_folder_path=output_dir,
            add_to_save_name="ui_adjust_songscale_none",
        )

    if technique_code == "adjust_songscale__vocals_to_instrumental":
        return mashupper.mashup_adjust_songscale(
            vocal_track_in=vocal_track,
            instrumental_tracks_in=instrumental_tracks,
            repitch="vocals_to_instrumental",
            save_folder_path=output_dir,
            add_to_save_name="ui_adjust_songscale_vocals_to_instrumental",
            use_msg=False,
        )

    if technique_code == "adjust_songscale__instrumental_to_vocals":
        return mashupper.mashup_adjust_songscale(
            vocal_track_in=vocal_track,
            instrumental_tracks_in=instrumental_tracks,
            repitch="instrumental_to_vocals",
            save_folder_path=output_dir,
            add_to_save_name="ui_adjust_songscale_instrumental_to_vocals",
        )

    if technique_code == "section_bpm__none":
        return mashupper.mashup_adjust_by_section(
            vocal_track_in=vocal_track,
            instrumental_tracks_in=instrumental_tracks,
            time_adapt_method="bpm",
            repitch=None,
            save_folder_path=output_dir,
            add_to_save_name="ui_section_bpm_none",
        )

    if technique_code == "section_bpm__instrumental_to_vocals":
        return mashupper.mashup_adjust_by_section(
            vocal_track_in=vocal_track,
            instrumental_tracks_in=instrumental_tracks,
            time_adapt_method="bpm",
            repitch="instrumental_to_vocals",
            save_folder_path=output_dir,
            add_to_save_name="ui_section_bpm_instrumental_to_vocals",
        )

    if technique_code == "section_downbeats__none":
        return mashupper.mashup_adjust_by_section(
            vocal_track_in=vocal_track,
            instrumental_tracks_in=instrumental_tracks,
            time_adapt_method="downbeats",
            repitch=None,
            save_folder_path=output_dir,
            add_to_save_name="ui_section_downbeats_none",
        )

    if technique_code == "section_downbeats__instrumental_to_vocals":
        return mashupper.mashup_adjust_by_section(
            vocal_track_in=vocal_track,
            instrumental_tracks_in=instrumental_tracks,
            time_adapt_method="downbeats",
            repitch="instrumental_to_vocals",
            save_folder_path=output_dir,
            add_to_save_name="ui_section_downbeats_instrumental_to_vocals",
        )

    raise ValueError(f"Technique inconnue : {technique_code}")


def create_mashup(song1, song2, bpm1, bpm2, output_dir, mashup_technique):
    if song1 is None or song2 is None:
        raise gr.Error("Il faut sélectionner deux fichiers .wav.")

    if not output_dir or not output_dir.strip():
        raise gr.Error("Il faut indiquer un dossier de sortie.")

    def normalize_bpm_value(bpm):
        if bpm is None or bpm == "":
            return None
        bpm = float(bpm)
        if bpm <= 0:
            return None
        return bpm

    bpm1 = normalize_bpm_value(bpm1)
    bpm2 = normalize_bpm_value(bpm2)

    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(DEFAULT_STORED_DATA_DIR, exist_ok=True)

    try:
        vocal_track = build_vocal_track(
            song1,
            DEFAULT_STORED_DATA_DIR,
            bpm_override=bpm1,
            verbose=True,
        )
        instrumental_tracks = build_instrumental_tracks(
            song2,
            DEFAULT_STORED_DATA_DIR,
            bpm_override=bpm2,
            verbose=True,
        )

        print(f"Technique choisie : {mashup_technique}")
        result = run_selected_mashup(vocal_track, instrumental_tracks, mashup_technique, output_dir)

    except Exception as e:
        raise gr.Error(f"Erreur pendant le mashup : {e}")

    if result.path is None or not os.path.exists(result.path):
        raise gr.Error("Le mashup s'est terminé sans fichier de sortie trouvé.")

    temp_dir = tempfile.mkdtemp(prefix="automashup_")
    safe_path = os.path.join(temp_dir, os.path.basename(result.path))
    shutil.copy2(result.path, safe_path)

    message = (
        f"Mashup terminé.\n\n"
        f"Technique : {mashup_technique}\n"
        f"BPM morceau 1 : {bpm1 if bpm1 is not None else 'auto'}\n"
        f"BPM morceau 2 : {bpm2 if bpm2 is not None else 'auto'}\n"
        f"Fichier créé :\n{result.path}"
    )
    return message, safe_path, safe_path


theme = gr.themes.Base()

with gr.Blocks(title="AutoMashup", theme=theme, css=CUSTOM_CSS) as demo:
    gr.Markdown("# AutoMashup - imta")
    gr.Markdown("Choisis 2 fichiers WAV, choisis la technique de mashup, puis lance.")

    with gr.Row():
        with gr.Column():
            gr.Markdown('<div class="upload-title">VOCAL (WAV)</div>')
            song1 = gr.File(
                show_label=False,
                file_types=[".wav"],
                type="filepath",
                elem_classes=["uploader-clean"],
            )

        with gr.Column():
            gr.Markdown('<div class="upload-title">INSTRUMENTALE (WAV)</div>')
            song2 = gr.File(
                show_label=False,
                file_types=[".wav"],
                type="filepath",
                elem_classes=["uploader-clean"],
            )

    with gr.Row():
        bpm1 = gr.Number(
            label="BPM morceau 1 (optionnel)",
            value=None,
            precision=2,
        )
        bpm2 = gr.Number(
            label="BPM morceau 2 (optionnel)",
            value=None,
            precision=2,
        )

    technique = gr.Dropdown(
        label="Technique de mashup",
        choices=TECHNIQUE_OPTIONS,
        value="section_downbeats__instrumental_to_vocals",
    )

    output_dir = gr.Textbox(
        label="Dossier de sortie",
        value=DEFAULT_OUTPUT_DIR,
    )

    launch_btn = gr.Button("Lancer le mashup", variant="primary")

    spinner = gr.HTML(
        """
        <div class="spinner-wrap">
            <div class="spinner"></div>
            <div class="spinner-text">Mashup en cours...</div>
        </div>
        """,
        visible=False,
    )

    status = gr.Textbox(label="Statut", lines=6)

    gr.Markdown('<div class="upload-title">Fichier généré</div>')
    output_file = gr.File(show_label=False)

    gr.Markdown('<div class="upload-title">Écoute du résultat</div>')
    output_audio = gr.Audio(show_label=False, type="filepath")

    launch_btn.click(
        fn=show_spinner,
        outputs=spinner,
        queue=False,
    ).then(
        fn=create_mashup,
        inputs=[song1, song2, bpm1, bpm2, output_dir, technique],
        outputs=[status, output_file, output_audio],
        show_progress="hidden",
    ).then(
        fn=hide_spinner,
        outputs=spinner,
        queue=False,
    )

if __name__ == "__main__":
    demo.queue().launch()