"""
Streamlit visualizer for the FUSA augmentation dataset.
Displays a side-by-side comparison of an original fragment against a selected augmentation.
"""
import streamlit as st
import pandas as pd
from pathlib import Path
import base64
import json
import argparse
import sys

def parse_args():
    """Parse command-line arguments, ignoring unknown flags added by Streamlit."""
    SCRIPT_DIR = Path(__file__).resolve().parent
    DEFAULT_DIR = SCRIPT_DIR / "augmented_dataset_output"

    parser = argparse.ArgumentParser(
        description="Simplified FUSA augmentation dataset visualizer."
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=DEFAULT_DIR,
        help=f"Dataset output directory. Default: {DEFAULT_DIR}"
    )
    # Parse only known args for compatibility with Streamlit's own argument injection
    try:
        args, unknown = parser.parse_known_args()
    except Exception:
        args = parser.parse_args([])

    return args

@st.cache_data
def load_all_data(data_dir: Path) -> pd.DataFrame | None:
    """Load and concatenate all *_features.csv files found in data_dir."""
    st.info(f"Loading `*_features.csv` files from: {data_dir.resolve()}")
    all_csv_files = list(data_dir.glob("*_features.csv"))

    if not all_csv_files:
        st.error(f"No `*_features.csv` files found in {data_dir}")
        return None

    try:
        df_list = [pd.read_csv(f, sep=';') for f in all_csv_files]
        full_df = pd.concat(df_list, ignore_index=True)
        st.success(f"Loaded {len(full_df)} samples from {len(all_csv_files)} file(s).")
        return full_df
    except Exception as e:
        st.error(f"Error loading or concatenating CSVs: {e}")
        return None

def get_midi_download_link(midi_path: Path, link_text: str) -> str:
    """Return an HTML download link for a MIDI file, or an error string if not found."""
    if not midi_path.exists():
        return f"`{midi_path.name}` not found."
    with open(midi_path, "rb") as f:
        data = f.read()
    b64 = base64.b64encode(data).decode()
    href = f'<a href="data:audio/midi;base64,{b64}" download="{midi_path.name}">{link_text}</a>'
    return href

def display_fragment_data(
    row_data: pd.Series,
    title: str,
    images_dir: Path,
    audio_dir: Path
):
    """Render the score image, audio player, MIDI download link, and key features for a fragment."""

    if row_data is None or row_data.empty:
        st.warning(f"No data available for '{title}'.")
        return

    output_base_name = row_data.get('output_base_name')
    if not output_base_name:
        st.error(f"Data for '{title}' is missing 'output_base_name'.")
        return

    image_path = images_dir / f"{output_base_name}.png"
    audio_path = audio_dir / f"{output_base_name}.wav"
    midi_path = audio_dir / f"{output_base_name}.mid"

    st.subheader(f"{title}")

    # Score image
    if image_path.exists():
        st.image(str(image_path), use_column_width=True)
    else:
        st.error(f"Image not found: {image_path.name}")

    # Audio and MIDI
    st.markdown("---")
    if audio_path.exists():
        st.audio(str(audio_path), format='audio/wav')
    else:
        st.error(f"Audio not found: {audio_path.name}")

    st.markdown(
        get_midi_download_link(midi_path, "Download MIDI"),
        unsafe_allow_html=True
    )

    # Key features
    st.markdown("---")
    st.caption("**Key Features:**")

    features_to_display = {
        'Aug. Type': row_data.get('augmentation_type', 'N/A'),
        'Tempo (BPM)': row_data.get('tempo', 'N/A'),
        'Duration (s)': row_data.get('duration_sec', 'N/A'),
        'Key': row_data.get('key', 'N/A'),
    }

    # Attempt to parse augmentation details for a more descriptive operation label
    aug_details_str = row_data.get('augmentation_details')
    if aug_details_str and pd.notna(aug_details_str):
        try:
            details_dict = json.loads(aug_details_str)
            if details_dict.get("type") != "original":
                features_to_display['Operation'] = details_dict.get("type", "Unknown Aug.")
        except Exception:
            features_to_display['Operation'] = "Invalid JSON"

    st.dataframe(
        pd.Series(features_to_display).to_frame(name='Value'),
        use_container_width=True
    )


def main():
    """Streamlit app entry point."""
    args = parse_args()
    DATA_ROOT = args.data_dir
    IMAGES_DIR = DATA_ROOT / "images"
    AUDIO_DIR = DATA_ROOT / "audio"

    st.set_page_config(layout="wide", page_title="FUSA Visualizer")
    st.title("FUSA Fragment Comparator")
    st.write(
        "Select a piece and a fragment to compare the original version against an augmentation."
    )

    df = load_all_data(DATA_ROOT)

    if df is None:
        st.stop()

    required_cols = ['base_filename', 'fragment_index', 'augmentation_type', 'output_base_name']
    if not all(col in df.columns for col in required_cols):
        st.error(
            f"The loaded CSV is missing required columns: {', '.join(required_cols)}"
        )
        st.stop()

    # Sidebar — fragment selection
    st.sidebar.header("Fragment Selection")

    all_songs = sorted(df['base_filename'].unique())
    selected_song = st.sidebar.selectbox(
        "1. Original piece:",
        options=all_songs,
        index=0
    )

    df_song = df[df['base_filename'] == selected_song]
    all_fragments = sorted(df_song['fragment_index'].unique())

    selected_fragment = st.sidebar.selectbox(
        "2. Fragment index:",
        options=all_fragments,
        index=0
    )

    # Comparison view
    st.header(f"Comparing: **{selected_song}** (Fragment {selected_fragment})")

    df_fragment_group = df_song[
        df_song['fragment_index'] == selected_fragment
    ].set_index('augmentation_type')

    if 'original' not in df_fragment_group.index:
        st.error(
            f"No 'original' augmentation found for fragment {selected_fragment}."
        )
        st.stop()
    original_row = df_fragment_group.loc['original']

    aug_options = sorted([
        aug for aug in df_fragment_group.index if aug != 'original'
    ])

    if not aug_options:
        st.warning("This fragment only has the 'original' version. No augmentations available to compare.")
        st.stop()

    selected_aug_to_compare = st.selectbox(
        "3. Select augmentation to compare:",
        options=aug_options,
        index=0
    )
    augmented_row = df_fragment_group.loc[selected_aug_to_compare]

    col1, col2 = st.columns(2)

    with col1:
        display_fragment_data(
            original_row,
            "Original Fragment",
            IMAGES_DIR,
            AUDIO_DIR
        )

    with col2:
        display_fragment_data(
            augmented_row,
            f"Augmented: {selected_aug_to_compare}",
            IMAGES_DIR,
            AUDIO_DIR
        )

if __name__ == "__main__":
    main()
