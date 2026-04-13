import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pymcdm.methods import TOPSIS, MABAC, ARAS, WSM
from pymcdm.helpers import rrankdata
from pymcdm import visuals

st.set_page_config(page_title="MCDM Dashboard", layout="wide")
st.title("Multi-Criteria Decision Making (MCDM) Dashboard")

# --- 1. DATA INPUT ---
st.sidebar.header("1. Upload or Edit Data")
uploaded_file = st.sidebar.file_uploader("Upload CSV", type=['csv'])

def load_data(file):
    df = pd.read_csv(file)

    # Try to detect alternative column
    if df.columns[0].lower() in ["alternative", "alt", "name"]:
        alt_col = df.columns[0]
    else:
        # Create alternatives automatically
        df.insert(0, "Alternative", [f"A{i+1}" for i in range(len(df))])
        alt_col = "Alternative"

    return df, alt_col

if uploaded_file is not None:
    df, alt_col = load_data(uploaded_file)
else:
    # Default data
    data = {
        'Alternative': ['A1', 'A2', 'A3'],
        'Discharge': [2.5, 3.0, 4.0],
        'Cost': [50, 60, 80],
        'Wetlands': [0.9, 0.6, 0.1],
        'Forest': [0.1, 0.6, 0.3],
        'Social Acceptance': [0.17, 0.83, 0.50]
    }
    df = pd.DataFrame(data)
    alt_col = "Alternative"

st.subheader("Decision Matrix")
edited_df = st.data_editor(df, num_rows="dynamic", use_container_width=True)

# --- Extract data safely ---
alts_names = edited_df[alt_col].astype(str).tolist()

# Select only numeric columns as criteria
criteria_df = edited_df.drop(columns=[alt_col])
criteria_df = criteria_df.apply(pd.to_numeric, errors='coerce')

# Handle missing values
if criteria_df.isnull().values.any():
    st.error("⚠️ Some values are non-numeric or missing. Please fix them.")
    st.stop()

criteria_names = criteria_df.columns
alts_data = criteria_df.to_numpy()

# --- 2. WEIGHTS & TYPES ---
st.sidebar.header("2. Criteria Configuration")

weights_list = []
types_list = []

for col in criteria_names:
    st.sidebar.markdown(f"**{col}**")
    c1, c2 = st.sidebar.columns(2)

    with c1:
        weight = st.slider(
            f"Weight ({col})",
            min_value=0.0,
            max_value=1.0,
            value=1.0 / len(criteria_names),
            key=f"w_{col}"
        )
        weights_list.append(weight)

    with c2:
        ctype = st.radio(
            f"Type ({col})",
            options=["Benefit", "Cost"],
            key=f"t_{col}"
        )
        types_list.append(1 if ctype == "Benefit" else -1)

weights = np.array(weights_list)
if np.sum(weights) > 0:
    weights = weights / np.sum(weights)

types = np.array(types_list)

# --- 3. METHOD SELECTION ---
st.sidebar.header("3. Select MCDM Methods")

available_methods = {
    'TOPSIS': TOPSIS(),
    'MABAC': MABAC(),
    'ARAS': ARAS(),
    'WSM (SAW)': WSM()
}

selected_method_names = st.sidebar.multiselect(
    "Choose evaluation methods:",
    list(available_methods.keys()),
    default=['TOPSIS', 'WSM (SAW)']
)

# --- 4. RUN ANALYSIS ---
if st.button("Run MCDM Analysis"):

    if not selected_method_names:
        st.warning("Please select at least one method.")
        st.stop()

    prefs = []
    ranks = []

    for name in selected_method_names:
        method = available_methods[name]

        try:
            pref = method(alts_data, weights, types)
            rank = rrankdata(pref)

            prefs.append(pref)
            ranks.append(rank)

        except Exception as e:
            st.error(f"Error in {name}: {e}")
            st.stop()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Preference Table")
        pref_df = pd.DataFrame(
            zip(*prefs),
            columns=selected_method_names,
            index=alts_names
        ).round(4)

        st.dataframe(pref_df, use_container_width=True)

    with col2:
        st.subheader("Ranking Table")
        rank_df = pd.DataFrame(
            zip(*ranks),
            columns=selected_method_names,
            index=alts_names
        ).astype(int)

        st.dataframe(rank_df, use_container_width=True)

    # --- Polar Plot ---
    st.subheader("Polar Ranking Plot")

    fig, ax = plt.subplots(
        figsize=(7, 7),
        subplot_kw=dict(projection='polar')
    )

    visuals.polar_plot(
        ranks,
        labels=selected_method_names,
        legend_ncol=2,
        ax=ax
    )

    st.pyplot(fig)