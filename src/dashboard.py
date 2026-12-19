
from urllib.parse import quote

import pandas as pd
import requests
import streamlit as st


API_URL = "http://127.0.0.1:8000"

DEFAULT_DRIVERS = [
    "Max Verstappen",
    "Lando Norris",
    "Charles Leclerc",
    "Oscar Piastri",
    "George Russell",
    "Lewis Hamilton",
]


# --------------------------------------------------
# API SERVICES
# --------------------------------------------------

def check_api_health():
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5,
        )

        response.raise_for_status()

        return response.json().get("model_loaded", False)

    except requests.exceptions.RequestException:
        return False


@st.cache_data(ttl=300)
def load_drivers():
    response = requests.get(
        f"{API_URL}/drivers",
        timeout=10,
    )

    response.raise_for_status()

    return response.json()["drivers"]


@st.cache_data(ttl=300)
def load_driver_stats(driver_name):
    encoded_name = quote(driver_name, safe="")

    response = requests.get(
        f"{API_URL}/drivers/{encoded_name}/stats",
        timeout=10,
    )

    response.raise_for_status()

    return response.json()["statistics"]


def post_prediction(endpoint, payload):
    response = requests.post(
        f"{API_URL}/{endpoint}",
        json=payload,
        timeout=60,
    )

    if not response.ok:
        try:
            detail = response.json().get(
                "detail",
                response.text,
            )
        except ValueError:
            detail = response.text

        raise ValueError(
            f"API error ({response.status_code}): {detail}"
        )

    return response.json()


# --------------------------------------------------
# SINGLE DRIVER PREDICTION
# --------------------------------------------------

def render_single_prediction(drivers):

    st.header("Single Driver Prediction")

    driver_name = st.selectbox(
        "Select Formula 1 driver",
        options=drivers,
        index=(
            drivers.index("Max Verstappen")
            if "Max Verstappen" in drivers
            else 0
        ),
        key="single_driver",
    )

    try:
        stats = load_driver_stats(driver_name)

    except (requests.exceptions.RequestException, ValueError, KeyError) as error:
        st.error(f"Could not load driver statistics: {error}")
        return

    st.subheader(f"Historical Statistics: {driver_name}")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Average Finish",
        f"{stats['driver_avg_finish']:.2f}",
    )

    col2.metric(
        "Last 3 Races Average",
        f"{stats['driver_last_3_avg']:.2f}",
    )

    col3.metric(
        "Last 3 Races Points",
        f"{stats['driver_last_3_points_avg']:.2f}",
    )

    col4.metric(
        "Previous Total Points",
        f"{stats['driver_previous_points']:.1f}",
    )

    st.divider()

    with st.form("single_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            grid = st.number_input(
                "Starting grid position",
                min_value=1,
                max_value=30,
                value=1,
                step=1,
            )

        with col2:
            qualifying_time = st.number_input(
                "Best qualifying time (seconds)",
                min_value=0.001,
                value=90.5,
                step=0.1,
            )

        submitted = st.form_submit_button(
            "Predict Top 3",
            type="primary",
            use_container_width=True,
        )

    if submitted:

        payload = {
            "grid": int(grid),
            "best_qualifying_time": float(qualifying_time),
            **stats,
        }

        try:
            with st.spinner("Generating prediction..."):
                result = post_prediction("predict", payload)

            st.session_state["single_result"] = {
                "driver": driver_name,
                "result": result,
                "grid": int(grid),
                "qualifying_time": float(qualifying_time),
            }

        except (requests.exceptions.RequestException, ValueError) as error:
            st.session_state.pop("single_result", None)
            st.error(str(error))

    saved = st.session_state.get("single_result")

    if saved and saved["driver"] == driver_name:

        result = saved["result"]

        st.divider()
        st.subheader("Prediction Results")

        st.caption(
            f"Grid: {saved['grid']} | "
            f"Qualifying: {saved['qualifying_time']:.2f} s"
        )

        if result["prediction"] == 1:
            st.success(f"{driver_name}: Predicted Top 3")
        else:
            st.warning(f"{driver_name}: Predicted Not Top 3")

        probability = result["top_3_probability"]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Top 3 Probability",
            f"{probability * 100:.2f}%",
        )

        col2.metric(
            "Decision Threshold",
            f"{result['decision_threshold'] * 100:.0f}%",
        )

        col3.metric(
            "ML Model",
            result["model"],
        )

        st.progress(probability)

        st.caption(
            "Model prediction, not a guaranteed race result."
        )


# --------------------------------------------------
# FULL RACE PREDICTION
# --------------------------------------------------

def render_race_prediction(drivers):

    st.header("Full Race Prediction")

    st.caption(
        "Select race participants and enter their starting "
        "grid positions and qualifying times."
    )

    selected_drivers = st.multiselect(
        "Select race participants",
        options=drivers,
        default=[
            driver
            for driver in DEFAULT_DRIVERS
            if driver in drivers
        ],
        max_selections=30,
        key="race_drivers",
    )

    if len(selected_drivers) < 3:
        st.info("Select at least 3 drivers.")
        return

    st.metric(
        "Selected Participants",
        len(selected_drivers),
    )

    participants_df = pd.DataFrame({
        "driver_name": selected_drivers,
        "grid": list(
            range(1, len(selected_drivers) + 1)
        ),
        "best_qualifying_time": [
            round(89.2 + i * 0.2, 3)
            for i in range(len(selected_drivers))
        ],
    })

    st.subheader("Race Configuration")

    st.caption(
        "Initial grid positions and qualifying times are "
        "example values. Replace them with actual race data."
    )

    edited_df = st.data_editor(
        participants_df,
        hide_index=True,
        disabled=["driver_name"],
        num_rows="fixed",
        use_container_width=True,
        key="race_editor_" + "|".join(selected_drivers),
        column_config={
            "driver_name": st.column_config.TextColumn(
                "Driver",
                required=True,
            ),
            "grid": st.column_config.NumberColumn(
                "Starting Grid",
                min_value=1,
                max_value=30,
                step=1,
                required=True,
            ),
            "best_qualifying_time": st.column_config.NumberColumn(
                "Qualifying Time (s)",
                min_value=0.001,
                step=0.001,
                format="%.3f",
                required=True,
            ),
        },
    )

    if st.button(
        "Predict Race",
        type="primary",
        use_container_width=True,
        key="predict_race_button",
    ):

        st.session_state.pop("race_result", None)

        if edited_df.isna().any().any():
            st.error("All participant fields are required.")
            return

        if edited_df["grid"].duplicated().any():
            st.error("Starting grid positions must be unique.")
            return

        if not edited_df["grid"].between(1, 30).all():
            st.error("Grid positions must be between 1 and 30.")
            return

        if (edited_df["best_qualifying_time"] <= 0).any():
            st.error("Qualifying times must be positive.")
            return

        participants = [
            {
                "driver_name": row["driver_name"],
                "grid": int(row["grid"]),
                "best_qualifying_time": float(
                    row["best_qualifying_time"]
                ),
            }
            for _, row in edited_df.iterrows()
        ]

        payload = {
            "participants": participants
        }

        try:
            with st.spinner("Analyzing race participants..."):
                result = post_prediction(
                    "predict-race",
                    payload,
                )

            st.session_state["race_result"] = {
                "result": result,
                "participants": edited_df.to_dict(
                    orient="records"
                ),
            }

        except (requests.exceptions.RequestException, ValueError) as error:
            st.error(str(error))
            return

    saved = st.session_state.get("race_result")

    if not saved:
        return

    if saved["participants"] != edited_df.to_dict(
        orient="records"
    ):
        st.info("Race inputs changed. Generate a new prediction.")
        return

    result = saved["result"]

    st.divider()
    st.header("Race Prediction Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Participants",
        result["total_participants"],
    )

    col2.metric(
        "ML Model",
        result["model"],
    )

    col3.metric(
        "Decision Threshold",
        f"{result['decision_threshold'] * 100:.0f}%",
    )

    # Podium candidates

    st.subheader("Top 3 Podium Candidates")

    podium_columns = st.columns(3)

    for column, driver in zip(
        podium_columns,
        result["podium_candidates"],
    ):

        with column:

            st.metric(
                label=(
                    f"Probability Rank "
                    f"{driver['probability_rank']}"
                ),
                value=(
                    f"{driver['top_3_probability'] * 100:.2f}%"
                ),
            )

            st.markdown(
                f"**{driver['driver_name']}**"
            )

            st.caption(
                f"Starting grid: {driver['grid']}"
            )

    # Full ranking

    rankings_df = pd.DataFrame(
        result["driver_rankings"]
    )

    display_df = rankings_df.copy()

    display_df["top_3_probability"] = (
        display_df["top_3_probability"] * 100
    )

    display_df["prediction"] = (
        display_df["prediction"].map({
            1: "Top 3",
            0: "Not Top 3",
        })
    )

    st.subheader("Full Driver Ranking")

    st.dataframe(
        display_df,
        hide_index=True,
        use_container_width=True,
        column_config={
            "probability_rank": "Probability Rank",
            "driver_name": "Driver",
            "grid": "Starting Grid",
            "best_qualifying_time": st.column_config.NumberColumn(
                "Qualifying Time (s)",
                format="%.3f",
            ),
            "top_3_probability": st.column_config.ProgressColumn(
                "Top 3 Probability",
                min_value=0,
                max_value=100,
                format="%.2f%%",
            ),
            "prediction": "Model Classification",
            "podium_candidate": "Podium Candidate",
        },
    )

    # Probability chart

    st.subheader("Top 3 Probability Comparison")

    chart_df = display_df[
        ["driver_name", "top_3_probability"]
    ].rename(columns={
        "driver_name": "Driver",
        "top_3_probability": "Probability (%)",
    })

    st.bar_chart(
        chart_df,
        x="Driver",
        y="Probability (%)",
        horizontal=True,
        sort=False,
    )

    # CSV export

    csv_data = rankings_df.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="Download Race Predictions (CSV)",
        data=csv_data,
        file_name="race_predictions.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.caption(
        "Probability ranking identifies podium candidates, "
        "not exact finishing positions. Individual probabilities "
        "are not jointly calibrated for the race."
    )


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

def main():

    st.set_page_config(
        page_title="F1 Race Result Predictor",
        page_icon="\U0001F3CE",
        layout="wide",
    )

    st.title(
        "\U0001F3CE F1 Race Result Predictor"
    )

    st.subheader("Machine Learning Dashboard")

    st.caption(
        "Formula 1 race analytics and machine learning predictions."
    )

    if not check_api_health():
        st.error(
            "Cannot connect to FastAPI or the model is not loaded."
        )
        st.stop()

    st.success("Connected to FastAPI | Model loaded")

    try:
        drivers = load_drivers()

        if not drivers:
            st.error("No drivers found.")
            st.stop()

    except (requests.exceptions.RequestException, ValueError, KeyError) as error:
        st.error(f"Could not load drivers: {error}")
        st.stop()

    st.divider()

    single_tab, race_tab = st.tabs([
        "Single Driver Prediction",
        "Full Race Prediction",
    ])

    with single_tab:
        render_single_prediction(drivers)

    with race_tab:
        render_race_prediction(drivers)


if __name__ == "__main__":
    main()
