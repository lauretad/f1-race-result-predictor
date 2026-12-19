
import os

import pandas as pd
import requests
import streamlit as st


API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")


DEFAULT_DRIVERS = [
    "max_verstappen",
    "norris",
    "leclerc",
    "piastri",
    "russell",
    "hamilton",
]


# ==================================================
# 1. API CLIENT
# ==================================================

@st.cache_data(ttl=300)
def get_api_data(endpoint):

    response = requests.get(
        f"{API_URL}{endpoint}",
        timeout=15,
    )

    response.raise_for_status()

    return response.json()


def predict_race(payload):

    response = requests.post(
        f"{API_URL}/v2/predict-race",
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

        raise ValueError(str(detail))

    return response.json()


# ==================================================
# 2. LOAD REFERENCE DATA
# ==================================================

def load_reference_data():

    drivers = get_api_data(
        "/v2/drivers"
    )["drivers"]

    constructors = get_api_data(
        "/v2/constructors"
    )["constructors"]

    circuits = get_api_data(
        "/v2/circuits"
    )["circuits"]

    return drivers, constructors, circuits


# ==================================================
# 3. RACE PREDICTION
# ==================================================

def render_race_prediction(
    drivers,
    constructors,
    circuits,
    metadata,
    model_info,
):

    st.header("Race Prediction")

    st.caption(
        "Predict podium candidates using "
        "qualifying results and historical statistics."
    )

    driver_map = {
        driver["driver_id"]: driver
        for driver in drivers
    }

    constructor_map = {
        item["constructor_id"]: item["constructor_name"]
        for item in constructors
    }

    circuit_map = {
        item["circuit_id"]: item["circuit_name"]
        for item in circuits
    }

    first_future_season = (
        max(model_info["training_seasons"]) + 1
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        season = st.number_input(
            "Season",
            min_value=first_future_season,
            value=max(
                first_future_season,
                metadata["latest_season"] + 1,
            ),
            step=1,
        )

    with col2:

        round_number = st.number_input(
            "Round",
            min_value=1,
            max_value=30,
            value=1,
            step=1,
        )

    with col3:

        circuit_options = list(circuit_map)

        default_circuit = (
            circuit_options.index("albert_park")
            if "albert_park" in circuit_options
            else 0
        )

        circuit_id = st.selectbox(
            "Circuit",
            options=circuit_options,
            index=default_circuit,
            format_func=lambda value: circuit_map[value],
        )

    hypothetical = st.checkbox(
        "Hypothetical scenario",
        value=True,
        help=(
            "Use a custom or incomplete race field "
            "for experimentation."
        ),
    )

    st.subheader("Race Participants")

    selected_drivers = st.multiselect(

        "Select drivers",

        options=list(driver_map),

        default=[
            driver_id
            for driver_id in DEFAULT_DRIVERS
            if driver_id in driver_map
        ],

        format_func=lambda value: (
            driver_map[value]["driver_name"]
        ),

        max_selections=30,
    )

    if len(selected_drivers) < 3:

        st.warning(
            "Select at least three drivers."
        )

        return

    records = []

    for index, driver_id in enumerate(
        selected_drivers
    ):

        driver = driver_map[driver_id]

        records.append({

            "driver_id": driver_id,

            "driver_name":
                driver["driver_name"],

            "constructor_id":
                driver["last_known_constructor_id"],

            "grid":
                index + 1,

            "best_qualifying_time":
                round(89.2 + index * 0.2, 2),
        })

    race_df = pd.DataFrame(records)

    st.info(
        "Constructor assignments are based on "
        "historical data. Default qualifying times "
        "are illustrative. Update them before "
        "requesting a real race prediction."
    )

    edited_df = st.data_editor(

        race_df,

        hide_index=True,

        width="stretch",

        disabled=[
            "driver_id",
            "driver_name",
        ],

        column_config={

            "driver_id": None,

            "driver_name":
                st.column_config.TextColumn(
                    "Driver"
                ),

            "constructor_id":
                st.column_config.SelectboxColumn(

                    "Constructor ID",

                    options=list(constructor_map),

                    required=True,
                ),

            "grid":
                st.column_config.NumberColumn(

                    "Starting Grid",

                    min_value=0,

                    max_value=30,

                    step=1,

                    required=True,
                ),

            "best_qualifying_time":
                st.column_config.NumberColumn(

                    "Qualifying Time (s)",

                    min_value=0.001,

                    format="%.3f",

                    required=False,
                ),
        },

        key=(
            "race_editor_v2_"
            + "|".join(selected_drivers)
        ),
    )

    st.caption(
        "Grid 0 represents a pit lane start. "
        "Leave qualifying time empty if unavailable."
    )

    full_field_confirmed = False

    if not hypothetical:

        full_field_confirmed = st.checkbox(

            "I confirm that all official race "
            "participants are included.",

            value=False,
        )

    participants = []

    for row in edited_df.itertuples(index=False):

        if pd.isna(row.grid):

            st.error(
                "Every participant must have "
                "a starting grid."
            )

            return

        if pd.isna(row.constructor_id):

            st.error(
                "Every participant must have "
                "a constructor."
            )

            return

        participants.append({

            "driver_id": row.driver_id,

            "driver_name": row.driver_name,

            "constructor_id": row.constructor_id,

            "grid": int(row.grid),

            "best_qualifying_time": (

                None

                if pd.isna(
                    row.best_qualifying_time
                )

                else float(
                    row.best_qualifying_time
                )
            ),
        })

    payload = {

        "season": int(season),

        "round_number": int(round_number),

        "circuit_id": circuit_id,

        "hypothetical": hypothetical,

        "full_field_confirmed":
            full_field_confirmed,

        "participants": participants,
    }

    # ----------------------------------------------
    # INPUT VALIDATION
    # ----------------------------------------------

    if st.button(

        "Predict Race Results",

        type="primary",

        width="stretch",
    ):

        st.session_state.pop(
            "prediction_result_v2",
            None,
        )

        st.session_state.pop(
            "prediction_payload_v2",
            None,
        )

        positive_grids = [

            participant["grid"]

            for participant in participants

            if participant["grid"] > 0
        ]

        if len(positive_grids) != len(
            set(positive_grids)
        ):

            st.error(
                "Duplicate positive starting grid "
                "positions are not allowed."
            )

            return

        if (
            not hypothetical
            and not full_field_confirmed
        ):

            st.error(
                "Confirm the full race field "
                "or enable hypothetical mode."
            )

            return

        try:

            with st.spinner(
                "Generating race predictions..."
            ):

                result = predict_race(payload)

            st.session_state[
                "prediction_result_v2"
            ] = result

            st.session_state[
                "prediction_payload_v2"
            ] = payload

        except (
            requests.RequestException,
            ValueError,
        ) as error:

            st.error(f"Prediction failed: {error}")

            return

    # ----------------------------------------------
    # DISPLAY SAVED RESULTS
    # ----------------------------------------------

    result = st.session_state.get(
        "prediction_result_v2"
    )

    saved_payload = st.session_state.get(
        "prediction_payload_v2"
    )

    if result is None:
        return

    if saved_payload != payload:

        st.info(
            "Race inputs have changed. "
            "Run a new prediction."
        )

        return

    render_prediction_results(result)


# ==================================================
# 4. PREDICTION RESULTS
# ==================================================

def render_prediction_results(result):

    st.divider()

    st.subheader("Prediction Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Model",
        result["model_name"],
    )

    col2.metric(
        "Participants",
        result["total_participants"],
    )

    col3.metric(
        "Model Version",
        result["model_version"],
    )

    if result["hypothetical"]:

        st.info(
            "These results represent "
            "a hypothetical scenario."
        )

    st.subheader("Podium Candidates")

    columns = st.columns(3)

    for column, driver in zip(

        columns,

        result["podium_candidates"],
    ):

        with column:

            st.metric(

                f"Rank {driver['prediction_rank']}",

                f"{driver['prediction_score']:.2%}",
            )

            st.markdown(
                f"**{driver['driver_name']}**"
            )

            st.caption(
                f"Grid: {driver['grid']}"
            )

    st.caption(
        "Ranks represent model score order, "
        "not exact finishing positions."
    )

    rankings = pd.DataFrame(
        result["driver_rankings"]
    )

    rankings["score_percentage"] = (
        rankings["prediction_score"] * 100
    )

    st.subheader("Full Race Ranking")

    display_df = rankings[

        [
            "prediction_rank",
            "driver_name",
            "constructor_id",
            "grid",
            "best_qualifying_time",
            "qualifying_rank",
            "score_percentage",
            "podium_candidate",
        ]

    ].rename(columns={

        "prediction_rank": "Rank",

        "driver_name": "Driver",

        "constructor_id": "Constructor",

        "grid": "Grid",

        "best_qualifying_time":
            "Qualifying Time (s)",

        "qualifying_rank": "Qualifying Rank",

        "score_percentage": "Model Score (%)",

        "podium_candidate": "Podium Candidate",
    })

    st.dataframe(

        display_df,

        hide_index=True,

        width="stretch",

        column_config={

            "Model Score (%)":
                st.column_config.ProgressColumn(

                    "Model Score (%)",

                    min_value=0,

                    max_value=100,

                    format="%.2f%%",
                ),

            "Qualifying Time (s)":
                st.column_config.NumberColumn(
                    format="%.3f"
                ),
        },
    )

    st.subheader("Prediction Score Distribution")

    chart_df = display_df[
        ["Driver", "Model Score (%)"]
    ]

    st.bar_chart(

        chart_df,

        x="Driver",

        y="Model Score (%)",

        horizontal=True,

        sort=False,
    )

    if result["warnings"]:

        st.subheader("Data Quality Warnings")

        for warning in result["warnings"]:

            st.warning(warning)

    st.caption(result["disclaimer"])

    csv_data = display_df.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(

        label="Download Predictions (CSV)",

        data=csv_data,

        file_name=(
            f"f1_predictions_"
            f"{result['season']}_"
            f"round_{result['round']}.csv"
        ),

        mime="text/csv",
    )


# ==================================================
# 5. MODEL PERFORMANCE
# ==================================================

def render_model_performance(model_info):

    st.header("Model Performance")

    evaluation = model_info[
        "historical_evaluation"
    ]

    st.caption(
        evaluation["evaluation_type"]
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(

        "Precision@3",

        f"{evaluation['precision_at_3']:.2%}",
    )

    col2.metric(

        "Exact Podium Match",

        f"{evaluation['exact_podium_match']:.2%}",
    )

    col3.metric(

        "Average Podium Hits",

        f"{evaluation['average_podium_hits']:.3f}",
    )

    col4.metric(

        "Baseline Improvement",

        f"+{evaluation['improvement_vs_baseline_pp']:.2f} pp",
    )

    st.subheader("Model vs. Grid Baseline")

    comparison = pd.DataFrame({

        "Strategy": [

            "Logistic Regression V2",

            "Grid Baseline",
        ],

        "Precision@3 (%)": [

            evaluation["precision_at_3"] * 100,

            evaluation["baseline_precision_at_3"] * 100,
        ],
    })

    st.bar_chart(

        comparison,

        x="Strategy",

        y="Precision@3 (%)",

        horizontal=True,

        sort=False,
    )

    st.subheader("Statistical Validation")

    col1, col2 = st.columns(2)

    col1.metric(

        "Permutation p-value",

        f"{evaluation['permutation_p_value']:.5f}",
    )

    col2.metric(

        "Sign test p-value",

        f"{evaluation['sign_test_p_value']:.5f}",
    )

    lower, upper = evaluation[
        "confidence_interval_95_pp"
    ]

    st.write(

        f"95% bootstrap confidence interval "
        f"for improvement: "
        f"[{lower:.2f}, {upper:.2f}] "
        f"percentage points."
    )

    st.info(
        "These are exploratory retrospective results. "
        "The p-values are unadjusted for multiple "
        "comparisons."
    )

    st.subheader("Evaluation Methodology")

    st.write(
        "**Method:**",
        evaluation["method"],
    )

    st.write(
        "**Test seasons:**",
        ", ".join(
            map(str, evaluation["test_seasons"])
        ),
    )

    st.write(
        "**Test races:**",
        evaluation["test_races"],
    )

    st.subheader("Model Features")

    feature_df = pd.DataFrame({

        "Feature": model_info["features"]
    })

    st.dataframe(

        feature_df,

        hide_index=True,

        width="stretch",
    )

    st.subheader("Model Limitations")

    for limitation in model_info["limitations"]:

        st.warning(limitation)

    with st.expander("Full Model Configuration"):

        st.json(model_info)


# ==================================================
# 6. DATA OVERVIEW
# ==================================================

def render_data_overview(
    metadata,
    drivers,
    constructors,
    circuits,
):

    st.header("Data Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Records",
        f"{metadata['total_records']:,}",
    )

    col2.metric(
        "Historical Races",
        metadata["total_races"],
    )

    col3.metric(
        "Drivers",
        metadata["total_drivers"],
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "Constructors",
        metadata["total_constructors"],
    )

    col5.metric(
        "Circuits",
        metadata["total_circuits"],
    )

    col6.metric(
        "Latest Season",
        metadata["latest_season"],
    )

    st.subheader("Latest Historical Race")

    st.write(
        f"{metadata['latest_race']} — "
        f"Season {metadata['latest_season']}, "
        f"Round {metadata['latest_round']}"
    )

    st.caption(
        "Reference data is historical and does not "
        "represent a verified future race calendar."
    )

    with st.expander("Historical Drivers"):

        st.dataframe(

            pd.DataFrame(drivers),

            hide_index=True,

            width="stretch",
        )

    with st.expander("Historical Constructors"):

        st.dataframe(

            pd.DataFrame(constructors),

            hide_index=True,

            width="stretch",
        )

    with st.expander("Historical Circuits"):

        st.dataframe(

            pd.DataFrame(circuits),

            hide_index=True,

            width="stretch",
        )


# ==================================================
# 7. MAIN APPLICATION
# ==================================================

def main():

    st.set_page_config(

        page_title="F1 Race Result Predictor V2",

        page_icon="\U0001F3CE",

        layout="wide",
    )

    st.title("F1 Race Result Predictor V2")

    st.caption(
        "Data Engineering | Machine Learning | "
        "Race Analytics"
    )

    with st.sidebar:

        st.header("System Information")

        st.write("API:", API_URL)

        if st.button("Refresh API Data"):

            st.cache_data.clear()

            st.session_state.pop(
                "prediction_result_v2",
                None,
            )

            st.session_state.pop(
                "prediction_payload_v2",
                None,
            )

            st.rerun()

    try:

        health = get_api_data("/v2/health")

        model_info = get_api_data(
            "/v2/model-info"
        )

        metadata = get_api_data(
            "/v2/data-info"
        )

        drivers, constructors, circuits = (
            load_reference_data()
        )

    except (
        requests.RequestException,
        ValueError,
        KeyError,
    ) as error:

        st.error(
            f"Unable to load API data: {error}"
        )

        st.info(
            "Start FastAPI before opening "
            "the dashboard."
        )

        st.code(
            "uvicorn src.prediction_api:app --reload"
        )

        st.stop()

    with st.sidebar:

        st.success("API data loaded")

        st.write(
            "**Model:**",
            health["model_name"],
        )

        st.write(
            "**Version:**",
            health["model_version"],
        )

        st.write(
            "**Features:**",
            health["feature_count"],
        )

        st.write(
            "**Latest data:**",
            metadata["latest_season"],
        )

        st.caption(
            "Reference data is cached "
            "for up to five minutes."
        )

    prediction_tab, performance_tab, data_tab = (
        st.tabs([

            "Race Prediction",

            "Model Performance",

            "Data Overview",
        ])
    )

    with prediction_tab:

        render_race_prediction(

            drivers,

            constructors,

            circuits,

            metadata,

            model_info,
        )

    with performance_tab:

        render_model_performance(model_info)

    with data_tab:

        render_data_overview(

            metadata,

            drivers,

            constructors,

            circuits,
        )


if __name__ == "__main__":
    main()
