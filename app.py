
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Customer Intelligence",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent



@st.cache_data
def load_data():
    return pd.read_csv(
        BASE_DIR / "data/Segmented_Customers.csv"
    )


@st.cache_data
def load_profiles():
    return pd.read_csv(
        BASE_DIR / "data/Cluster_Profiles.csv"
    )


@st.cache_resource
def load_model():
    return joblib.load(
        BASE_DIR / "models/customer_segmentation.pkl"
    )


try:
    df = load_data()
    profiles = load_profiles()
    artifact = load_model()

except FileNotFoundError:
    st.error(
        "Required files are missing. "
        "Run the training notebook first."
    )
    st.stop()


model = artifact["model"]
scaler = artifact["scaler"]
features = artifact["features"]
segment_mapping = artifact["segment_mapping"]



strategies = {
    "Premium Customers":
        "Offer VIP memberships, premium products "
        "and exclusive loyalty rewards.",

    "Potential Customers":
        "Use personalized offers and targeted "
        "product recommendations.",

    "Enthusiastic Shoppers":
        "Provide affordable products, discounts "
        "and reward points.",

    "Regular Customers":
        "Use seasonal offers, cross-selling "
        "and loyalty programs.",

    "Budget-Conscious Customers":
        "Promote value products and economical "
        "product bundles.",

    "Mixed Profile Customers":
        "Analyze customer behaviour further "
        "before designing campaigns."
}


st.sidebar.title("Customer Intelligence")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Customer Analytics",
        "Segment Prediction",
        "Business Insights"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Synent Technologies\n\n"
    "Data Science Internship - Task 6\n\n"
    "Developed by Komal Gawali"
)


if page == "Overview":

    st.title("Customer Segmentation Dashboard")

    st.caption(
        "Customer Behaviour Analysis using "
        "K-Means Clustering"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Customers",
        len(df)
    )

    c2.metric(
        "Total Clusters",
        df["cluster"].nunique()
    )

    c3.metric(
        "Average Income",
        f"${df['annual_income'].mean():.2f}k"
    )

    c4.metric(
        "Average Spending Score",
        f"{df['spending_score'].mean():.2f}"
    )

    st.divider()

    left, right = st.columns([2, 1])

    with left:

        fig = px.scatter(
            df,
            x="annual_income",
            y="spending_score",
            color=df["cluster"].astype(str),
            hover_data=["age", "gender", "segment"],
            title="Customer Segmentation",
            labels={
                "annual_income": "Annual Income (k$)",
                "spending_score": "Spending Score",
                "color": "Cluster"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        fig = px.pie(
            df,
            names="segment",
            hole=0.5,
            title="Customer Segment Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Customer Dataset")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )


elif page == "Customer Analytics":

    st.title("Customer Analytics")

    selected_segments = st.multiselect(
        "Select Customer Segments",
        options=sorted(df["segment"].unique()),
        default=sorted(df["segment"].unique())
    )

    selected_gender = st.multiselect(
        "Select Gender",
        options=sorted(df["gender"].unique()),
        default=sorted(df["gender"].unique())
    )

    filtered_df = df[
        df["segment"].isin(selected_segments)
        & df["gender"].isin(selected_gender)
    ]

    st.metric(
        "Filtered Customers",
        len(filtered_df)
    )

    if filtered_df.empty:

        st.warning("No customers match your filters.")

    else:

        left, right = st.columns(2)

        with left:

            fig = px.histogram(
                filtered_df,
                x="age",
                color="segment",
                title="Customer Age Distribution",
                nbins=15
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:

            fig = px.box(
                filtered_df,
                x="segment",
                y="annual_income",
                color="segment",
                title="Income Distribution"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        fig = px.scatter_3d(
            filtered_df,
            x="age",
            y="annual_income",
            z="spending_score",
            color="segment",
            title="3D Customer Analysis"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            label="Download Filtered Customers",
            data=filtered_df.to_csv(index=False),
            file_name="filtered_customers.csv",
            mime="text/csv"
        )



elif page == "Segment Prediction":

    st.title("Predict Customer Segment")

    st.caption(
        "Enter customer information to identify "
        "the most suitable customer cluster."
    )

    st.write("Model Features:", ", ".join(features))

    with st.form("prediction_form"):

        customer = {}

        if "age" in features:

            customer["age"] = st.number_input(
                "Customer Age",
                min_value=18,
                max_value=100,
                value=30
            )

        customer["annual_income"] = st.number_input(
            "Annual Income (k$)",
            min_value=0.0,
            max_value=1000.0,
            value=60.0
        )

        customer["spending_score"] = st.slider(
            "Spending Score",
            min_value=1,
            max_value=100,
            value=50
        )

        submitted = st.form_submit_button(
            "Predict Customer Segment",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame(
            [customer],
            columns=features
        )

        outside_range = [
            col for col in features
            if customer[col] < df[col].min()
            or customer[col] > df[col].max()
        ]

        if outside_range:

            st.warning(
                "Input is outside the training data "
                "range for: " + ", ".join(outside_range)
            )

        scaled_input = scaler.transform(input_df)

        cluster = int(
            model.predict(scaled_input)[0]
        )

        segment = segment_mapping[cluster]

        st.success(
            f"Predicted Segment: {segment}"
        )

        st.metric(
            "Assigned Cluster",
            cluster
        )

        st.subheader("Recommended Marketing Strategy")

        st.info(
            strategies.get(
                segment,
                "Further customer analysis required."
            )
        )


elif page == "Business Insights":

    st.title("Business Insights & Recommendations")

    st.subheader("Customer Cluster Profiles")

    st.dataframe(
        profiles,
        use_container_width=True,
        hide_index=True
    )

    fig = px.bar(
        profiles,
        x="cluster",
        y="total_customers",
        color="segment",
        title="Customer Population by Cluster"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    fig = px.bar(
        profiles,
        x="segment",
        y="avg_spending_score",
        color="segment",
        title="Average Spending Score by Cluster",
        hover_data=["cluster", "avg_income"]
    )

    fig.update_layout(barmode="group")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Marketing Recommendations")

    for _, row in profiles.iterrows():

        segment = row["segment"]

        with st.expander(
            f"Cluster {row['cluster']} - {segment}"
        ):

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Customers",
                int(row["total_customers"])
            )

            c2.metric(
                "Average Income",
                f"${row['avg_income']:.2f}k"
            )

            c3.metric(
                "Spending Score",
                row["avg_spending_score"]
            )

            st.write(
                strategies.get(
                    segment,
                    "Further analysis required."
                )
            )

    st.download_button(
        label="Download Cluster Report",
        data=profiles.to_csv(index=False),
        file_name="cluster_report.csv",
        mime="text/csv"
    )


st.divider()

st.caption(
    "Developed by Komal Gawali | "
    "Synent Technologies Data Science Internship | "
    "Customer Segmentation using K-Means"
)
