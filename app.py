import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Streamlit app
st.set_page_config(page_title="Interactive Data Dashboard", layout="wide")
st.title("Interactive Data Dashboard")

# File uploader
uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

if uploaded_file is not None:
    df = load_data(uploaded_file)

    # Dataset overview
    st.subheader("Dataset preview")
    st.dataframe(df.head())

    st.subheader("Dataset Info")
    st.write("Shape of data:", df.shape)
    st.write(df.dtypes)

    # Summary statistics
    st.subheader("Summary Statistics")
    st.write(df.describe(include="all"))

    # Data cleaning
    st.subheader("Handle Missing Values")
    missing_cols = df.columns[df.isnull().any()].tolist()
    if missing_cols:
        choice = st.radio(
            "Choose how to handle missing values:",
            ["Do nothing", "Drop rows", "Fill with mean", "Fill with median"]
        )
        if choice == "Drop rows":
            df = df.dropna()
        elif choice == "Fill with mean":
            df = df.fillna(df.mean(numeric_only=True))
        elif choice == "Fill with median":
            df = df.fillna(df.median(numeric_only=True))

    # Filtering
    st.subheader("Filter data")
    filter_col = st.selectbox("Select a column to filter", options=df.columns)
    if pd.api.types.is_numeric_dtype(df[filter_col]):
        min_val, max_val = st.slider(
            "Select range",
            float(df[filter_col].min()),
            float(df[filter_col].max()),
            (float(df[filter_col].min()), float(df[filter_col].max()))
        )
        df = df[(df[filter_col] >= min_val) & (df[filter_col] <= max_val)]
    else:
        selected_values = st.multiselect("Select values", df[filter_col].unique())
        if selected_values:
            df = df[df[filter_col].isin(selected_values)]

    # GroupBy Aggregations
    st.subheader("Group & Aggregate")
    group_col = st.selectbox("Select column to group by", options=df.columns)
    agg_col = st.selectbox("Select column to aggregate", options=df.columns)
    agg_func = st.selectbox("Select aggregation function", ["mean", "sum", "count", "max", "min"])
    grouped = df.groupby(group_col)[agg_col].agg(agg_func).reset_index()
    st.dataframe(grouped)

    # Visualizations
    st.subheader("Visualization")
    all_columns = df.columns.tolist()

    x_axis = st.selectbox("Select X-axis", options=all_columns)
    y_axis = st.selectbox("Select Y-axis (for applicable charts)", options=[None] + all_columns)

    chart_type = st.selectbox(
        "Select Chart Type",
        ["Scatter Plot", "Histogram", "Box Plot", "Correlation Heatmap", "Pie Chart", "Time Series"]
    )

    # Generate chart
    if chart_type == "Scatter Plot" and y_axis:
        fig = px.scatter(df, x=x_axis, y=y_axis, title=f"Scatter Plot: {x_axis} vs {y_axis}")
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Histogram":
        fig = px.histogram(df, x=x_axis, title=f"Histogram of {x_axis}")
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Box Plot" and y_axis:
        fig = px.box(df, x=x_axis, y=y_axis, title=f"Box Plot of {y_axis} by {x_axis}")
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Correlation Heatmap":
        corr = df.corr(numeric_only=True)
        fig, ax = plt.subplots()
        sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)
        st.pyplot(fig)

    elif chart_type == "Pie Chart":
        if df[x_axis].nunique() <= 20:  # To avoid clutter
            pie_data = df[x_axis].value_counts().reset_index()
            pie_data.columns = [x_axis, "Count"]
            fig = px.pie(pie_data, names=x_axis, values="Count", title=f"Pie Chart of {x_axis}")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Too many categories for pie chart! Try another column.")

    elif chart_type == "Time Series":
        if pd.api.types.is_datetime64_any_dtype(df[x_axis]) or "date" in x_axis.lower():
            df[x_axis] = pd.to_datetime(df[x_axis], errors="coerce")
            ts_fig = px.line(df, x=x_axis, y=y_axis, title=f"Time Series of {y_axis} over {x_axis}")
            st.plotly_chart(ts_fig, use_container_width=True)
        else:
            st.warning("Please select a date/time column for X-axis.")

    # ---------------- Export Data ----------------
    st.subheader("💾 Download Processed Data")
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download CSV", csv, "processed_data.csv", "text/csv")

# ---------------- ELSE block for no file ----------------
else:
    st.info("👆 Please upload a CSV file to get started.")
