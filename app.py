import pandas as pd
import streamlit as st

from autotab.profiling import profile_dataset
from autotab.compare import compare_models
from autotab.explain import feature_importance

st.title("Autotab")
st.write("AutoML for tabula data: upload a CSV and pick the column to predict")

uploaded = st.file_uploader("Choose a CSV file", type="csv")

if uploaded is not None:
    df = pd.read_csv(uploaded)
    st.subheader("Data preview")
    st.dataframe(df.head())
    target = st.selectbox("Column to predict", df.columns)

    profile = profile_dataset(df, target)
    st.subheader("Dataset profile")
    st.write(f"Rows: {profile['rows']} · Problem type: {profile.get('problem_type', 'unknown')}")
    st.dataframe(pd.DataFrame(profile['columns']).T)

    if st.button("Run analysis"):
        with st.spinner("Comparing models..."):
            ranking = compare_models(df, target)
        st.subheader("Model comparison")
        st.dataframe(ranking)
        st.success(f"Best model: {ranking.iloc[0]['model']}")

        with st.spinner("Computing SHAP values..."):
            importance = feature_importance(df, target)
        st.subheader("Feature importance (SHAP)")
        st.bar_chart(importance.head(10), x="feature", y="importance", horizontal=True)
    