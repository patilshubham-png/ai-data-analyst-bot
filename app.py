import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, accuracy_score

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="AI Data Analyst Bot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Data Analyst Bot")
st.write("Upload a CSV or Excel file and perform Data Analysis + Machine Learning")

# =========================
# FILE UPLOAD
# =========================

uploaded_file = st.file_uploader(
    "Upload CSV or Excel File",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:

    try:

        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.success(f"✅ Loaded Successfully : {uploaded_file.name}")

        # =========================
        # DATA PREVIEW
        # =========================

        st.subheader("📊 Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        # =========================
        # KPI CARDS
        # =========================

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Rows", df.shape[0])
        c2.metric("Columns", df.shape[1])
        c3.metric("Missing Values", int(df.isna().sum().sum()))
        c4.metric("Duplicate Rows", int(df.duplicated().sum()))

        # =========================
        # DESCRIPTIVE STATS
        # =========================

        st.subheader("📈 Descriptive Statistics")

        st.dataframe(
            df.describe(include="all").T,
            use_container_width=True
        )

        # =========================
        # DATA QUALITY
        # =========================

        st.subheader("🧹 Data Quality Report")

        quality = pd.DataFrame({
            "Column": df.columns,
            "Datatype": [str(df[col].dtype) for col in df.columns],
            "Missing Values": [df[col].isna().sum() for col in df.columns],
            "Unique Values": [df[col].nunique() for col in df.columns]
        })

        st.dataframe(
            quality,
            use_container_width=True
        )

        # =========================
        # COLUMN LISTS
        # =========================

        numeric_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        # =========================
        # HISTOGRAM
        # =========================

        st.subheader("📊 Histogram")

        if len(numeric_columns) > 0:

            hist_col = st.selectbox(
                "Select Numeric Column",
                numeric_columns
            )

            fig_hist = px.histogram(
                df,
                x=hist_col,
                title=f"Distribution of {hist_col}"
            )

            st.plotly_chart(
                fig_hist,
                use_container_width=True
            )

        # =========================
        # BAR CHART
        # =========================

        st.subheader("📊 Bar Chart")

        if len(df.columns) >= 2 and len(numeric_columns) > 0:

            x_col = st.selectbox(
                "Bar Chart X Axis",
                df.columns,
                key="bar_x"
            )

            y_col = st.selectbox(
                "Bar Chart Y Axis",
                numeric_columns,
                key="bar_y"
            )

            fig_bar = px.bar(
                df,
                x=x_col,
                y=y_col,
                title=f"{y_col} vs {x_col}"
            )

            st.plotly_chart(
                fig_bar,
                use_container_width=True
            )

        # =========================
        # PIE CHART
        # =========================

        st.subheader("🥧 Pie Chart")

        if len(df.columns) >= 2 and len(numeric_columns) > 0:

            pie_cat = st.selectbox(
                "Pie Category Column",
                df.columns,
                key="pie_cat"
            )

            pie_val = st.selectbox(
                "Pie Value Column",
                numeric_columns,
                key="pie_val"
            )

            pie_data = (
                df.groupby(pie_cat)[pie_val]
                .sum()
                .reset_index()
            )

            fig_pie = px.pie(
                pie_data,
                names=pie_cat,
                values=pie_val,
                title=f"{pie_val} by {pie_cat}"
            )

            st.plotly_chart(
                fig_pie,
                use_container_width=True
            )

        # =========================
        # CORRELATION MATRIX
        # =========================

        st.subheader("🔗 Correlation Matrix")

        if len(numeric_columns) > 1:

            corr = df[numeric_columns].corr()

            fig_corr = px.imshow(
                corr,
                text_auto=True,
                color_continuous_scale="RdBu_r"
            )

            st.plotly_chart(
                fig_corr,
                use_container_width=True
            )

        # =========================
        # OUTLIER DETECTION
        # =========================

        st.subheader("📦 Outlier Detection")

        if len(numeric_columns):

            outlier_col = st.selectbox(
                "Select Column",
                numeric_columns,
                key="outlier"
            )

            fig_box = px.box(
                df,
                y=outlier_col,
                title=f"Outliers in {outlier_col}"
            )

            st.plotly_chart(
                fig_box,
                use_container_width=True
            )
	        # =========================
        # K-MEANS CLUSTERING
        # =========================

        st.subheader("🎯 K-Means Clustering")

        if len(numeric_columns) >= 2:

            cluster_x = st.selectbox(
                "Cluster X",
                numeric_columns,
                key="cluster_x"
            )

            cluster_y = st.selectbox(
                "Cluster Y",
                numeric_columns,
                index=1,
                key="cluster_y"
            )

            k = st.slider(
                "Number of Clusters",
                2,
                10,
                3
            )

            cluster_df = df[
                [cluster_x, cluster_y]
            ].dropna()

            if len(cluster_df) > k:

                kmeans = KMeans(
                    n_clusters=k,
                    random_state=42,
                    n_init=10
                )

                cluster_df["Cluster"] = kmeans.fit_predict(
                    cluster_df
                )

                fig_cluster = px.scatter(
                    cluster_df,
                    x=cluster_x,
                    y=cluster_y,
                    color="Cluster",
                    title="K-Means Clustering"
                )

                st.plotly_chart(
                    fig_cluster,
                    use_container_width=True
                )

        # =========================
        # LINEAR REGRESSION
        # =========================

        st.subheader("📈 Linear Regression")

        if len(numeric_columns) >= 2:

            target = st.selectbox(
                "Select Target Column",
                numeric_columns,
                key="lr_target"
            )

            feature_columns = st.multiselect(
                "Select Feature Columns",
                [col for col in numeric_columns if col != target],
                default=[col for col in numeric_columns if col != target][:2]
            )

            if len(feature_columns) > 0:

                X = df[feature_columns].fillna(0)
                y = df[target].fillna(0)

                X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y,
                    test_size=0.2,
                    random_state=42
                )

                model = LinearRegression()

                model.fit(X_train, y_train)

                predictions = model.predict(X_test)

                score = r2_score(y_test, predictions)

                st.success(f"R² Score : {score:.4f}")

                result_df = pd.DataFrame({
                    "Actual": y_test.values,
                    "Predicted": predictions
                })

                fig_lr = px.scatter(
                    result_df,
                    x="Actual",
                    y="Predicted",
                    title="Actual vs Predicted"
                )

                st.plotly_chart(
                    fig_lr,
                    use_container_width=True
                )

                st.subheader("⭐ Feature Importance")

                importance_df = pd.DataFrame({
                    "Feature": feature_columns,
                    "Importance": abs(model.coef_)
                })

                importance_df = importance_df.sort_values(
                    by="Importance",
                    ascending=False
                )

                fig_imp = px.bar(
                    importance_df,
                    x="Feature",
                    y="Importance",
                    color="Importance",
                    title="Feature Importance Ranking"
                )

                st.plotly_chart(
                    fig_imp,
                    use_container_width=True
                )

                st.dataframe(importance_df)

                st.subheader("🏆 Top Features")

                for _, row in importance_df.head(3).iterrows():
                    st.success(
                        f"{row['Feature']} → Importance: {row['Importance']:.4f}"
                    )

        # =========================
        # DECISION TREE
        # =========================

        st.subheader("🌳 Decision Tree Classification")

        if len(numeric_columns) >= 2:

            target_col = st.selectbox(
                "Classification Target",
                numeric_columns,
                key="dt_target"
            )

            temp_df = df.copy()

            temp_df[target_col] = (
                temp_df[target_col]
                > temp_df[target_col].median()
            ).astype(int)

            X = temp_df[
                [c for c in numeric_columns if c != target_col]
            ].fillna(0)

            y = temp_df[target_col]

            if len(X.columns) > 0:

                X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y,
                    test_size=0.2,
                    random_state=42
                )

                clf = DecisionTreeClassifier(
                    random_state=42
                )

                clf.fit(X_train, y_train)

                prediction = clf.predict(X_test)

                accuracy = accuracy_score(
                    y_test,
                    prediction
                )

                st.success(
                    f"Accuracy : {accuracy:.2%}"
                )

                importance_tree = pd.DataFrame({
                    "Feature": X.columns,
                    "Importance": clf.feature_importances_
                })

                fig_tree = px.bar(
                    importance_tree,
                    x="Feature",
                    y="Importance",
                    color="Importance",
                    title="Decision Tree Feature Importance"
                )

                st.plotly_chart(
                    fig_tree,
                    use_container_width=True
                )

        # =========================
        # AUTOMATIC INSIGHTS
        # =========================

        st.subheader("💡 Automatic Insights")

        st.write(f"✅ Total Rows : {df.shape[0]}")
        st.write(f"✅ Total Columns : {df.shape[1]}")
        st.write(f"✅ Missing Values : {df.isna().sum().sum()}")
        st.write(f"✅ Duplicate Rows : {df.duplicated().sum()}")

        for col in numeric_columns:

            st.write(
                f"📌 {col} → Mean = {df[col].mean():.2f} | "
                f"Min = {df[col].min():.2f} | "
                f"Max = {df[col].max():.2f}"
            )

    except Exception as e:

        st.error(
            f"❌ Could not read file : {e}"
        )

else:

    st.info(
        "📂 Upload a CSV or Excel file to start analysis."
    )