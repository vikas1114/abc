# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.decomposition import PCA







# --- Page setup
st.set_page_config(page_title="Concrete Strength Prediction", layout="wide")
st.title("Prediction Of Compressive Strength Of Concrete")

# -------------------------
# SIDEBAR SETTINGS (controls)
# -------------------------
st.sidebar.header("⚙ Controls")



csv_file = st.sidebar.file_uploader("Upload CSV (required)", type=["csv"])
na_strings = st.sidebar.text_input("NA values (comma-separated)", value="NA")
na_values = [x.strip() for x in na_strings.split(",") if x.strip()]

impute_choice = st.sidebar.selectbox("Imputation", ["None (drop)", "Mean", "Median", "Most Frequent"])
scale_features = st.sidebar.checkbox("Scale features", value=False)


# Feature engineering toggle
st.sidebar.markdown("---")
st.sidebar.subheader("Feature engineering")
use_engineered = st.sidebar.checkbox("Include engineered features (C/W, C/(agg), w/c, log(age))", value=True)

# Model selection
st.sidebar.markdown("---")
st.sidebar.subheader("ML Model Options")
mode = st.sidebar.radio("Mode", ["Single Model", "Compare Both"])
single_model = None
if mode == "Single Model":
    single_model = st.sidebar.selectbox("Choose model", ["Linear Regression", "Random Forest"])
rf_trees = st.sidebar.slider("Random Forest trees", 50, 500, 200, step=50)

# Require upload
if csv_file is None:
    st.warning("Please upload a CSV file using the sidebar to use the app. No default dataset will be loaded.")
    st.stop()

# -------------------------
# Load CSV (uploaded only)
# -------------------------
@st.cache_data
def load_csv_buffer(buffer, na_vals):
    try:
        return pd.read_csv(buffer, na_values=na_vals)
    except Exception:
        return None

df_raw = load_csv_buffer(csv_file, na_values)
if df_raw is None:
    st.error("Failed to read uploaded CSV. Check file and NA tokens.")
    st.stop()

# keep original for preview
df_original = df_raw.copy()

# -------------------------
# Column mapping to expected features (report)
# -------------------------
def map_columns(df):
    col_map = {}
    for c in df.columns:
        k = c.strip().lower().replace("-", " ").replace("_", " ")
        if "cement" in k and "blast" not in k:
            col_map[c] = "cement"
        elif "slag" in k:
            col_map[c] = "blast_furnace_slag"
        elif "fly" in k and "ash" in k:
            col_map[c] = "fly_ash"
        elif k.strip() == "water" or " water " in k:
            col_map[c] = "water"
        elif "super" in k:
            col_map[c] = "superplasticizer"
        elif "coarse" in k and ("agg" in k or "aggregate" in k):
            col_map[c] = "coarse_aggregate"
        elif "fine" in k and ("agg" in k or "aggregate" in k):
            col_map[c] = "fine_aggregate"
        elif k.strip() == "age" or "days" in k:
            col_map[c] = "age"
        elif "strength" in k or "mpa" in k:
            col_map[c] = "strength"
        else:
            col_map[c] = c
    return df.rename(columns=col_map)

df = map_columns(df_original)

# coerce numeric
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# engineered features
def add_engineered_features(df_in):
    df_e = df_in.copy()
    if "cement" in df_e.columns and "water" in df_e.columns:
        df_e["cement_water_ratio"] = df_e["cement"] / df_e["water"]
    if "cement" in df_e.columns and "fine_aggregate" in df_e.columns and "coarse_aggregate" in df_e.columns:
        df_e["cement_aggregate_ratio"] = df_e["cement"] / (df_e["fine_aggregate"] + df_e["coarse_aggregate"])
    if "water" in df_e.columns and "cement" in df_e.columns:
        df_e["water_cement_ratio"] = df_e["water"] / df_e["cement"].replace({0: np.nan})
    if "age" in df_e.columns:
        df_e["log_age"] = np.log1p(df_e["age"])
    if "cement" in df_e.columns:
        binder_cols = [c for c in ["blast_furnace_slag", "fly_ash"] if c in df_e.columns]
        if binder_cols:
            df_e["cement_share_of_binder"] = df_e["cement"] / (df_e[["cement"] + binder_cols].sum(axis=1).replace({0: np.nan}))
    return df_e

if use_engineered:
    df_proc = add_engineered_features(df)
else:
    df_proc = df.copy()

numeric_cols_proc = df_proc.select_dtypes(include=[np.number]).columns.tolist()
target = "strength" if "strength" in df_proc.columns else (numeric_cols_proc[-1] if numeric_cols_proc else df_proc.columns[-1])

# -------------------------
# Preprocessing helper used in Modeling & Prediction
# -------------------------
def prepare_dataframe(df_in):
    tmp = df_in.copy()
    num_cols_local = tmp.select_dtypes(include=[np.number]).columns.tolist()
    if impute_choice == "None (drop)":
        tmp = tmp.dropna(subset=num_cols_local, how="any")
    else:
        strat = {"Mean":"mean","Median":"median","Most Frequent":"most_frequent"}[impute_choice]
        imputer = SimpleImputer(strategy=strat)
        tmp[num_cols_local] = imputer.fit_transform(tmp[num_cols_local])
    return tmp





# -------------------------
# Tabs
# -------------------------
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs(
    ["Data", "Missing Values", "Histogram", "Boxplots",
     "Correlation", "Scatter vs Target", "Project Visuals",
     "Modeling", "Prediction"]
)




# ---------------------------------------------
# TAB 1 – Data
# ---------------------------------------------
with tab1:
    st.subheader("📂 Dataset Preview (original)")
    st.dataframe(df_original.head(50))
    st.write("**Mapped columns (normalized):**", df.columns.tolist())
    st.write("**Target Column used:**", target)

# ---------------------------------------------
# TAB 2 – Missing Values
# ---------------------------------------------
with tab2:
    st.subheader("🧩 Missing Values Overview")
    miss_counts = df.isna().sum()
    miss_percent = (miss_counts / len(df) * 100).round(2)
    mv_df = pd.DataFrame({"missing_count": miss_counts, "missing_percent": miss_percent})
    st.dataframe(mv_df)

    fig, ax = plt.subplots(figsize=(8, max(3, 0.3 * len(mv_df))))
    sns.barplot(x=mv_df["missing_percent"].values, y=mv_df.index, ax=ax)
    ax.set_xlabel("Missing %")
    ax.set_ylabel("Column")
    st.pyplot(fig)
    plt.close(fig)

# ---------------------------------------------
# TAB 3 – Histogram
# ---------------------------------------------
with tab3:
    st.subheader("📊 Histograms")
    if not numeric_cols_proc:
        st.warning("No numeric columns detected.")
    else:
        sel_cols = st.multiselect(
            "Select numeric columns to plot histograms",
            numeric_cols_proc,
            default=[target] if target in numeric_cols_proc else numeric_cols_proc[:3]
        )
        bins = st.slider("Bins", 10, 200, 30)
        if sel_cols:
            n = len(sel_cols)
            cols = 2 if n > 1 else 1
            rows = (n + cols - 1) // cols
            fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 3*rows))
            axes = np.array(axes).reshape(-1)
            for i, c in enumerate(sel_cols):
                sns.histplot(df_proc[c].dropna(), bins=bins, kde=True, ax=axes[i])
                axes[i].set_title(c)
            for j in range(i+1, len(axes)):
                axes[j].axis("off")
            st.pyplot(fig)
            plt.close(fig)

# ---------------------------------------------
# TAB 4 – Boxplots (supports multiple columns; removed outlier display)
# ---------------------------------------------
with tab4:
    st.subheader("📦 Boxplots (single or multiple columns)")

    if not numeric_cols_proc:
        st.warning("No numeric columns detected.")
    else:
        sel_cols = st.multiselect(
            "Select one or more numeric columns for boxplot",
            numeric_cols_proc,
            default=[target] if target in numeric_cols_proc else numeric_cols_proc[:3]
        )

        if not sel_cols:
            st.info("Select at least one column to display boxplot(s).")
        else:
            # Plot vertical boxplots side-by-side
            fig_width = max(6, 1.2 * len(sel_cols))
            fig, ax = plt.subplots(figsize=(fig_width, 5))
            sns.boxplot(data=df_proc[sel_cols].dropna(), orient="v", ax=ax)
            ax.set_title("Boxplot of selected columns")
            ax.set_ylabel("")
            ax.set_xlabel("")
            ax.tick_params(axis='x', rotation=45)
            st.pyplot(fig)
            plt.close(fig)






# ---------------------------------------------
# TAB 5 – Correlation
# ---------------------------------------------
with tab5:
    st.subheader("🔥 Correlation Heatmap")
    if len(numeric_cols_proc) < 2:
        st.warning("Not enough numeric columns for correlation.")
    else:
        corr = df_proc[numeric_cols_proc].corr()
        fig, ax = plt.subplots(figsize=(10,6))
        sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
        st.pyplot(fig)
        plt.close(fig)

# ---------------------------------------------
# TAB 6 – Scatter vs Target (sampling + fit)
# ---------------------------------------------
with tab6:
    st.subheader("📉 Scatterplot vs Target")
    features_for_scatter = [c for c in numeric_cols_proc if c != target]
    if not features_for_scatter:
        st.warning("No numeric features available to plot against target.")
    else:
        feature = st.selectbox("Feature (x-axis)", features_for_scatter, key="scatter_feat")

        st.write("Scatter plot options:")
        available_points = int(df_proc[[feature, target]].dropna().shape[0])
        sample_default = min(500, available_points)
        sample_size = st.slider("Number of points to plot (sample). Set 0 for all", 0, max(available_points, 1), sample_default, step=50)
        show_fit = st.checkbox("Show linear fit line (regression)", value=True)
        marker_size = st.slider("Marker size", 10, 80, 30)

        scatter_df = df_proc[[feature, target]].dropna()
        if scatter_df.empty:
            st.warning("No valid pairs to plot (check for NaNs).")
        else:
            if sample_size > 0 and sample_size < len(scatter_df):
                scatter_df = scatter_df.sample(sample_size, random_state=42)
            fig, ax = plt.subplots(figsize=(7,5))
            ax.scatter(scatter_df[feature], scatter_df[target], alpha=0.6, s=marker_size, edgecolor='w', linewidth=0.2)
            ax.set_xlabel(feature)
            ax.set_ylabel(target)
            ax.set_title(f"{feature} vs {target} (n={len(scatter_df)})")

            if show_fit:
                try:
                    coef = np.polyfit(scatter_df[feature], scatter_df[target], 1)
                    xp = np.linspace(scatter_df[feature].min(), scatter_df[feature].max(), 100)
                    ax.plot(xp, np.polyval(coef, xp), color="red", linestyle="--", label=f"fit: y={coef[0]:.4f}x+{coef[1]:.2f}")
                    ax.legend()
                except Exception:
                    pass

            st.pyplot(fig)
            plt.close(fig)

        # show Pearson correlation
        if not df_proc[[feature, target]].dropna().empty:
            corr_val = df_proc[[feature, target]].dropna().corr().iloc[0,1]
            st.markdown(f"**Pearson correlation ({feature}, {target}):** {corr_val:.3f}")
            st.markdown(f"Plotted points: {len(scatter_df)} (set sample to 0 to plot all)")

# ---------------------------------------------
# TAB 7 – Project Visuals
# ---------------------------------------------
with tab7:
    st.subheader("📊 Project-specific Visualizations (includes engineered features)")
    st.markdown("**Report features included:** cement, blast furnace slag, fly ash, water, superplasticizer, coarse aggregate, fine aggregate, age, strength.")

    # Cement/Water
    if "cement_water_ratio" in df_proc.columns:
        st.markdown("### Cement / Water ratio")
        fig, ax = plt.subplots(figsize=(8,4))
        sns.histplot(df_proc["cement_water_ratio"].dropna(), kde=True, ax=ax)
        ax.set_xlabel("cement / water")
        st.pyplot(fig); plt.close(fig)

    # Cement / (agg)
    if "cement_aggregate_ratio" in df_proc.columns:
        st.markdown("### Cement / (Fine+Coarse) vs Strength")
        fig, ax = plt.subplots(figsize=(7,4))
        sns.scatterplot(x=df_proc["cement_aggregate_ratio"], y=df_proc[target], alpha=0.6, ax=ax)
        st.pyplot(fig); plt.close(fig)

    # water/cement
    if "water_cement_ratio" in df_proc.columns:
        st.markdown("### Water / Cement ratio")
        fig, ax = plt.subplots(figsize=(8,4))
        sns.histplot(df_proc["water_cement_ratio"].dropna(), kde=True, ax=ax)
        st.pyplot(fig); plt.close(fig)

    # log(age)
    if "log_age" in df_proc.columns:
        st.markdown("### log(age) vs Strength")
        fig, ax = plt.subplots(figsize=(7,4))
        sns.scatterplot(x=df_proc["log_age"], y=df_proc[target], alpha=0.6, ax=ax)
        st.pyplot(fig); plt.close(fig)

    # cement share of binder
    if "cement_share_of_binder" in df_proc.columns:
        st.markdown("### Cement share of binder")
        fig, ax = plt.subplots(figsize=(8,4))
        sns.histplot(df_proc["cement_share_of_binder"].dropna(), kde=True, ax=ax)
        st.pyplot(fig); plt.close(fig)

    # PCA scree (optional)
    st.markdown("### PCA scree (numeric features)")
    if len(numeric_cols_proc) >= 2:
        num_df = df_proc[numeric_cols_proc].copy()
        imputer = SimpleImputer(strategy="median")
        num_imp = pd.DataFrame(imputer.fit_transform(num_df), columns=num_df.columns)
        scaler = StandardScaler()
        num_scaled = scaler.fit_transform(num_imp)
        pca = PCA()
        pca.fit(num_scaled)
        var_ratio = pca.explained_variance_ratio_
        fig, ax = plt.subplots(figsize=(8,4))
        ax.plot(np.cumsum(var_ratio), marker="o")
        ax.set_xlabel("Number of components")
        ax.set_ylabel("Cumulative explained variance")
        ax.set_ylim(0,1.05)
        st.pyplot(fig); plt.close(fig)
    else:
        st.info("Not enough numeric columns for PCA.")

# ---------------------------------------------
# TAB 8 – Modeling (performance table when both models selected)
# ---------------------------------------------
with tab8:
    st.subheader("⚙ Model Training & Performance")

    df_clean = prepare_dataframe(df_proc)

    if target not in df_clean.columns:
        st.error(f"Target `{target}` missing after preprocessing.")
    else:
        X = df_clean.drop(columns=[target]).select_dtypes(include=[np.number])
        y = df_clean[target]

        if X.shape[1] == 0 or X.shape[0] < 5:
            st.error("Not enough numeric data/rows for modeling after preprocessing.")
        else:
            if scale_features:
                scaler = StandardScaler()
                X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
            else:
                X_scaled = X.copy()

            X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

            models_trained = {}
            preds = {}
            metrics = {}

            # Linear Regression
            train_lr = (mode == "Compare Both") or (mode == "Single Model" and single_model == "Linear Regression")
            if train_lr:
                lr = LinearRegression()
                lr.fit(X_train, y_train)
                yhat_lr = lr.predict(X_test)
                preds["Linear Regression"] = yhat_lr
                metrics["Linear Regression"] = {"R2": r2_score(y_test, yhat_lr), "RMSE": mean_squared_error(y_test, yhat_lr) ** 0.5}
                models_trained["Linear Regression"] = lr

            # Random Forest
            train_rf = (mode == "Compare Both") or (mode == "Single Model" and single_model == "Random Forest")
            if train_rf:
                rf = RandomForestRegressor(n_estimators=rf_trees, random_state=42)
                rf.fit(X_train, y_train)
                yhat_rf = rf.predict(X_test)
                preds["Random Forest"] = yhat_rf
                metrics["Random Forest"] = {"R2": r2_score(y_test, yhat_rf), "RMSE": mean_squared_error(y_test, yhat_rf) ** 0.5}
                models_trained["Random Forest"] = rf

            # Performance table when both models selected
            if len(metrics) == 2:
                perf_df = pd.DataFrame(metrics).T.reset_index().rename(columns={"index":"Model"})
                st.subheader("Model performance (comparison)")
                st.dataframe(perf_df.style.format({"R2": "{:.4f}", "RMSE": "{:.4f}"}))
            else:
                for mname, mmetrics in metrics.items():
                    st.subheader(f"{mname} performance")
                    st.write(f"R²: {mmetrics['R2']:.4f}")
                    st.write(f"RMSE: {mmetrics['RMSE']:.4f}")

            # Actual vs Predicted plots (each model)
            st.subheader("Actual vs Predicted (per model)")
            if preds:
                n_models = len(preds)
                fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
                if n_models == 1:
                    axes = [axes]
                for i, (mname, yhat) in enumerate(preds.items()):
                    axes[i].scatter(y_test, yhat, alpha=0.6)
                    axes[i].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
                    axes[i].set_title(f"{mname}: Actual vs Pred")
                    axes[i].set_xlabel("Actual")
                    axes[i].set_ylabel("Predicted")
                st.pyplot(fig)
                plt.close(fig)

            # Residual plots (hist + residual vs predicted) per model
            st.subheader("Residual plots (per model)")
            if preds:
                rows = len(preds)
                fig, axes = plt.subplots(rows, 2, figsize=(12, 4*rows))
                if rows == 1:
                    axes = np.array([axes])
                for i, (mname, yhat) in enumerate(preds.items()):
                    res = y_test - yhat
                    sns.histplot(res, kde=True, ax=axes[i,0])
                    axes[i,0].set_title(f"{mname} residuals distribution")
                    axes[i,1].scatter(yhat, res, alpha=0.6)
                    axes[i,1].axhline(0, color="r", ls="--")
                    axes[i,1].set_title(f"{mname} residuals vs predicted")
                    axes[i,1].set_xlabel("Predicted")
                    axes[i,1].set_ylabel("Residual")
                st.pyplot(fig)
                plt.close(fig)

            # Feature importance (RF)
            if "Random Forest" in models_trained:
                st.subheader("Feature importance (Random Forest)")
                rf_model = models_trained["Random Forest"]
                fi = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)
                fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(fi))))
                sns.barplot(x=fi.values, y=fi.index, ax=ax)
                ax.set_title("Random Forest feature importances")
                st.pyplot(fig)
                plt.close(fig)

# ---------------------------------------------
# TAB 9 – Prediction
# ---------------------------------------------
with tab9:
    st.subheader("🧮 Prediction")

    df_clean = prepare_dataframe(df_proc)
    if target not in df_clean.columns:
        st.error(f"Target `{target}` missing after preprocessing.")
    else:
        X = df_clean.drop(columns=[target]).select_dtypes(include=[np.number])
        y = df_clean[target]

        if X.shape[0] < 1:
            st.error("No data available for training the prediction models.")
        else:
            # train models on full cleaned data
            if scale_features:
                scaler_pred = StandardScaler()
                X_fit = pd.DataFrame(scaler_pred.fit_transform(X), columns=X.columns)
                lr_pred = LinearRegression().fit(X_fit, y)
                rf_pred = RandomForestRegressor(n_estimators=rf_trees, random_state=42).fit(X_fit, y)
            else:
                lr_pred = LinearRegression().fit(X, y)
                rf_pred = RandomForestRegressor(n_estimators=rf_trees, random_state=42).fit(X, y)

            st.write("Enter values for features:")
            input_vals = []
            for c in X.columns:
                default_val = float(X[c].mean()) if not X[c].isnull().all() else 0.0
                inp = st.number_input(c, value=default_val, key=f"pred_{c}")
                input_vals.append(inp)

            input_df = pd.DataFrame([input_vals], columns=X.columns)
            if scale_features:
                input_df = pd.DataFrame(scaler_pred.transform(input_df), columns=X.columns)

            if st.button("Predict"):
                if mode == "Single Model":
                    if single_model == "Linear Regression":
                        p = lr_pred.predict(input_df)[0]
                    else:
                        p = rf_pred.predict(input_df)[0]
                    st.success(f"Prediction: **{p:.3f}**")
                else:
                    st.success(f"Linear Regression: **{lr_pred.predict(input_df)[0]:.3f}**")
                    st.success(f"Random Forest: **{rf_pred.predict(input_df)[0]:.3f}**")
