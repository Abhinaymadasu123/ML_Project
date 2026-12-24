
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import io

# 🔧 Page setup
st.set_page_config(page_title="EDA | ObeLytix", layout="wide")

# 🎨 Custom background and font styling
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;500;700&display=swap');

    html, body, [class*="st"] {
        font-family: 'Poppins', sans-serif;
    }

    .stApp {
        background: linear-gradient(to bottom right, #e3f2fd, #fff3e0, #e8f5e9);
        color: #1b263b;
        padding: 0;
        margin: 0;
    }

    .section-title {
        text-align: center;
        font-size: 30px;
        font-weight: 700;
        color: #004d40;
        margin-top: 2rem;
    }

    .info-box {
        border-radius: 12px;
        padding: 20px;
        margin: 20px auto;
        max-width: 900px;
        background-color: #ffffffcc;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.06);
        font-size: 17px;
        line-height: 1.7;
    }

    </style>
""", unsafe_allow_html=True)

# 📌 Load dataset
df = pd.read_csv("E:\Innomatics research labs life\Macchine Learning Project\obeyltix_project\obesity_dataset.csv")  # ✅ Update path if needed

# 🎯 Title
st.markdown('<div class="section-title">📊 ObeLytix - Exploratory Data Analysis</div>', unsafe_allow_html=True)

# 1️⃣ Overview
st.markdown('<div class="section-title">📁 Dataset Overview</div>', unsafe_allow_html=True)
st.write(f"Shape: {df.shape}")
st.dataframe(df.head())

# 2️⃣ Column Descriptions
st.markdown('<div class="section-title">🧾 Column Descriptions</div>', unsafe_allow_html=True)
column_info = {
    "Gender": "Male or Female",
    "Age": "Age in years",
    "Height": "Height in meters",
    "Weight": "Weight in kilograms",
    "family_history": "Family history of being overweight (yes/no)",
    "Hcalorie_food": "High-calorie food consumption (yes/no)",
    "Vegetable_Consuming": "Vegetable intake frequency (1-3)",
    "Meals_Per_day": "Main meals per day",
    "Snacks_Consumption": "Snacking frequency",
    "SMOKE": "Smoker (yes/no)",
    "Water_intake": "Water intake per day (1-3)",
    "Calorie_Monitoring": "Calorie monitoring habit (yes/no)",
    "Physical_Activity": "Physical activity level (0-3)",
    "Tech_usage": "Technology use duration (0-3)",
    "Alcohol_consumption": "Alcohol usage frequency",
    "Transpotation": "Primary transportation method",
    "Condition": "Obesity level (Target)"
}
for col, desc in column_info.items():
    st.markdown(f"- **{col}**: {desc}")

# 3️⃣ Info
st.markdown('<div class="section-title">ℹ️ Dataset Info</div>', unsafe_allow_html=True)
buffer = io.StringIO()
df.info(buf=buffer)
st.text(buffer.getvalue())

# 4️⃣ Describe
st.markdown('<div class="section-title">📐 Summary Statistics</div>', unsafe_allow_html=True)
st.markdown("**Numerical Columns:**")
st.dataframe(df.describe())
st.markdown("**Categorical Columns:**")
st.dataframe(df.describe(include="object"))

# 5️⃣ Missing Values
st.markdown('<div class="section-title">❗ Missing Values</div>', unsafe_allow_html=True)
st.dataframe(df.isnull().sum())

# 6️⃣ Univariate Analysis
st.markdown('<div class="section-title">📈 Univariate Analysis</div>', unsafe_allow_html=True)
uni_col = st.selectbox("Select column for univariate analysis", df.columns)

if df[uni_col].dtype == 'object':
    plot_type = st.radio("Plot Type", ["Bar", "Pie"])
    if plot_type == "Bar":
        fig, ax = plt.subplots()
        sns.countplot(x=df[uni_col], order=df[uni_col].value_counts().index, ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)
    else:
        fig = df[uni_col].value_counts().plot.pie(autopct="%.1f%%", figsize=(6, 6)).figure
        st.pyplot(fig)
else:
    plot_type = st.radio("Plot Type", ["Histogram", "Boxplot", "KDE"])
    fig, ax = plt.subplots()
    if plot_type == "Histogram":
        sns.histplot(df[uni_col], kde=False, ax=ax)
    elif plot_type == "Boxplot":
        sns.boxplot(x=df[uni_col], ax=ax)
    else:
        sns.kdeplot(df[uni_col], fill=True, ax=ax)
    st.pyplot(fig)

# 7️⃣ Bivariate Analysis
st.markdown('<div class="section-title">📉 Bivariate Analysis</div>', unsafe_allow_html=True)
col1 = st.selectbox("X-axis column", df.columns, key="bi1")
col2 = st.selectbox("Y-axis column", df.columns, key="bi2")

if st.button("Generate Bivariate Plot"):
    if df[col1].dtype != 'object' and df[col2].dtype != 'object':
        fig, ax = plt.subplots()
        sns.scatterplot(x=df[col1], y=df[col2], ax=ax)
        st.pyplot(fig)
    elif df[col1].dtype == 'object' and df[col2].dtype == 'object':
        crosstab = pd.crosstab(df[col1], df[col2])
        st.dataframe(crosstab)
        fig, ax = plt.subplots()
        crosstab.plot(kind="bar", stacked=True, ax=ax)
        st.pyplot(fig)
    else:
        cat = col1 if df[col1].dtype == 'object' else col2
        num = col2 if df[col1].dtype == 'object' else col1
        fig, ax = plt.subplots()
        sns.boxplot(x=df[cat], y=df[num], ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)

# 8️⃣ Multivariate Analysis
st.markdown('<div class="section-title">📌 Multivariate Analysis (Heatmap)</div>', unsafe_allow_html=True)
num_cols = df.select_dtypes(include=["int64", "float64"]).columns
if len(num_cols) > 1:
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df[num_cols].corr(), annot=True, cmap="viridis", fmt=".2f", ax=ax)
    st.pyplot(fig)
else:
    st.info("Not enough numerical columns for heatmap.")
