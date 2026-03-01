import streamlit as st
import joblib
import json
import numpy as np
from bs4 import BeautifulSoup
import base64
import streamlit.components.v1 as components
from PIL import Image
import os

model = joblib.load('model5.pkl')
target_s = joblib.load('target5.pkl')
features_s = joblib.load('features5.pkl')


st.title("Heart Disease Identifier")

tab1, tab2, tab3 = st.tabs(["🔍 Prediction", "📊 Graphs", "📖 Model Explanation"])

with tab1:
    st.header("Predict heart disease")
    st.write("Enter measurements to predict the disease:")

    user_input = []
    for feature in features_s:
      if feature == "Sex":
        value = st.number_input(
            "sex (0 = female, 1 = male)",
            min_value=0,
            max_value=1,
            step=1,
        )
      elif feature == "ChestPainType":
        value = st.number_input(
            "ChestPainType (chest pain type: 0–3)",
            min_value=0,
            max_value=3,
            step=1,
        )
      elif feature == "RestingECG":
        value = st.number_input(
            "RestingECG (Resting ecg: 0–1)",
            min_value=0,
            max_value=1,
            step=1,
        )
      elif feature == "ST_Slope":
        value = st.number_input(
            "ST_Slope (slope: 0–2)",
            min_value=0,
            max_value=2,
            step=1,
        )
      elif feature == "ExerciseAngina":
        value = st.number_input(
            "ExerciseAngina (excercise: 0–1)",
            min_value=0,
            max_value=1,
            step=1,
        )  
      elif feature == "RestingBP":
        value = st.number_input(
            "RestingBP",
            min_value=90,
            max_value=200,
            step=10,
        )
      elif feature == "Cholesterol":
        value = st.number_input(
            "Cholesterol",
            min_value=0,
            max_value=500,
            step=50,
        ) 
      elif feature == "MaxHR":
        value = st.number_input(
            "MaxHR",
            min_value=80,
            max_value=200,
            step=20,
        )
      elif feature == "Age":
        value = st.number_input(
            "Age",
            min_value=10,
            max_value=110,
            step=1,
        )                  
      else:
        value = st.number_input(f"{feature}", step=0.5, format="%.4f")



      user_input.append(value)
    if st.button("Predict"):
        input_array = np.array(user_input).reshape(1, -1)
        pred = model.predict(input_array)[0]
        pred_target = target_s[int(pred)]
        st.success(f"Predicted Disease: **{pred_target}**")

        image_path = "heart_images/"    
        if pred_target == 0:
            img = Image.open(os.path.join(image_path, "healthy.jpg"))
        elif pred_target == 1:
            img = Image.open(os.path.join(image_path, "healthy.jpg"))

        st.image(img, caption=f"Heart Diseased: {pred_target}", use_container_width=True)
with tab2:
    st.header("Data Analysis (EDA)")

    with open("model5C.html", "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "html.parser")

    
    for img_tag in soup.find_all("img"):
        src = img_tag.get("src", "")
        if src.startswith("data:image"):
            base64_data = src.split(",")[1]
            image_bytes = base64.b64decode(base64_data)
            st.image(image_bytes, use_container_width=True)  


with tab3:
    st.header("Model Explanation and Summary")
    st.markdown("""

### Explanation of the Columns in the Dataset:

- **target**: This is the main column we want to predict.  
  It tells us if the person has heart disease or not.  
  It is mapped to numbers like this:
    - **0**: The person does **not** have heart disease  
    - **1**: The person **has** heart disease  

These other columns are the information used to help the model decide:

- **age**: The age of the person  
- **sex**: Gender (0 = female, 1 = male)  
- **cp**: Type of chest pain (0–3)  
- **trestbps**: Resting blood pressure  
- **chol**: Cholesterol level  
- **fbs**: Fasting blood sugar  
- **restecg**: Resting ECG results  
- **thalach**: Maximum heart rate achieved  
- **exang**: Exercise-induced chest pain (0 = no, 1 = yes)  
- **oldpeak**: ST depression caused by exercise  
- **slope**: Slope of the ST segment (0–2)  
- **ca**: Number of major vessels  
- **thal**: Type of thalassemia  

### Step-by-Step Data Preprocessing:

- **Step 1**: Select the important columns from the dataset.  
  These include age, blood pressure, cholesterol, heart rate, chest pain type, etc.

- **Step 2**: Clean the data so it has the right format.  
  Categorical columns like *cp*, *slope*, and *thal* are changed into numbers that the model can understand.

- **Step 3**: Split the data into training and testing groups.  
  The training group teaches the model, and the testing group checks how good the model is.

### Model Training:

- A **Decision Tree** model is used.  
  It learns patterns from the data — for example, people with high cholesterol and low heart rate might have a higher chance of disease.

### How the Prediction Works:

- When the user enters the values for a new person, these numbers are sent into the Decision Tree model.
- The model then predicts whether the person:
  - **0** → does not have heart disease  
  - **1** → has heart disease  

### Model Accuracy and Performance:

- The accuracy score shows how well the model predicts the test data.
- The **confusion matrix** helps you see how many predictions were correct and how many were wrong.

""")


    