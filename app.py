import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Credit Approval Classifier", layout="wide")
st.title("🏦 Credit Approval Classification Model")

# Load results and model info
with open('model_results.json', 'r') as f:
    model_data = json.load(f)

results = model_data['results']
best_model_name = model_data['best_model']
feature_names = model_data['feature_names']

# Load best model and scaler
with open('best_model.pkl', 'rb') as f:
    best_model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Select Page:", ["Model Comparison", "Make Prediction"])

# Page 1: Model Comparison
if page == "Model Comparison":
    st.header("📊 Classification Model Comparison")
    
    # Create comparison dataframe
    comparison_df = pd.DataFrame(results).T
    comparison_df = comparison_df.sort_values('accuracy', ascending=False)
    
    # Display metrics table
    st.subheader("Model Performance Metrics")
    st.dataframe(comparison_df, use_container_width=True)
    
    # Highlight best model
    st.success(f"🏆 Best Model: **{best_model_name}** with **{model_data['best_accuracy']:.2%}** Accuracy")
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        # Accuracy comparison bar chart
        fig, ax = plt.subplots(figsize=(10, 6))
        models_sorted = comparison_df.sort_values('accuracy', ascending=True)
        colors = ['#2ecc71' if idx == best_model_name else '#3498db' for idx in models_sorted.index]
        ax.barh(models_sorted.index, models_sorted['accuracy'], color=colors)
        ax.set_xlabel('Accuracy', fontsize=12)
        ax.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
        ax.set_xlim(0.7, 1.0)
        for i, v in enumerate(models_sorted['accuracy']):
            ax.text(v - 0.02, i, f'{v:.2%}', va='center', ha='right', fontweight='bold', color='white')
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        # F1-Score comparison
        fig, ax = plt.subplots(figsize=(10, 6))
        models_sorted = comparison_df.sort_values('f1_score', ascending=True)
        colors = ['#2ecc71' if idx == best_model_name else '#e74c3c' for idx in models_sorted.index]
        ax.barh(models_sorted.index, models_sorted['f1_score'], color=colors)
        ax.set_xlabel('F1-Score', fontsize=12)
        ax.set_title('Model F1-Score Comparison', fontsize=14, fontweight='bold')
        ax.set_xlim(0.65, 1.0)
        for i, v in enumerate(models_sorted['f1_score']):
            ax.text(v - 0.02, i, f'{v:.2%}', va='center', ha='right', fontweight='bold', color='white')
        plt.tight_layout()
        st.pyplot(fig)
    
    # Detailed metrics visualization
    col1, col2 = st.columns(2)
    
    with col1:
        fig, ax = plt.subplots(figsize=(10, 6))
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        best_model_metrics = comparison_df.loc[best_model_name, metrics]
        colors_metrics = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6']
        bars = ax.bar(range(len(metrics)), best_model_metrics.values, color=colors_metrics)
        ax.set_xticks(range(len(metrics)))
        ax.set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'], rotation=45)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title(f'Best Model Metrics ({best_model_name})', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 1)
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2%}', ha='center', va='bottom', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        fig, ax = plt.subplots(figsize=(10, 6))
        precision_vals = comparison_df['precision'].values
        recall_vals = comparison_df['recall'].values
        model_names = comparison_df.index.values
        x = np.arange(len(model_names))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, precision_vals, width, label='Precision', color='#3498db')
        bars2 = ax.bar(x + width/2, recall_vals, width, label='Recall', color='#e74c3c')
        
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Precision vs Recall', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=45, ha='right')
        ax.legend()
        ax.set_ylim(0, 1.1)
        
        plt.tight_layout()
        st.pyplot(fig)

# Page 2: Make Prediction
else:
    st.header("🔮 Make a Credit Approval Prediction")
    st.write(f"Using the **{best_model_name}** model (Best Accuracy: {model_data['best_accuracy']:.2%})")
    
    st.subheader("Enter Applicant Information")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        age = st.slider("Age", min_value=18, max_value=80, value=35, step=1)
        credit_score = st.slider("Credit Score", min_value=300, max_value=850, value=650, step=10)
    
    with col2:
        income = st.number_input("Annual Income ($)", min_value=20000, max_value=200000, value=50000, step=1000)
        existing_credit_cards = st.slider("Existing Credit Cards", min_value=0, max_value=10, value=2, step=1)
    
    with col3:
        years_at_job = st.slider("Years at Current Job", min_value=0, max_value=50, value=5, step=1)
        st.write("")
    
    # Prepare input data as DataFrame with correct column order
    input_data = pd.DataFrame({
        'age': [age],
        'income': [income],
        'years_at_job': [years_at_job],
        'credit_score': [credit_score],
        'existing_credit_cards': [existing_credit_cards]
    })
    
    # Ensure columns are in correct order matching training data
    input_data = input_data[feature_names]
    
    # Scale the input (scaler returns numpy array)
    input_scaled = scaler.transform(input_data)
    
    # Make prediction
    if st.button("🎯 Predict Credit Approval", key="predict_btn", use_container_width=True):
        prediction = best_model.predict(input_scaled)[0]
        probability = best_model.predict_proba(input_scaled)[0]
        
        st.divider()
        
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction == 1:
                st.success(f"✅ **APPROVED**")
                confidence = probability[1] * 100
                st.metric("Approval Confidence", f"{confidence:.2f}%")
            else:
                st.error(f"❌ **DENIED**")
                confidence = probability[0] * 100
                st.metric("Denial Confidence", f"{confidence:.2f}%")
        
        with col2:
            # Show probability distribution
            fig, ax = plt.subplots(figsize=(8, 5))
            categories = ['Denied', 'Approved']
            probabilities = [probability[0] * 100, probability[1] * 100]
            colors_pred = ['#e74c3c', '#2ecc71']
            bars = ax.bar(categories, probabilities, color=colors_pred, width=0.6)
            ax.set_ylabel('Probability (%)', fontsize=12)
            ax.set_title('Prediction Probability Distribution', fontsize=14, fontweight='bold')
            ax.set_ylim(0, 100)
            for bar, prob in zip(bars, probabilities):
                ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                       f'{prob:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=14)
            plt.tight_layout()
            st.pyplot(fig)
        
        # Show input summary
        st.divider()
        st.subheader("📋 Applicant Summary")
        summary_df = pd.DataFrame({
            'Feature': ['Age', 'Annual Income', 'Years at Job', 'Credit Score', 'Existing Credit Cards'],
            'Value': [age, income, years_at_job, credit_score, existing_credit_cards]
        })
        st.table(summary_df)

st.divider()
st.markdown("---")
st.markdown("💡 **Model Information**: This app uses 6 different classification algorithms to predict credit approval.")
st.markdown(f"✨ **Best Performer**: {best_model_name} achieved {model_data['best_accuracy']:.2%} accuracy on test data.")
