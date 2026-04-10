import streamlit as st
import pandas as pd
import numpy as np
import time
import joblib

st.set_page_config(page_title="IntelliGuard IoV IDS", layout="wide", page_icon="🛡️")

st.title("🛡️ IntelliGuard: Intelligent Intrusion Detection for IoV")
st.markdown("A Machine Learning powered dual-tier hybrid intrusion detection system analyzing vehicular network traffic.")

# Function to load artifacts gracefully
@st.cache_resource
def load_pipeline():
    try:
        t1 = joblib.load('models/tier1_rf.pkl')
        t2 = joblib.load('models/tier2_if.pkl')
        pca = joblib.load('models/pca.pkl')
        features = joblib.load('models/top_features.pkl')
        scaler = joblib.load('models/scaler.pkl')
        return t1, t2, pca, features, scaler
    except Exception as e:
        return None, None, None, None, None

t1_model, t2_model, pca, top_features, scaler = load_pipeline()

if t1_model is None:
    st.warning("Models not found. Please run `python main.py` first to train and generate the pipeline artifacts.")
    st.stop()

# Sidebar config
st.sidebar.header("Hybrid Configuration")
confidence_threshold = st.sidebar.slider("Tier-1 Confidence Threshold", min_value=0.5, max_value=1.0, value=0.85, step=0.01)

st.sidebar.markdown("### Streaming Control")
start_stream = st.sidebar.button("Start Traffic Stream")

metrics_placeholder = st.empty()
chart_placeholder = st.empty()
log_placeholder = st.empty()

# Custom CSS for glowing aesthetics requested in instructions
st.markdown("""
    <style>
    .alert-box {
        padding: 5px;
        background-color: #ff4b4b;
        color: white;
        border-radius: 5px;
        margin-bottom: 5px;
    }
    .status-normal {
        color: #00fa9a;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

if start_stream:
    try:
        sample_data = pd.read_csv('models/sample_traffic.csv')
    except:
        st.error("No sample traffic found. Run `main.py` first.")
        st.stop()
        
    true_labels = sample_data['True_Label']
    X_stream = sample_data.drop(columns=['True_Label'])
    
    st.subheader("Live Network Traffic Monitoring")
    
    logs = []
    normal_count = 0
    attack_count = 0
    tier2_routes = 0
    
    # Chart initialization
    chart_data = pd.DataFrame({'Normal': [0], 'Attack': [0], 'Tier-2 Reroutes': [0]})
    chart = chart_placeholder.line_chart(chart_data)

    for idx, row in X_stream.iterrows():
        # Preprocessing on the fly (simulation)
        # Note: the sample_traffic is before feature selection/PCA to simulate raw feed
        # Though in main we dumped test set which was already min-max scaled, we will just apply PCA here.
        # Actually, in main.py X_test was saved BEFORE drop, so we just use top_features
        row_df = row.to_frame().T
        
        # ensure columns match
        X_top = row_df[top_features]
        
        # PCA
        X_pca = pca.transform(X_top)
        
        # Tier-1 Prediction
        probs = t1_model.predict_proba(X_pca)[0]
        max_prob = np.max(probs)
        pred_class = t1_model.classes_[np.argmax(probs)]
        
        final_decision = pred_class
        routed = False
        
        # Hybrid logic
        if max_prob < confidence_threshold:
            routed = True
            tier2_routes += 1
            t2_pred = t2_model.predict(X_pca)[0]
            final_decision = 'Normal' if t2_pred == 1 else 'Attack'

        # Metrics updates
        if final_decision == 'Attack':
            attack_count += 1
            log_msg = f"<div class='alert-box'>⚠️ [ATTACK DETECTED] Packet {idx} | Confidence: {max_prob:.2f} | Routed to Tier-2: {routed}</div>"
        else:
            normal_count += 1
            log_msg = f"<div style='margin-bottom: 5px;'>✅ <span class='status-normal'>[NORMAL]</span> Packet {idx} | Confidence: {max_prob:.2f} | Routed to Tier-2: {routed}</div>"

        # Update visuals
        with metrics_placeholder.container():
            col1, col2, col3 = st.columns(3)
            col1.metric("Packets Processed", idx + 1)
            col2.metric("Threats Detected", attack_count)
            col3.metric("Tier-2 Reroutes", tier2_routes)

        new_data = pd.DataFrame({
            'Normal': [normal_count], 
            'Attack': [attack_count], 
            'Tier-2 Reroutes': [tier2_routes]
        })
        chart.add_rows(new_data)
        
        logs.insert(0, log_msg)
        if len(logs) > 10:
            logs = logs[:10]
            
        with log_placeholder.container():
            st.markdown("#### System Logs")
            for l in logs:
                st.markdown(l, unsafe_allow_html=True)
                
        time.sleep(0.1) # Simulate real-time delay

    st.success("Stream processing complete.")

else:
    st.info("Awaiting traffic stream to begin... Use sidebar to initiate.")
