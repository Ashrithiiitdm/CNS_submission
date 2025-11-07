# tcp_syn_dashboard_v2.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, regularizers
from tensorflow.keras.layers import Input, Dense, Dropout, Bidirectional, GRU, MultiHeadAttention, RepeatVector, TimeDistributed, GaussianNoise
import time
import warnings
from tcp_syn_simulator import TCPSYNTrafficSimulator
from sklearn.preprocessing import MinMaxScaler
from collections import deque

warnings.filterwarnings('ignore')

# ====================================================================
# CONFIG
# ====================================================================
ARTIFACTS_PATH = 'pipeline_artifacts.pkl'
IF_MODEL_PATH = 'isolation_forest_model.pkl'
OCSVM_MODEL_PATH = 'oneclass_svm_model.pkl'
AE_MODEL_PATH = 'autoencoder_model.h5'
SUP_MODEL_PATH = 'supervised_hmhsa_classifier.h5'

# ====================================================================
# UTILITY FUNCTIONS
# ====================================================================

def clean_array(X):
    X = np.where(np.isinf(X), np.nan, X)
    col_mean = np.nanmean(X, axis=0)
    inds = np.where(np.isnan(X))
    X[inds] = np.take(col_mean, inds[1])
    return np.nan_to_num(X, nan=0.0)

def windowize(X_scaled, timesteps, input_dim):
    n = len(X_scaled) - timesteps + 1
    if n <= 0:
        raise ValueError(f"Not enough samples. Need at least {timesteps} samples.")
    Xw = np.zeros((n, timesteps, input_dim))
    for i in range(n):
        Xw[i] = X_scaled[i:i+timesteps]
    return Xw

# Attention layers (simplified versions)
class MultiHeadSelfAttention(layers.Layer):
    def __init__(self, d_model, num_heads, **kwargs):
        super().__init__(**kwargs)
        self.mha = MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads, dropout=0.1)
    def call(self, inputs, training=None):
        return self.mha(query=inputs, key=inputs, value=inputs, training=training)

class FBMHALayer(layers.Layer):
    def __init__(self, gru_units, num_heads, dropout_rate=0.5, **kwargs):
        super().__init__(**kwargs)
        self.bi_gru = Bidirectional(GRU(gru_units, return_sequences=True, dropout=dropout_rate), merge_mode='concat')
        self.attn = MultiHeadSelfAttention(d_model=gru_units*2, num_heads=num_heads)
    def call(self, x, training=None):
        h = self.bi_gru(x, training=training)
        a = self.attn(h)
        return a + h

class SBMHALayer(layers.Layer):
    def __init__(self, gru_units, num_heads, dropout_rate=0.5, **kwargs):
        super().__init__(**kwargs)
        self.bi_gru = Bidirectional(GRU(gru_units, return_sequences=True, dropout=dropout_rate), merge_mode='concat')
        self.dense_w = Dense(gru_units*2, activation='tanh')
        self.attn = MultiHeadSelfAttention(d_model=gru_units*2, num_heads=num_heads)
    def call(self, x, training=None):
        h = self.bi_gru(x, training=training)
        u = self.dense_w(h)
        a = self.attn(u)
        return a + h

# ====================================================================
# SIMPLIFIED PREDICTION SYSTEM
# ====================================================================

class SimplifiedTCPSYNDetector:
    def __init__(self, artifacts_path, if_path, ocsvm_path, ae_path, sup_path):
        self.artifacts = joblib.load(artifacts_path)
        self.feature_order = self.artifacts['feature_order']
        self.timesteps = self.artifacts.get('timesteps', 3)
        
        # Load models
        self.if_model = joblib.load(if_path)
        self.ocsvm_model = joblib.load(ocsvm_path)
        
        # Load Keras models with custom objects
        custom_objects = {
            'MultiHeadSelfAttention': MultiHeadSelfAttention,
            'FBMHALayer': FBMHALayer,
            'SBMHALayer': SBMHALayer
        }
        self.ae_model = keras.models.load_model(ae_path, custom_objects=custom_objects)
        self.sup_model = keras.models.load_model(sup_path, custom_objects=custom_objects)
        
        # Initialize packet buffer for windowing
        self.packet_buffer = deque(maxlen=self.timesteps + 5)  # Extra buffer
        self.is_initialized = False
        
    def add_packet_to_buffer(self, packet_df):
        """Add a packet to the buffer and return if we have enough for prediction"""
        # Extract features in correct order
        X = packet_df[self.feature_order].values.astype(float)
        X = clean_array(X)
        
        self.packet_buffer.append({
            'features': X[0],  # Single packet features
            'label': packet_df['Label'].iloc[0]
        })
        
        return len(self.packet_buffer) >= self.timesteps
    
    def predict_current_packet(self):
        """Predict using the current buffer state"""
        if len(self.packet_buffer) < self.timesteps:
            return None
            
        try:
            # Prepare data from buffer
            features_list = [pkt['features'] for pkt in list(self.packet_buffer)[-self.timesteps:]]
            X_buffer = np.array(features_list)
            
            # Current packet (last in buffer) 
            current_packet = list(self.packet_buffer)[-1]
            true_label = current_packet['label']
            
            # Use full buffer for predictions (models need ≥3 samples for windowing)
            
            # 1. Isolation Forest - using REAL model with full buffer
            try:
                # Convert buffer to DataFrame with correct feature names
                buffer_df = pd.DataFrame(X_buffer, columns=self.feature_order)
                if_scores = self.if_model.get_scores(buffer_df)
                if_score = if_scores[-1]  # Use last prediction from sliding window
                print(f"IF: Using REAL model, score={if_score:.4f}")
            except Exception as e:
                if_score = 0.5
                print(f"IF: Failed, using default 0.5. Error: {e}")
                
            # 2. One-Class SVM - using REAL model with full buffer
            try:
                # Convert buffer to DataFrame with correct feature names
                buffer_df = pd.DataFrame(X_buffer, columns=self.feature_order)
                ocsvm_scores = self.ocsvm_model.get_scores(buffer_df)
                ocsvm_score = ocsvm_scores[-1]  # Use last prediction from sliding window
                print(f"OCSVM: Using REAL model, score={ocsvm_score:.4f}")
            except Exception as e:
                ocsvm_score = 0.5
                print(f"OCSVM: Failed, using default 0.5. Error: {e}")
            
                        # 3. Autoencoder - manual reconstruction error calculation (Keras model only)
            try:
                ae_scaler = self.artifacts['ae_scaler']
                X_ae_scaled = ae_scaler.transform(X_buffer)
                
                if len(X_ae_scaled) >= self.timesteps:
                    input_dim = X_ae_scaled.shape[1]
                    X_ae_windowed = windowize(X_ae_scaled, self.timesteps, input_dim)
                    ae_recon = self.ae_model.predict(X_ae_windowed, verbose=0)
                    
                    # Use proper autoencoder scoring like in the notebook
                    ae_errors = np.mean((X_ae_windowed - ae_recon)**2, axis=(1, 2))
                    ae_error = ae_errors[-1]  # Get error for last (current) packet
                    
                    # Apply calibration if available, otherwise use simple normalization
                    if 'ae_calib_p10' in self.artifacts and 'ae_calib_p90' in self.artifacts:
                        ae_p10 = self.artifacts['ae_calib_p10']
                        ae_p90 = self.artifacts['ae_calib_p90']
                        if ae_p90 <= ae_p10:  # Fix potential division by zero
                            ae_p90 = ae_p10 + 1e-6
                        ae_score = (ae_error - ae_p10) / (ae_p90 - ae_p10)
                        ae_score = np.clip(ae_score, 0.0, 1.0)
                        print(f"AE: Using calibrated scoring, error={ae_error:.6f}, score={ae_score:.4f}")
                    else:
                        # Fallback: simple normalization (multiply by smaller factor)
                        ae_score = np.clip(ae_error * 2, 0, 1)
                        print(f"AE: Using fallback scoring, error={ae_error:.6f}, score={ae_score:.4f}")
                else:
                    ae_score = 0.5
                    print(f"AE: Not enough samples, using default 0.5")
            except Exception as e:
                ae_score = 0.5
                print(f"AE: Failed, using default 0.5. Error: {e}")
                
            # 4. Supervised model - manual prediction (Keras model only)
            try:
                sup_scaler = self.artifacts['sup_scaler']
                X_sup_scaled = sup_scaler.transform(X_buffer)
                
                if len(X_sup_scaled) >= self.timesteps:
                    input_dim = X_sup_scaled.shape[1]
                    X_sup_windowed = windowize(X_sup_scaled, self.timesteps, input_dim)
                    sup_score = self.sup_model.predict(X_sup_windowed, verbose=0)[-1][0]
                    print(f"SUP: Using Keras model prediction, score={sup_score:.4f}")
                else:
                    sup_score = 0.5
                    print(f"SUP: Not enough samples, using default 0.5")
            except Exception as e:
                sup_score = 0.5
                print(f"SUP: Failed, using default 0.5. Error: {e}")
            
            # Ensemble
            unsup_score = (if_score + ocsvm_score + ae_score) / 3.0
            alpha = self.artifacts.get('alpha', 0.6)
            hybrid_score = alpha * sup_score + (1 - alpha) * unsup_score
            
            # Determine attack type first
            attack_type = "SYN Attack" if true_label == 1 else "Normal"
            
            # Predictions
            if_pred = int(if_score >= 0.5)
            ocsvm_pred = int(ocsvm_score >= 0.5)
            ae_pred = int(ae_score >= 0.5)
            sup_pred = int(sup_score >= 0.5)
            hybrid_pred = int(hybrid_score >= 0.5)
            
            # Debug: Print all scores for analysis
            print(f"DEBUG SCORES - IF:{if_score:.3f}, OCSVM:{ocsvm_score:.3f}, AE:{ae_score:.3f}, SUP:{sup_score:.3f}, HYBRID:{hybrid_score:.3f}")
            print(f"DEBUG PREDS - IF:{if_pred}, OCSVM:{ocsvm_pred}, AE:{ae_pred}, SUP:{sup_pred}, HYBRID:{hybrid_pred}, TRUE:{attack_type}")
            
            return {
                'true_label': attack_type,
                'if_score': float(if_score),
                'if_pred': if_pred,
                'ocsvm_score': float(ocsvm_score),
                'ocsvm_pred': ocsvm_pred,
                'ae_score': float(ae_score),
                'ae_pred': ae_pred,
                'sup_score': float(sup_score),
                'sup_pred': sup_pred,
                'unsup_score': float(unsup_score),
                'hybrid_score': float(hybrid_score),
                'hybrid_pred': hybrid_pred,
                'is_attack_detected': hybrid_pred == 1
            }
            
        except Exception as e:
            st.error(f"Prediction error: {e}")
            return None

# ====================================================================
# STREAMLIT DASHBOARD
# ====================================================================

st.set_page_config(page_title="TCP-SYN Attack Detector", layout="wide")
st.title("Real-Time TCP-SYN Flood Detection Dashboard")
st.markdown("**Buffered Multi-Model Detection System**")

# Load models
@st.cache_resource
def load_detector():
    return SimplifiedTCPSYNDetector(
        ARTIFACTS_PATH, IF_MODEL_PATH, OCSVM_MODEL_PATH, AE_MODEL_PATH, SUP_MODEL_PATH
    )

@st.cache_resource  
def load_simulator():
    return TCPSYNTrafficSimulator(ARTIFACTS_PATH)

detector = load_detector()
simulator = load_simulator()

if simulator.normal_samples is None:
    st.error("Simulator failed to initialize.")
    st.stop()

# Initialize session state
if 'syn_history_v2' not in st.session_state:
    st.session_state.syn_history_v2 = []
    st.session_state.total_packets_v2 = 0
    st.session_state.attacks_detected_v2 = 0
    st.session_state.syn_attacks_seen_v2 = 0
    st.session_state.true_positives_v2 = 0  # Correctly detected SYN attacks
    st.session_state.false_positives_v2 = 0  # Normal packets classified as attacks
    st.session_state.run_simulation_v2 = False
    st.session_state.correct_predictions_v2 = 0

# Control panel
st.subheader("Control Panel")
col1, col2, col3, col4 = st.columns([1, 1, 1, 3])

attack_prob = col4.slider("Attack Probability", 0.0, 1.0, 0.3, 0.05)

def set_run_state(state):
    st.session_state.run_simulation_v2 = state

col1.button('Start Detection', type="primary", on_click=set_run_state, args=(True,))
col2.button('Stop Detection', on_click=set_run_state, args=(False,))

def reset_dashboard():
    st.session_state.run_simulation_v2 = False
    st.session_state.syn_history_v2 = []
    st.session_state.total_packets_v2 = 0
    st.session_state.attacks_detected_v2 = 0
    st.session_state.syn_attacks_seen_v2 = 0
    st.session_state.true_positives_v2 = 0
    st.session_state.false_positives_v2 = 0
    st.session_state.correct_predictions_v2 = 0
    detector.packet_buffer.clear()

col3.button('Reset', on_click=reset_dashboard)

# Dashboard placeholders
st.subheader("Real-Time Metrics")
kpi_cols = st.columns(6)
kpi1_ph = kpi_cols[0].empty()
kpi2_ph = kpi_cols[1].empty()
kpi3_ph = kpi_cols[2].empty()
kpi4_ph = kpi_cols[3].empty()
kpi5_ph = kpi_cols[4].empty()
kpi6_ph = kpi_cols[5].empty()

st.subheader("Detection Scores")
chart_ph = st.empty()

st.subheader("Current Packet Analysis")
current_packet_ph = st.empty()

st.subheader("Recent Detections")
log_ph = st.empty()

st.subheader("Model Performance Comparison")
model_perf_ph = st.empty()

# Update dashboard function
def update_dashboard():
    total = st.session_state.total_packets_v2
    detected = st.session_state.attacks_detected_v2
    syn_seen = st.session_state.syn_attacks_seen_v2
    true_positives = st.session_state.true_positives_v2
    false_positives = st.session_state.false_positives_v2
    correct = st.session_state.correct_predictions_v2
    
    # Recalculate from history to ensure accuracy
    if st.session_state.syn_history_v2:
        history = st.session_state.syn_history_v2
        # Recalculate true positives and false positives from actual history
        recalc_tp = sum(1 for r in history if r['true_label'] == "SYN Attack" and r['is_attack_detected'])
        recalc_fp = sum(1 for r in history if r['true_label'] == "Normal" and r['is_attack_detected'])
        recalc_syn_seen = sum(1 for r in history if r['true_label'] == "SYN Attack")
        
        # Use recalculated values if they make sense
        if recalc_tp <= recalc_syn_seen:
            true_positives = recalc_tp
            false_positives = recalc_fp
            syn_seen = max(syn_seen, recalc_syn_seen)  # Use max to handle any counting issues
    
    # Ensure true_positives never exceeds syn_seen
    true_positives = min(true_positives, syn_seen)
    
    detection_rate = (true_positives / syn_seen * 100) if syn_seen > 0 else 0  # True Positives / Actual Attacks
    accuracy = (correct / total * 100) if total > 0 else 0
    
    kpi1_ph.metric("Total Packets", total)
    kpi2_ph.metric("SYN Attacks Seen", syn_seen)
    kpi3_ph.metric("Attacks Detected", detected)
    kpi4_ph.metric("Detection Rate", f"{detection_rate:.1f}%")
    kpi5_ph.metric("Overall Accuracy", f"{accuracy:.1f}%")
    # kpi6_ph.metric("False Positives", false_positives, delta=f"-{false_positives}" if false_positives > 0 else None)

update_dashboard()

# Main simulation loop
while st.session_state.run_simulation_v2:
    
    # Generate packet
    packet_df, attack_type = simulator.get_next_packet(attack_probability=attack_prob)
    
    if packet_df is None:
        st.error("Failed to generate packet")
        st.session_state.run_simulation_v2 = False
        break
    
    # Add to buffer
    can_predict = detector.add_packet_to_buffer(packet_df)
    st.session_state.total_packets_v2 += 1
    
    if attack_type == "SYN Attack":
        st.session_state.syn_attacks_seen_v2 += 1
    
    # Make prediction if buffer is ready
    if can_predict:
        result = detector.predict_current_packet()
        
        if result is not None:
            # Update counters
            if result['is_attack_detected']:
                st.session_state.attacks_detected_v2 += 1
                
            # Track true positives (correctly detected SYN attacks)
            if result['is_attack_detected'] and result['true_label'] == "SYN Attack":
                st.session_state.true_positives_v2 += 1
            
            # Track false positives (normal packets classified as attacks)
            if result['is_attack_detected'] and result['true_label'] == "Normal":
                st.session_state.false_positives_v2 += 1
            
            # Check if prediction is correct
            is_correct = (result['true_label'] == "SYN Attack") == result['is_attack_detected']
            if is_correct:
                st.session_state.correct_predictions_v2 += 1
            
            # Store history
            result['packet_id'] = st.session_state.total_packets_v2
            result['is_correct'] = is_correct
            st.session_state.syn_history_v2.append(result)
            
            # Keep recent history
            if len(st.session_state.syn_history_v2) > 50:
                st.session_state.syn_history_v2 = st.session_state.syn_history_v2[-50:]
            
            # Update charts
            if st.session_state.syn_history_v2:
                chart_data = pd.DataFrame({
                    'Hybrid': [r['hybrid_score'] for r in st.session_state.syn_history_v2],
                    'Supervised': [r['sup_score'] for r in st.session_state.syn_history_v2],
                    'Unsupervised': [r['unsup_score'] for r in st.session_state.syn_history_v2],
                    'Threshold': [0.5] * len(st.session_state.syn_history_v2)
                })
                chart_ph.line_chart(chart_data)
            
            # Update current packet display
            with current_packet_ph.container():
                if result['is_attack_detected']:
                    if result['true_label'] == "SYN Attack":
                        st.success("**CORRECTLY DETECTED SYN ATTACK** (True Positive)")
                    else:
                        st.error("**FALSE POSITIVE ALERT** - Normal packet wrongly classified as attack!")
                else:
                    if result['true_label'] == "SYN Attack":
                        st.error("**MISSED SYN ATTACK** (False Negative)")
                    else:
                        st.info("**CORRECTLY CLASSIFIED NORMAL** (True Negative)")
                
                col1, col2, col3 = st.columns(3)
                col1.metric("Hybrid Score", f"{result['hybrid_score']:.3f}")
                col1.metric("Buffer Size", len(detector.packet_buffer))
                col2.metric("Supervised", f"{result['sup_score']:.3f}")
                col2.metric("Autoencoder", f"{result['ae_score']:.3f}")
                col3.metric("Isolation Forest", f"{result['if_score']:.3f}")
                col3.metric("One-Class SVM", f"{result['ocsvm_score']:.3f}")
                
                # Show accuracy status
                accuracy_status = "Correct" if result['is_correct'] else "Incorrect"
                st.write(f"**Ground Truth:** {result['true_label']} | **Packet:** {result['packet_id']} | **Prediction:** {accuracy_status}")
            
            # Update log
            with log_ph.container():
                st.write("**Recent SYN Attacks:**")
                recent_attacks = [r for r in reversed(st.session_state.syn_history_v2) 
                                if r['true_label'] == "SYN Attack"][:5]
                
                if recent_attacks:
                    log_data = []
                    for r in recent_attacks:
                        status = "Detected" if r['is_attack_detected'] else "Missed"
                        accuracy = "Correct" if r['is_correct'] else "Incorrect"
                        log_data.append({
                            "Packet": r['packet_id'],
                            "Status": status,
                            "Accuracy": accuracy,
                            "Hybrid": f"{r['hybrid_score']:.3f}",
                            "Supervised": f"{r['sup_score']:.3f}"
                        })
                    st.dataframe(log_data, use_container_width=True)
                else:
                    st.info("Waiting for SYN attacks...")
                
                # Show recent false positives
                # st.write("**Recent False Positives:**")
                recent_fp = [r for r in reversed(st.session_state.syn_history_v2) 
                            if r['true_label'] == "Normal" and r['is_attack_detected']][:5]
                
                if recent_fp:
                    fp_data = []
                    for r in recent_fp:
                        fp_data.append({
                            "Packet": r['packet_id'],
                            "Type": "False Positive",
                            "Hybrid": f"{r['hybrid_score']:.3f}",
                            "Supervised": f"{r['sup_score']:.3f}",
                            "Autoencoder": f"{r['ae_score']:.3f}"
                        })
                    st.dataframe(fp_data, use_container_width=True)
                else:
                    st.success("No recent false positives!")
            
            # Update model performance comparison
            with model_perf_ph.container():
                if len(st.session_state.syn_history_v2) >= 5:
                    recent_history = st.session_state.syn_history_v2[-20:]  # Last 20 packets
                    
                    models_perf = []
                    for model_name, score_key, pred_key in [
                        ("Isolation Forest", "if_score", "if_pred"),
                        ("One-Class SVM", "ocsvm_score", "ocsvm_pred"), 
                        ("Autoencoder", "ae_score", "ae_pred"),
                        ("Supervised HMHSA", "sup_score", "sup_pred"),
                        ("Hybrid Model", "hybrid_score", "hybrid_pred")
                    ]:
                        correct = sum(1 for r in recent_history 
                                    if (r['true_label'] == "SYN Attack") == (r[pred_key] == 1))
                        accuracy = correct / len(recent_history) * 100
                        avg_score = sum(r[score_key] for r in recent_history) / len(recent_history)
                        
                        # Calculate precision and recall for attack detection
                        tp = sum(1 for r in recent_history if r['true_label'] == "SYN Attack" and r[pred_key] == 1)
                        fp = sum(1 for r in recent_history if r['true_label'] == "Normal" and r[pred_key] == 1)
                        fn = sum(1 for r in recent_history if r['true_label'] == "SYN Attack" and r[pred_key] == 0)
                        
                        precision = (tp / (tp + fp) * 100) if (tp + fp) > 0 else 0
                        recall = (tp / (tp + fn) * 100) if (tp + fn) > 0 else 0
                        
                        models_perf.append({
                            "Model": model_name,
                            "Accuracy": f"{accuracy:.1f}%",
                            "Precision": f"{precision:.1f}%",
                            "Recall": f"{recall:.1f}%",
                            "Avg Score": f"{avg_score:.3f}"
                        })
                    
                    st.dataframe(models_perf, use_container_width=True)
                else:
                    st.info("Collecting data for performance analysis...")
    
    # Update dashboard
    update_dashboard()
    
    # Control speed
    time.sleep(1.2)

if not st.session_state.run_simulation_v2 and st.session_state.total_packets_v2 > 0:
    st.success(f"Simulation stopped. Processed {st.session_state.total_packets_v2} packets.")