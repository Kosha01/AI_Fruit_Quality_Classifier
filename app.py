import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageEnhance
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import io
import base64
from datetime import datetime
import os

# Page configuration
st.set_page_config(
    page_title="🍎 AI Fruit Quality Classifier",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #ff6b6b, #feca57, #48ca69);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    
    .prediction-box {
        padding: 1.5rem;
        border-radius: 10px;
        border: 2px solid;
        margin: 1rem 0;
        text-align: center;
        font-size: 1.2rem;
        font-weight: bold;
    }
    
    .fresh-box {
        background-color: #d4edda;
        border-color: #28a745;
        color: #155724;
    }
    
    .mild-box {
        background-color: #fff3cd;
        border-color: #ffc107;
        color: #856404;
    }
    
    .rotten-box {
        background-color: #f8d7da;
        border-color: #dc3545;
        color: #721c24;
    }
    
    .metric-container {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    
    .info-box {
        background-color: #e3f2fd;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #2196f3;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# App title with custom styling
st.markdown('<h1 class="main-header">🍎 AI Fruit Quality Classifier</h1>', unsafe_allow_html=True)

st.markdown("""
<div class="info-box">
    <strong>🤖 AI-Powered Fruit Quality Assessment</strong><br>
    Upload an image of a fruit to get instant quality analysis using deep learning technology.
    Our model can classify fruits as Fresh, Mild, or Rotten with high accuracy.
</div>
""", unsafe_allow_html=True)

# Sidebar for additional features
st.sidebar.title("🛠️ Settings & Info")

# Model loading with caching and error handling
@st.cache_resource
def load_model():
    """Load the trained model with caching"""
    try:
        if not os.path.exists("fruit_quality_model.h5"):
            st.error("❌ Model file 'fruit_quality_model.h5' not found!")
            st.stop()
        model = tf.keras.models.load_model("fruit_quality_model.h5")
        return model
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        st.stop()

# Load model
with st.spinner("🔄 Loading AI model..."):
    model = load_model()

st.sidebar.success("✅ Model loaded successfully!")

# Class information
class_info = {
    "Fresh": {
        "color": "#28a745",
        "emoji": "✅",
        "description": "High quality, safe to consume",
        "recommendations": "Perfect for eating, cooking, or storing"
    },
    "Mild": {
        "color": "#ffc107", 
        "emoji": "⚠️",
        "description": "Moderate quality, some deterioration",
        "recommendations": "Use soon, good for cooking or processing"
    },
    "Rotten": {
        "color": "#dc3545",
        "emoji": "❌", 
        "description": "Poor quality, not recommended",
        "recommendations": "Discard immediately, not safe for consumption"
    }
}

class_names = ["Fresh", "Mild", "Rotten"]

# Sidebar model info
st.sidebar.markdown("### 📊 Model Information")
st.sidebar.info(f"""
**Architecture:** MobileNetV2 + Custom Head  
**Classes:** {len(class_names)}  
**Input Size:** 224x224 pixels  
**Training Images:** ~9,000+ samples  
""")

# Sidebar quality guide
st.sidebar.markdown("### 🎯 Quality Guide")
for class_name in class_names:
    info = class_info[class_name]
    st.sidebar.markdown(f"""
    **{info['emoji']} {class_name}**  
    {info['description']}  
    *{info['recommendations']}*
    """)

# Image preprocessing function
def preprocess_image(image):
    """Preprocess image for model prediction"""
    try:
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize to model input size
        image = image.resize((224, 224))
        
        # Convert to array and normalize
        img_array = np.array(image) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array, image
    except Exception as e:
        st.error(f"Error processing image: {str(e)}")
        return None, None

# Prediction function
def predict_quality(image_array):
    """Make prediction on preprocessed image"""
    try:
        predictions = model.predict(image_array, verbose=0)
        return predictions[0]
    except Exception as e:
        st.error(f"Error during prediction: {str(e)}")
        return None

# Create visualization
def create_prediction_chart(probabilities):
    """Create interactive prediction chart"""
    df = pd.DataFrame({
        'Quality': class_names,
        'Probability': probabilities * 100,
        'Color': [class_info[name]['color'] for name in class_names]
    })
    
    fig = px.bar(
        df, 
        x='Quality', 
        y='Probability',
        color='Quality',
        color_discrete_map={name: class_info[name]['color'] for name in class_names},
        title="🔍 Quality Assessment Probabilities",
        labels={'Probability': 'Confidence (%)'},
        text='Probability'
    )
    
    fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
    fig.update_layout(
        showlegend=False,
        height=400,
        title_font_size=16,
        yaxis_range=[0, 100]
    )
    
    return fig

# Main app layout
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("### 📤 Upload Image")
    
    # File uploader with drag and drop
    uploaded_file = st.file_uploader(
        "Choose a fruit image...",
        type=["jpg", "jpeg", "png", "bmp", "tiff"],
        help="Supported formats: JPG, PNG, BMP, TIFF"
    )
    
    # Image enhancement options
    if uploaded_file is not None:
        st.markdown("### 🎛️ Image Enhancement")
        enhance_brightness = st.slider("Brightness", 0.5, 2.0, 1.0, 0.1)
        enhance_contrast = st.slider("Contrast", 0.5, 2.0, 1.0, 0.1)
        enhance_sharpness = st.slider("Sharpness", 0.5, 2.0, 1.0, 0.1)

with col2:
    st.markdown("### 🖼️ Image Preview & Results")

# Process uploaded image
if uploaded_file is not None:
    # Load and display original image
    try:
        original_image = Image.open(uploaded_file)
        
        # Apply enhancements
        enhanced_image = original_image.copy()
        if enhance_brightness != 1.0:
            enhanced_image = ImageEnhance.Brightness(enhanced_image).enhance(enhance_brightness)
        if enhance_contrast != 1.0:
            enhanced_image = ImageEnhance.Contrast(enhanced_image).enhance(enhance_contrast)
        if enhance_sharpness != 1.0:
            enhanced_image = ImageEnhance.Sharpness(enhanced_image).enhance(enhance_sharpness)
        
        # Display images side by side
        img_col1, img_col2 = st.columns(2)
        
        with img_col1:
            st.markdown("**Original Image**")
            st.image(original_image, use_column_width=True)
        
        with img_col2:
            st.markdown("**Enhanced Image**")
            st.image(enhanced_image, use_column_width=True)
        
        # Preprocess image
        with st.spinner("🔄 Analyzing image..."):
            img_array, processed_image = preprocess_image(enhanced_image)
            
            if img_array is not None:
                # Make prediction
                probabilities = predict_quality(img_array)
                
                if probabilities is not None:
                    # Get prediction results
                    predicted_index = np.argmax(probabilities)
                    predicted_label = class_names[predicted_index]
                    confidence = probabilities[predicted_index] * 100
                    
                    # Display main prediction
                    st.markdown("### 🎯 Prediction Results")
                    
                    # Prediction box with custom styling
                    box_class = f"{predicted_label.lower()}-box"
                    emoji = class_info[predicted_label]['emoji']
                    
                    st.markdown(f"""
                    <div class="prediction-box {box_class}">
                        {emoji} Predicted Quality: <strong>{predicted_label}</strong><br>
                        Confidence: <strong>{confidence:.2f}%</strong>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Detailed metrics
                    st.markdown("### 📈 Detailed Analysis")
                    
                    # Create three columns for metrics
                    metric_cols = st.columns(3)
                    
                    for i, (class_name, prob) in enumerate(zip(class_names, probabilities)):
                        with metric_cols[i]:
                            emoji = class_info[class_name]['emoji']
                            st.metric(
                                label=f"{emoji} {class_name}",
                                value=f"{prob*100:.2f}%",
                                delta=f"{'✓' if i == predicted_index else ''}"
                            )
                    
                    # Interactive chart
                    st.plotly_chart(create_prediction_chart(probabilities), use_container_width=True)
                    
                    # Recommendations
                    st.markdown("### 💡 Recommendations")
                    rec_info = class_info[predicted_label]
                    st.info(f"""
                    **{rec_info['emoji']} {predicted_label} Quality Detected**  
                    
                    **Description:** {rec_info['description']}  
                    **Recommendation:** {rec_info['recommendations']}
                    """)
                    
                    # Additional insights
                    if confidence > 90:
                        st.success("🎯 High confidence prediction - very reliable result!")
                    elif confidence > 70:
                        st.warning("⚠️ Moderate confidence - result is likely accurate.")
                    else:
                        st.error("⚠️ Low confidence - consider taking a clearer image.")
                    
                    # Download results option
                    st.markdown("### 💾 Export Results")
                    
                    # Create results summary
                    results_data = {
                        'Timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        'Predicted_Quality': predicted_label,
                        'Confidence': f"{confidence:.2f}%",
                        'Fresh_Probability': f"{probabilities[0]*100:.2f}%",
                        'Mild_Probability': f"{probabilities[1]*100:.2f}%",
                        'Rotten_Probability': f"{probabilities[2]*100:.2f}%"
                    }
                    
                    # Convert to CSV
                    df_results = pd.DataFrame([results_data])
                    csv = df_results.to_csv(index=False)
                    
                    st.download_button(
                        label="📄 Download Results (CSV)",
                        data=csv,
                        file_name=f"fruit_quality_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
    
    except Exception as e:
        st.error(f"❌ Error processing image: {str(e)}")

else:
    # Instructions when no image is uploaded
    st.markdown("### 📋 Instructions")
    st.info("""
    1. **Upload an image** of a fruit using the file uploader on the left
    2. **Adjust enhancement settings** if needed to improve image quality  
    3. **View the prediction results** with confidence scores
    4. **Get recommendations** based on the quality assessment
    5. **Download results** for your records
    """)
    
    # Sample images section
    st.markdown("### 🖼️ Sample Images")
    st.markdown("""
    For best results, upload images with:
    - **Clear visibility** of the fruit
    - **Good lighting** conditions
    - **Single fruit** in focus
    - **Minimal background** distractions
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem;">
    🤖 Powered by TensorFlow & Streamlit | 
    🍎 Fruit Quality AI Classifier v2.0 | 
    Made with ❤️ for food safety
</div>
""", unsafe_allow_html=True)