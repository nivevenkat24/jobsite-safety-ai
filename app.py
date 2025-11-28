import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2
from pathlib import Path
import io

# Page configuration
st.set_page_config(
    page_title="Construction Safety Detection",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        background-color: #f5f5f5;
    }
    .stAlert {
        padding: 1rem;
        border-radius: 0.5rem;
    }
    h1 {
        color: #2c3e50;
        font-weight: 700;
    }
    .safety-compliant {
        color: #27ae60;
        font-weight: 600;
    }
    .safety-violation {
        color: #e74c3c;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

# Load model with caching
@st.cache_resource
def load_model():
    """Load the YOLOv8 model"""
    model_path = Path("results_yolov8n_100e/kaggle/working/runs/detect/train/weights/best.pt")
    if not model_path.exists():
        st.error(f"Model not found at {model_path}")
        return None
    model = YOLO(str(model_path))
    return model

# Define class categories
SAFETY_COMPLIANT = ["Hardhat", "Safety Vest", "Mask"]
SAFETY_VIOLATIONS = ["NO-Hardhat", "NO-Safety Vest", "NO-Mask"]
NEUTRAL_CLASSES = ["Person", "Safety Cone", "machinery", "vehicle"]

def get_class_color(class_name):
    """Get color for class based on safety category"""
    if class_name in SAFETY_COMPLIANT:
        return "#27ae60"  # Green
    elif class_name in SAFETY_VIOLATIONS:
        return "#e74c3c"  # Red
    else:
        return "#3498db"  # Blue

def process_image(model, image):
    """Run inference on the image and return results"""
    # Convert PIL image to numpy array
    img_array = np.array(image)
    
    # Run inference
    results = model(img_array)
    
    # Get annotated image
    annotated_img = results[0].plot()
    
    # Convert BGR to RGB for display
    annotated_img = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
    
    return results[0], Image.fromarray(annotated_img)

def display_detection_summary(results):
    """Display a summary of detections"""
    boxes = results.boxes
    
    if len(boxes) == 0:
        st.info("No safety equipment detected in the image.")
        return
    
    # Count detections by class
    class_counts = {}
    class_confidences = {}
    
    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        cls_name = results.names[cls_id]
        
        if cls_name not in class_counts:
            class_counts[cls_name] = 0
            class_confidences[cls_name] = []
        
        class_counts[cls_name] += 1
        class_confidences[cls_name].append(conf)
    
    # Display safety violations prominently
    violations = [cls for cls in class_counts.keys() if cls in SAFETY_VIOLATIONS]
    if violations:
        st.error("⚠️ **Safety Violations Detected!**")
        for cls_name in violations:
            count = class_counts[cls_name]
            avg_conf = np.mean(class_confidences[cls_name]) * 100
            st.markdown(f"- **{cls_name}**: {count} detected (avg confidence: {avg_conf:.1f}%)")
    
    # Display safety compliance
    compliant = [cls for cls in class_counts.keys() if cls in SAFETY_COMPLIANT]
    if compliant:
        st.success("✅ **Safety Equipment Detected:**")
        for cls_name in compliant:
            count = class_counts[cls_name]
            avg_conf = np.mean(class_confidences[cls_name]) * 100
            st.markdown(f"- **{cls_name}**: {count} detected (avg confidence: {avg_conf:.1f}%)")
    
    # Display other detections
    other = [cls for cls in class_counts.keys() if cls in NEUTRAL_CLASSES]
    if other:
        st.info("ℹ️ **Other Detections:**")
        for cls_name in other:
            count = class_counts[cls_name]
            avg_conf = np.mean(class_confidences[cls_name]) * 100
            st.markdown(f"- **{cls_name}**: {count} detected (avg confidence: {avg_conf:.1f}%)")
    
    # Detailed table
    st.markdown("---")
    st.subheader("Detailed Detection Results")
    
    detection_data = []
    for i, box in enumerate(boxes, 1):
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        cls_name = results.names[cls_id]
        
        detection_data.append({
            "Detection #": i,
            "Class": cls_name,
            "Confidence": f"{conf*100:.2f}%",
            "Category": "⚠️ Violation" if cls_name in SAFETY_VIOLATIONS 
                       else "✅ Compliant" if cls_name in SAFETY_COMPLIANT
                       else "ℹ️ Other"
        })
    
    st.table(detection_data)

# Main app
def main():
    st.title("🏗️ Construction Site Safety Detection Portal")
    st.markdown("Upload a construction site photo to detect safety equipment and violations")
    
    # Sidebar
    with st.sidebar:
        st.header("About")
        st.info("""
        This application uses a YOLOv8 model trained on construction site images to detect:
        
        **Safety Equipment:**
        - Hardhats
        - Safety Vests
        - Masks
        
        **Violations:**
        - NO-Hardhat
        - NO-Safety Vest
        - NO-Mask
        
        **Other:**
        - People
        - Safety Cones
        - Machinery
        - Vehicles
        """)
        
        st.markdown("---")
        st.markdown("**Model Information:**")
        st.markdown("- Model: YOLOv8n")
        st.markdown("- Classes: 10")
        st.markdown("- Training Epochs: 100")
    
    # Load model
    model = load_model()
    
    if model is None:
        st.error("Failed to load the model. Please check the model path.")
        return
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image...", 
        type=["jpg", "jpeg", "png"],
        help="Upload a construction site image for safety detection"
    )
    
    if uploaded_file is not None:
        # Display original image
        image = Image.open(uploaded_file)
        
        st.markdown("### Original Image")
        st.image(image, use_container_width=True)
        
        # Add a button to run detection
        if st.button("🔍 Analyze Safety Equipment", type="primary", use_container_width=True):
            with st.spinner("Analyzing image..."):
                # Process image
                results, annotated_image = process_image(model, image)
                
                # Display results in two columns
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### Detection Results")
                    st.image(annotated_image, use_container_width=True)
                
                with col2:
                    st.markdown("### Summary")
                    display_detection_summary(results)
    
    else:
        # Show sample instructions when no image is uploaded
        st.info("👆 Upload an image to get started!")
        
        st.markdown("### How to use:")
        st.markdown("""
        1. Click the **Browse files** button above
        2. Select a construction site image from your computer
        3. Click the **Analyze Safety Equipment** button
        4. View the detection results with bounding boxes and safety compliance summary
        """)

if __name__ == "__main__":
    main()
