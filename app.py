import streamlit as st
import cv2
from ultralytics import YOLO
import supervision as sv

# --- PAGE CONFIGURATION ---
st.set_page_config(layout="wide", page_title="Warehouse Management System")

# Custom CSS to match the image exactly
st.markdown("""
<style>
    .title-box { background-color: #1A5F7A; color: white; padding: 10px; text-align: center; font-size: 24px; font-weight: bold; border-radius: 0px; margin-bottom: 10px;}
    .subtitle-box { background-color: #1A5F7A; color: white; padding: 8px; text-align: center; font-size: 18px; width: 40%; margin: 0 auto; margin-bottom: 20px; border-radius: 0px;}
    .gate-box { background-color: #1A5F7A; color: white; padding: 10px; margin-top: -10px; border-radius: 0px;}
    .iot-box { background-color: #1A5F7A; color: white; padding: 20px; margin-top: 20px; border-radius: 0px;}
    p { margin-bottom: 5px; }
</style>
""", unsafe_allow_html=True)

# --- HEADER ---
st.markdown('<div class="title-box">Warehouse Management System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle-box">Bag Counting Management System</div>', unsafe_allow_html=True)

# --- VIDEO FEEDS & COUNTERS ---
col1, col2, col3 = st.columns(3)

# Placeholders
with col1:
    video_placeholder1 = st.empty()
    metric_placeholder1 = st.empty()

with col2:
    st.image("https://via.placeholder.com/640x360.png?text=Gate+02+Feed+Inactive", use_container_width=True)
    st.markdown("""
    <div class="gate-box">
        <div style="font-size: 16px; margin-bottom: 5px;">Gate Number : ##</div>
        <div style="font-size: 14px;">Bags In : &nbsp;&nbsp;&nbsp; 0 &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; Bags Out : &nbsp;&nbsp;&nbsp; 0</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.image("https://via.placeholder.com/640x360.png?text=Gate+03+Feed+Inactive", use_container_width=True)
    st.markdown("""
    <div class="gate-box">
        <div style="font-size: 16px; margin-bottom: 5px;">Gate Number : ##</div>
        <div style="font-size: 14px;">Bags In : &nbsp;&nbsp;&nbsp; 0 &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; Bags Out : &nbsp;&nbsp;&nbsp; 0</div>
    </div>
    """, unsafe_allow_html=True)

# --- IOT PARAMETERS (DUMMY DATA) ---
st.markdown("""
<div class="iot-box">
    <h3 style="text-align:center; color:#FFD700; margin-bottom: 20px;">IOT Parameters Monitoring</h3>
    <div style="display: flex; justify-content: space-around; font-size: 16px;">
        <div>
            <p>Temperature : &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 24.5 °C</p>
            <p>Humidity : &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 45%</p>
            <p>Phosphine Gas Level : &nbsp; 0.01 ppm</p>
        </div>
        <div>
            <p>Smoke and Fire Status: &nbsp;&nbsp;&nbsp; CLEAR</p>
            <p>Gate Open/Close Status: &nbsp;&nbsp; OPEN</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# --- AI INFERENCE LOOP ---
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()
cap = cv2.VideoCapture("data/input/Problem Statement Scenario1.mp4")

# Setup Line Crossing
video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
line_zone = sv.LineZone(
    start=sv.Point(x=video_width//2, y=0), 
    end=sv.Point(x=video_width//2, y=video_height),
    triggering_anchors=[sv.Position.CENTER]
)
tracker = sv.ByteTrack()
box_annotator = sv.BoxAnnotator()

frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
        
    frame_count += 1
    
    # ⚡ SPEED OPTIMIZATION: Skip every 2nd frame to make it run in real-time
    if frame_count % 2 != 0:
        continue

    # Run YOLOv8
    results = model(frame, verbose=False, classes=[0])[0]
    detections = sv.Detections.from_ultralytics(results)
    
    # Tracking and counting
    detections = tracker.update_with_detections(detections)
    line_zone.trigger(detections)
    
    # Annotate Frame
    annotated_frame = box_annotator.annotate(scene=frame, detections=detections)
    
    # ⚡ SPEED OPTIMIZATION: Resize frame before sending to frontend
    annotated_frame = cv2.resize(annotated_frame, (640, 360))
    annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
    
    # Update Dashboard
    video_placeholder1.image(annotated_frame, channels="RGB", use_container_width=True)
    
    # Update Gate 01 Data
    metric_placeholder1.markdown(f"""
    <div class="gate-box">
        <div style="font-size: 16px; margin-bottom: 5px;">Gate Number : ##</div>
        <div style="font-size: 14px;">Bags In : &nbsp;&nbsp;&nbsp; {line_zone.in_count} &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; Bags Out : &nbsp;&nbsp;&nbsp; {line_zone.out_count}</div>
    </div>
    """, unsafe_allow_html=True)