import cv2
import os
from ultralytics import YOLO
import supervision as sv

def process_bag_counting(scenarios):
    model = YOLO("yolov8n.pt") 

    for scenario in scenarios:
        input_path = scenario['input']
        output_path = scenario['output']

        if not os.path.exists(input_path):
            print(f"⚠️ Skipping: {input_path} not found.")
            continue

        print(f"🚀 Processing: {os.path.basename(input_path)}...")

        video_info = sv.VideoInfo.from_video_path(input_path)
        
        # Dynamically find the exact center of the video for the counting line
        center_x = video_info.width // 2 
        
        line_start = sv.Point(x=center_x, y=0)
        line_end = sv.Point(x=center_x, y=video_info.height)
        line_zone = sv.LineZone(start=line_start, end=line_end)
        
        box_annotator = sv.BoxAnnotator()
        label_annotator = sv.LabelAnnotator()
        line_annotator = sv.LineZoneAnnotator(thickness=4, text_thickness=2, text_scale=1.0)

        with sv.VideoSink(target_path=output_path, video_info=video_info, codec="mp4v") as sink:
            # FIX: Removed the custom arguments. Default ByteTrack is perfectly stable here.
            tracker = sv.ByteTrack()
            generator = sv.get_video_frames_generator(source_path=input_path)
            
            for frame in generator:
                # Tracking the worker (class 0) is the most reliable way to count the sacks
                results = model(frame, verbose=False, classes=[0])[0]
                detections = sv.Detections.from_ultralytics(results)
                
                detections = tracker.update_with_detections(detections)
                line_zone.trigger(detections)
                
                annotated_frame = box_annotator.annotate(scene=frame.copy(), detections=detections)
                annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections)
                line_annotator.annotate(frame=annotated_frame, line_counter=line_zone)
                
                # Combine in/out to ensure we catch them no matter which direction they walk
                total_count = line_zone.in_count + line_zone.out_count
                cv2.putText(annotated_frame, f"Sacks: {total_count}", (50, 80), 
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)
                
                sink.write_frame(frame=annotated_frame)

        print(f"✅ Saved! Final Count: {line_zone.in_count + line_zone.out_count}\n")

if __name__ == "__main__":
    os.makedirs("data/output", exist_ok=True)

    # Simplified configuration. The script handles the coordinates automatically now.
    my_scenarios = [
        {"input": "data/input/Problem Statement Scenario1.mp4", "output": "data/output/Result1.mp4"},
        {"input": "data/input/Problem Statement Scenario2.mp4", "output": "data/output/Result2.mp4"},
        {"input": "data/input/Problem Statement Scenario3.mp4", "output": "data/output/Result3.mp4"}
    ]

    process_bag_counting(my_scenarios)