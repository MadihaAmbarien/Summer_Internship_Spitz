import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2
import tempfile
import ultralytics
import torch
import os
import time

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="YOLOv8 Segmentation Tester - Mango Counter",
    layout="wide"
)

st.title("🥭 YOLOv8 Segmentation Model Tester - Ripe/Unripe Mango Counter")

# -------------------------------------------------
# MODEL PATH
# -------------------------------------------------
MODEL_PATH = r"C:\Users\HP\OneDrive\Desktop\MANGO_SEG\best (1).pt"

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------
@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

model = load_model()

# -------------------------------------------------
# SIDEBAR INFO
# -------------------------------------------------
st.sidebar.header("Debug Information")

st.sidebar.write("Model Path")
st.sidebar.write(model.ckpt_path)

st.sidebar.write("Ultralytics")
st.sidebar.write(ultralytics.__version__)

st.sidebar.write("Torch")
st.sidebar.write(torch.__version__)

CONF_THRESHOLD = st.sidebar.slider("Confidence Threshold", 0.1, 0.9, 0.6, 0.05)

# -------------------------------------------------
# SHARED SEGMENTATION DRAWING FUNCTION
# -------------------------------------------------
def draw_segmentation(frame_rgb, result, alpha=0.45, mask_color=(180, 0, 255)):
    """
    Takes an RGB frame (numpy array) and a YOLO result object,
    returns the frame with segmentation masks + labels drawn.
    """
    segmented = frame_rgb.copy()
    mask_color = np.array(mask_color, dtype=np.uint8)

    if result.masks is not None:
        masks = result.masks.data.cpu().numpy()

        for i, mask in enumerate(masks):
            mask = cv2.resize(
                mask,
                (frame_rgb.shape[1], frame_rgb.shape[0]),
                interpolation=cv2.INTER_NEAREST
            )
            binary = mask > 0.5

            segmented[binary] = (
                segmented[binary] * (1 - alpha) +
                mask_color * alpha
            ).astype(np.uint8)

            if result.boxes is not None and i < len(result.boxes):
                cls = int(result.boxes.cls[i])
                conf = float(result.boxes.conf[i])
                label = f"{model.names[cls]} {int(conf * 100)}%"

                ys, xs = np.where(binary)
                if len(xs) > 0:
                    cx = int(xs.mean())
                    cy = int(ys.mean())

                    (w, h), _ = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
                    )

                    cv2.rectangle(
                        segmented,
                        (cx - w // 2 - 6, cy - h - 8),
                        (cx + w // 2 + 6, cy + 6),
                        (110, 70, 255),
                        -1
                    )

                    cv2.putText(
                        segmented,
                        label,
                        (cx - w // 2, cy),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA
                    )
    return segmented


def count_by_class(result):
    """Counts detections per class name from a single YOLO result."""
    ripe = 0
    unripe = 0
    if result.boxes is not None:
        for cls_tensor in result.boxes.cls:
            name = model.names[int(cls_tensor)].strip().lower()
            if name == "ripe mango":
                ripe += 1
            elif name == "unripe mango":
                unripe += 1
    return ripe, unripe


def draw_count_overlay(frame_rgb, ripe_count, unripe_count):
    """Draws the ripe/unripe mango tally in the top-right corner of the frame."""
    h, w = frame_rgb.shape[:2]
    lines = [
        (f"Ripe: {ripe_count}", (255, 140, 0)),
        (f"Unripe: {unripe_count}", (60, 200, 60)),
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.9
    thickness = 2
    padding = 12
    line_gap = 14

    sizes = [cv2.getTextSize(text, font, scale, thickness)[0] for text, _ in lines]
    box_w = max(s[0] for s in sizes) + padding * 2
    line_h = max(s[1] for s in sizes)
    box_h = padding * 2 + line_h * len(lines) + line_gap * (len(lines) - 1)

    x2, y1 = w - 10, 10
    x1, y2 = x2 - box_w, y1 + box_h

    overlay = frame_rgb.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame_rgb, 0.45, 0, dst=frame_rgb)

    y = y1 + padding + line_h
    for text, color in lines:
        size = cv2.getTextSize(text, font, scale, thickness)[0]
        x = x2 - padding - size[0]
        cv2.putText(frame_rgb, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)
        y += line_h + line_gap

    return frame_rgb


# -------------------------------------------------
# MODE SELECTOR
# -------------------------------------------------
mode = st.radio("Select Input Type", ["Image", "Video"], horizontal=True)

# =================================================
# IMAGE MODE
# =================================================
if mode == "Image":

    uploaded_file = st.file_uploader(
        "Upload Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")
        image_np = np.array(image)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Image")
            st.image(image, use_container_width=True)

        temp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
        temp.write(uploaded_file.getvalue())
        temp.close()

        if st.button("Run Segmentation"):

            with st.spinner("Running Model..."):
                results = model.predict(
                    source=temp.name,
                    conf=CONF_THRESHOLD,
                    save=False,
                    verbose=False
                )

            result = results[0]
            segmented = draw_segmentation(image_np, result)

            ripe_count, unripe_count = count_by_class(result)
            segmented = draw_count_overlay(segmented, ripe_count, unripe_count)

            if result.masks is None:
                st.error("No segmentation mask detected.")

            with col2:
                st.subheader("Segmented Output")
                st.image(segmented, use_container_width=True)

            st.subheader("Mango Count")
            count_col1, count_col2 = st.columns(2)
            count_col1.metric("🟠 Ripe Mangoes", ripe_count)
            count_col2.metric("🟢 Unripe Mangoes", unripe_count)

            if result.boxes is not None:
                st.subheader("Detection Details")
                for i, box in enumerate(result.boxes):
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    st.write(f"Detection {i+1}")
                    st.write(f"Class : {model.names[cls]}")
                    st.write(f"Confidence : {conf:.3f}")
                    st.write("---")

            success, buffer = cv2.imencode(
                ".png",
                cv2.cvtColor(segmented, cv2.COLOR_RGB2BGR)
            )

            if success:
                st.download_button(
                    "📥 Download Segmented Image",
                    buffer.tobytes(),
                    file_name="segmented.png",
                    mime="image/png"
                )

            if os.path.exists(temp.name):
                os.remove(temp.name)

# =================================================
# VIDEO MODE
# =================================================
else:

    uploaded_video = st.file_uploader(
        "Upload Video",
        type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded_video:

        # Save uploaded video to a temp file
        in_temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        in_temp.write(uploaded_video.getvalue())
        in_temp.close()

        st.video(in_temp.name)

        skip_frames = st.number_input(
            "Process every Nth frame (higher = faster, less smooth)",
            min_value=1, max_value=10, value=1, step=1
        )

        if st.button("Run Segmentation on Video"):

            cap = cv2.VideoCapture(in_temp.name)

            if not cap.isOpened():
                st.error("Could not open video file.")
            else:
                fps = cap.get(cv2.CAP_PROP_FPS) or 25
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                # Output video writer (mp4)
                out_temp_path = os.path.join(
                    tempfile.gettempdir(), f"segmented_{int(time.time())}.mp4"
                )
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(out_temp_path, fourcc, fps, (width, height))

                # UI placeholders for live processing view
                st.subheader("Live Processing")
                frame_placeholder = st.empty()
                progress_bar = st.progress(0)
                status_text = st.empty()

                st.subheader("Live Mango Count (each mango counted once)")
                count_col1, count_col2 = st.columns(2)
                ripe_metric = count_col1.empty()
                unripe_metric = count_col2.empty()
                ripe_metric.metric("🟠 Ripe Mangoes", 0)
                unripe_metric.metric("🟢 Unripe Mangoes", 0)

                # The cached model instance may hold tracker state from a
                # previously processed video; reset it so track IDs start
                # fresh and don't collide with the new video's mangoes.
                if getattr(model, "predictor", None) is not None:
                    model.predictor = None

                # A mango keeps the same track ID across frames while it's
                # visible, so counting each ID only the first time it's
                # seen avoids counting the same mango multiple times.
                counted_ids = set()
                ripe_count = 0
                unripe_count = 0

                frame_idx = 0
                last_segmented_bgr = None

                while True:
                    ret, frame_bgr = cap.read()
                    if not ret:
                        break

                    frame_idx += 1

                    # Only run the model every Nth frame to save time;
                    # reuse the last result on skipped frames so the
                    # output video still has a frame for every input frame.
                    if (frame_idx - 1) % skip_frames == 0:
                        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

                        results = model.track(
                            source=frame_rgb,
                            conf=CONF_THRESHOLD,
                            persist=True,
                            save=False,
                            verbose=False,
                            tracker="bytetrack.yaml"
                        )
                        result = results[0]

                        if result.boxes is not None and result.boxes.id is not None:
                            ids = result.boxes.id.int().cpu().tolist()
                            classes = result.boxes.cls.int().cpu().tolist()

                            for track_id, cls in zip(ids, classes):
                                if track_id in counted_ids:
                                    continue
                                counted_ids.add(track_id)

                                name = model.names[cls].strip().lower()
                                if name == "ripe mango":
                                    ripe_count += 1
                                elif name == "unripe mango":
                                    unripe_count += 1

                        segmented_rgb = draw_segmentation(frame_rgb, result)
                        segmented_rgb = draw_count_overlay(segmented_rgb, ripe_count, unripe_count)
                        last_segmented_bgr = cv2.cvtColor(segmented_rgb, cv2.COLOR_RGB2BGR)
                    else:
                        segmented_rgb = cv2.cvtColor(last_segmented_bgr, cv2.COLOR_BGR2RGB) \
                            if last_segmented_bgr is not None else frame_bgr

                    # Write frame to output video
                    if last_segmented_bgr is not None:
                        writer.write(last_segmented_bgr)
                    else:
                        writer.write(frame_bgr)

                    # Show live progress in the UI every few frames
                    if frame_idx % max(1, skip_frames) == 0 or frame_idx == total_frames:
                        frame_placeholder.image(
                            segmented_rgb,
                            channels="RGB",
                            use_container_width=True,
                            caption=f"Frame {frame_idx}/{total_frames}"
                        )
                        ripe_metric.metric("🟠 Ripe Mangoes", ripe_count)
                        unripe_metric.metric("🟢 Unripe Mangoes", unripe_count)

                    if total_frames > 0:
                        progress_bar.progress(min(frame_idx / total_frames, 1.0))
                    status_text.write(f"Processing frame {frame_idx} of {total_frames}...")

                cap.release()
                writer.release()

                status_text.write("✅ Done processing video.")
                progress_bar.progress(1.0)
                ripe_metric.metric("🟠 Ripe Mangoes", ripe_count)
                unripe_metric.metric("🟢 Unripe Mangoes", unripe_count)

                st.subheader("Final Unique Mango Count")
                final_col1, final_col2 = st.columns(2)
                final_col1.metric("🟠 Total Ripe Mangoes", ripe_count)
                final_col2.metric("🟢 Total Unripe Mangoes", unripe_count)

                st.subheader("Processed Video")
                st.video(out_temp_path)

                with open(out_temp_path, "rb") as f:
                    st.download_button(
                        "📥 Download Segmented Video",
                        f.read(),
                        file_name="segmented_video.mp4",
                        mime="video/mp4"
                    )

                # Cleanup
                if os.path.exists(in_temp.name):
                    os.remove(in_temp.name)