import streamlit as st
try:
    from ultralytics import YOLO
except ImportError as e:
    st.error(f"Failed to import YOLO: {e}. Ensure ultralytics and opencv-python-headless are installed.") # skill issue
    st.stop()
import cv2
import numpy as np
from PIL import Image
import base64
from io import BytesIO # i dont know what i am but everything breaks without me. pls dont delete me diya

# optional HEIC/AVIF support (only active if the packages are in requirements.txt)
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except Exception as e:
    st.warning(f"HEIC support unavailable: {e}")

# custom title/icon
try:
    im = Image.open("App_Icon.jpg")  # cute squid
    st.set_page_config(page_title="TERRYv1", page_icon=im, layout="centered")
except FileNotFoundError:
    st.set_page_config(page_title="TERRYv1", layout="centered")

# header plus the instructions no one's gonna read anyways
st.title("🧫 TERRYv1")
st.markdown("""
Quantify bacterial colonies with automated YOLO-based object detection and manual human-in-the-loop corrections.""")
st.markdown("""It is **highly recommended** to read the [usage instructions and imaging recommendations](https://github.com/diyavakil/counterplusHITL/blob/main/README.md) before use to ensure the best results. Still having issues, or want to submit suggestions for improvements? [Submit a support ticket](https://github.com/diyavakil/counterplushitl/issues/new) or [send me an email with your query](mailto:dvakil@ucmerced.edu).""")
st.markdown("""A better version of TERRY is coming soon! Stay tuned on this page for announcements and updates.""")

try:
    model = YOLO("weights.pt")  # load weights
except Exception as e:
    st.error(f"Failed to load YOLO model: {e}. Ensure the weights file 'weights.pt' is in the correct directory.") # skill issue 2: electric boogaloo
    st.stop()


def decode_image(uploaded):
    """Decode an uploaded file to a BGR OpenCV image. Tries OpenCV, then PIL."""
    data = uploaded.getvalue()
    info = f"name={uploaded.name}, type={uploaded.type}, size={len(data)} bytes, first bytes={data[:12]!r}"
    if len(data) == 0:
        raise ValueError(f"Uploaded file is empty. [{info}]")

    # try OpenCV first
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is not None:
        return img

    # fall back to PIL (handles HEIC/AVIF/MPO etc. when plugins are installed)
    try:
        pil = Image.open(BytesIO(data)).convert("RGB")
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except Exception as e:
        raise ValueError(f"Failed to decode image (OpenCV and PIL both failed: {e}). [{info}]")


# upload img
uploaded_file = st.file_uploader("Upload an image", type=["png", "heic", "jpeg", "jpg", "bmp", "webp", "tiff", "tif", "dng", "avif", "jp2", "mpo", "pfm"], help="Supported formats: PNG, HEIC, JPEG/JPG, BMP, WEBP, TIFF/TIF, DNG, AVIF, JP2, MPO, PFM")
if uploaded_file is not None:
    try:
        with st.spinner("Loading image..."):
            img = decode_image(uploaded_file)

        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Original Image", use_container_width=True)

        # options for YOLO
        with st.expander("YOLO Detection Options", expanded=True): # expander? i hardly know her
            conf_threshold = st.slider("Confidence threshold", min_value=0.0, max_value=1.0, value=0.0, step=0.01, help="Filter out detections below this confidence level. It is not recommended to adjust this value unless you have a large number of false positive detections. Otherwise, keep it at 0.00.")
            show_conf = st.checkbox("Show confidence values", value=False, help="Display confidence scores for each detected colony. It is recommended to keep this setting off to make it easier to perform the manual corrections.")

        # ---------------------------------------------------------------
        # STEP 1: the button ONLY runs inference and saves results to
        # session_state. Nothing gets displayed in here, because st.button
        # is only True for a single rerun.
        # ---------------------------------------------------------------
        if st.button("Run YOLO Inference"):
            with st.spinner("Running YOLO inference..."): # spinner? she'll get dizzy
                results = model(img)
                img_annotated = img.copy()

                # get bboxes and confidences
                yolo_boxes = results[0].boxes.xyxy.cpu().numpy()
                yolo_confs = results[0].boxes.conf.cpu().numpy()

                # filter by threshold
                mask = yolo_confs >= conf_threshold # prob 0 unless adjusted
                filtered_boxes = yolo_boxes[mask]
                filtered_confs = yolo_confs[mask]

                # draw them cute lil magenta boxes (and confidences if enabled)
                for i, box in enumerate(filtered_boxes):
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(img_annotated, (x1, y1), (x2, y2), (255, 0, 255), 1)
                    if show_conf:
                        conf_text = f"{filtered_confs[i]:.2f}"
                        cv2.putText(img_annotated, conf_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)

                # count colonies (after filtering)
                colony_count = len(filtered_boxes)

                # add auto count in bottom-right corner
                text = f"Auto Colonies: {colony_count}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 3
                thickness = 5 # any higher than this and she too thick
                text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
                text_x = img_annotated.shape[1] - text_size[0] - 10
                text_y = img_annotated.shape[0] - 10
                cv2.putText(img_annotated, text, (text_x, text_y), font, font_scale, (255, 0, 255), thickness) # yummy magenta

                # save annotated img as JPEG bytes for the download button
                ok, jpg_buf = cv2.imencode(".jpg", img_annotated)
                jpg_bytes = jpg_buf.tobytes() if ok else b""

                # resize for the manual-adjustment canvas
                MAX_WIDTH = 1920
                MAX_HEIGHT = 1080
                img_pil = Image.fromarray(cv2.cvtColor(img_annotated, cv2.COLOR_BGR2RGB))
                img_pil.thumbnail((MAX_WIDTH, MAX_HEIGHT), Image.Resampling.LANCZOS)
                width, height = img_pil.size
                buffered = BytesIO()
                img_pil.save(buffered, format="PNG")
                base64_img = base64.b64encode(buffered.getvalue()).decode()

                # store everything the display section needs
                st.session_state['img_annotated'] = img_annotated
                st.session_state['colony_count'] = colony_count
                st.session_state['jpg_bytes'] = jpg_bytes
                st.session_state['canvas_w'] = width
                st.session_state['canvas_h'] = height
                st.session_state['base64_img'] = base64_img

        # ---------------------------------------------------------------
        # STEP 2: display results from session_state. This runs on every
        # rerun, so changing the slider/checkbox no longer wipes the page.
        # ---------------------------------------------------------------
        if 'img_annotated' in st.session_state:
            colony_count = st.session_state['colony_count']
            width = st.session_state['canvas_w']
            height = st.session_state['canvas_h']
            base64_img = st.session_state['base64_img']

            st.image(cv2.cvtColor(st.session_state['img_annotated'], cv2.COLOR_BGR2RGB), caption="Annotated Image (Auto Detections)", use_container_width=True)

            st.download_button(
                label="Download Annotated Image (Auto Only)",
                data=st.session_state['jpg_bytes'],
                file_name="annotated_image_auto.jpg",
                mime="image/jpeg"
            )

            # manual adjustments section
            st.subheader("Manual Adjustments")
            st.info("Click on the image to add red dots for missed colonies. Use the buttons to manage your edits.")

            mime_type = "image/png"

            # HTML and JavaScript for canvas with controls
            html_code = f"""
            <div style="text-align: center;">
                <canvas id="canvas" width="{width}" height="{height}" style="max-width: 100%; height: auto; border:1px solid #000000; display: block; margin: 0 auto;"></canvas>
                <div id="count" style="margin: 10px; padding: 10px; background-color: white; color: black; border: 1px solid #ccc; border-radius: 5px; display: inline-block;">
                    Manual additions: 0 | Total colonies: {colony_count}
                </div>
                <div style="margin-top: 10px;">
                    <button id="undo" title="Remove the last red dot added" style="margin: 5px; padding: 8px 16px; background-color: #f0f0f0; border: 1px solid #ccc; border-radius: 4px;">Undo Last Dot</button>
                    <button id="clear" title="Remove all red dots, keeping current image" style="margin: 5px; padding: 8px 16px; background-color: #f0f0f0; border: 1px solid #ccc; border-radius: 4px;">Clear All Dots</button>
                    <button id="download" title="Download the image with all annotations" style="margin: 5px; padding: 8px 16px; background-color: #4CAF50; color: white; border: none; border-radius: 4px;">Download Edited Image</button>
                </div>
            </div>
            <script>
            var canvas = document.getElementById('canvas');
            var ctx = canvas.getContext('2d');
            var img = new Image();
            img.src = 'data:{mime_type};base64,{base64_img}';
            var points = [];
            var initial_count = {colony_count};
            function redraw() {{
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                ctx.imageSmoothingEnabled = true;
                ctx.imageSmoothingQuality = 'high';
                ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
                for (var p of points) {{
                    ctx.beginPath();
                    ctx.arc(p.x, p.y, 5, 0, 2 * Math.PI);
                    ctx.fillStyle = 'red';
                    ctx.fill();
                }}
                var manual = points.length;
                var total = initial_count + manual;
                document.getElementById('count').innerText = 'Manual additions: ' + manual + ' | Total colonies: ' + total;
            }}
            img.onload = function() {{
                redraw();
            }};
            canvas.addEventListener('click', function(event) {{
                var rect = canvas.getBoundingClientRect();
                var scaleX = canvas.width / rect.width;
                var scaleY = canvas.height / rect.height;
                var x = (event.clientX - rect.left) * scaleX;
                var y = (event.clientY - rect.top) * scaleY;
                points.push({{x: x, y: y}});
                redraw();
            }});
            document.getElementById('undo').addEventListener('click', function() {{
                points.pop();
                redraw();
            }});
            document.getElementById('clear').addEventListener('click', function() {{
                points = [];
                redraw();
            }});
            document.getElementById('download').addEventListener('click', function() {{
                var link = document.createElement('a');
                link.download = 'edited_image.png';
                link.href = canvas.toDataURL('image/png');
                link.click();
            }});
            </script>
            """

            # render the HTML in Streamlit within a centered column
            col1, col2, col3 = st.columns([1, 6, 1])  # adjust column ratios to center content
            with col2:
                st.components.v1.html(html_code, height=height + 150)

    except Exception as e:
        st.error(f"Error processing image: {e}. Try uploading a different image or checking the file format.")
