import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageOps
import io

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Document Scanner App",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# --- SESSION STATE INITIALIZATION ---
# This ensures the processed image stays on screen when downloading
if 'processed_img' not in st.session_state:
    st.session_state.processed_img = None
if 'pdf_bytes' not in st.session_state:
    st.session_state.pdf_bytes = None
if 'current_file' not in st.session_state:
    st.session_state.current_file = None

# --- IMAGE PROCESSING FUNCTION ---
def scan_document(image):
    # 1. Correct image orientation based on EXIF data (crucial for mobile uploads)
    image = ImageOps.exif_transpose(image)
    
    # 2. Convert PIL Image to OpenCV format (NumPy array)
    img_array = np.array(image)
    
    # Check if image is RGB or RGBA, convert to BGR for OpenCV
    if len(img_array.shape) == 3:
        if img_array.shape[2] == 4:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
        else:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            
    # 3. Convert to Grayscale
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    
    # 4. Apply Gaussian Blur to reduce noise before thresholding
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 5. Apply Adaptive Thresholding (The "Adobe Scan" effect)
    # This handles uneven lighting by calculating thresholds for smaller regions
    scanned = cv2.adaptiveThreshold(
        blurred, 255, 
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 
        21, 10
    )
    
    # 6. Convert back to PIL Image
    return Image.fromarray(scanned)

def convert_to_pdf(pil_image):
    pdf_buffer = io.BytesIO()
    # Convert to RGB as PDF doesn't support raw grayscale palettes well via PIL save
    rgb_image = pil_image.convert('RGB')
    rgb_image.save(pdf_buffer, format='PDF', resolution=100.0)
    return pdf_buffer.getvalue()

# --- UI / UX ---
st.title("📄 Quick Doc Scanner")
st.markdown("Upload a photo of a document. We'll clean up the lighting, convert it to crisp black and white, and let you download it as a PDF.")
st.divider()

# File Uploader
uploaded_file = st.file_uploader("Upload Document Image", type=['png', 'jpg', 'jpeg'])

# Reset session state if a new file is uploaded
if uploaded_file is not None:
    if st.session_state.current_file != uploaded_file.name:
        st.session_state.processed_img = None
        st.session_state.pdf_bytes = None
        st.session_state.current_file = uploaded_file.name

    # Read the image
    original_image = Image.open(uploaded_file)
    
    # Layout using columns for side-by-side comparison
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Original")
        st.image(original_image, use_container_width=True)
        
        # Action Button
        if st.button("🪄 Enhance & Scan", type="primary", use_container_width=True):
            with st.spinner("Processing document..."):
                # Process the image
                processed_pil = scan_document(original_image)
                st.session_state.processed_img = processed_pil
                
                # Convert to PDF
                st.session_state.pdf_bytes = convert_to_pdf(processed_pil)

    with col2:
        st.subheader("Scanned Result")
        if st.session_state.processed_img is not None:
            st.image(st.session_state.processed_img, use_container_width=True)
            
            # Download Button
            st.download_button(
                label="📥 Download as PDF",
                data=st.session_state.pdf_bytes,
                file_name="scanned_document.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True
            )
        else:
            st.info("Click 'Enhance & Scan' to see the result here.")
else:
    st.session_state.current_file = None
    st.session_state.processed_img = None
    st.session_state.pdf_bytes = None
