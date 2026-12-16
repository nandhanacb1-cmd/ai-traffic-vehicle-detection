import streamlit as st
st.title("🚗 AI Traffic Vehicle Analyzer")
st.write("Upload a traffic image or video to detect vehicles"
)

uploaded_file=st.file_uploader(
    "Upload a traffic image or video",
    type=["jpg",
          "png"
          "jpeg",
          "mp4",
          "avi"
    ]
)

if uploaded_file:
    st.success("File uploaded succesfully")

    st.write(uploaded_file.name)