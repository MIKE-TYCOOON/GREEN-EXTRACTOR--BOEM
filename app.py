import tempfile
from pathlib import Path

import streamlit as st

from extractor import process_pdf_paths, dataframe_to_excel_bytes


st.set_page_config(
    page_title="Green Bond Extractor",
    page_icon="🌊",
    layout="wide",
)

st.title("Green Bond Extractor")
st.write("Upload BOEM PDF files and download the extracted table as Excel.")

uploaded_files = st.file_uploader(
    "Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True,
)

if not uploaded_files:
    st.stop()

st.write(f"Files uploaded: {len(uploaded_files)}")

if st.button("Run extraction", type="primary"):
    progress_bar = st.progress(0)
    status_box = st.empty()

    def update_progress(done, total, file_name):
        progress_bar.progress(done / total)
        status_box.write(f"Processed {done}/{total}: {file_name}")

    with st.spinner("Extracting..."):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            pdf_paths = []

            for uploaded_file in uploaded_files:
                file_path = tmpdir / Path(uploaded_file.name).name
                file_path.write_bytes(uploaded_file.getbuffer())
                pdf_paths.append(file_path)

            df = process_pdf_paths(
                pdf_paths,
                max_workers=2,
                progress_callback=update_progress,
            )

    status_box.write("Done")
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.download_button(
        label="Download Excel",
        data=dataframe_to_excel_bytes(df),
        file_name="boem_green_project_extraction.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.download_button(
        label="Download CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="boem_green_project_extraction.csv",
        mime="text/csv",
    )
