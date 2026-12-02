
import streamlit as st
import torch
import html
import re

import pandas as pd

from transformers import pipeline


# =====================================================
# APPLICATION CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="NER | Entity Recognition",
    page_icon="🔍",
    layout="wide"
)

MODEL_ID = "Sameer63343/ner-distilbert-ontonotes5"


# =====================================================
# ENTITY COLORS
# =====================================================

ENTITY_COLORS = {
    "PERSON": "#2563EB",
    "ORG": "#9333EA",
    "GPE": "#059669",
    "LOC": "#0D9488",
    "DATE": "#D97706",
    "TIME": "#EA580C",
    "MONEY": "#16A34A",
    "PERCENT": "#DB2777",
    "EVENT": "#7C3AED",
    "PRODUCT": "#0891B2",
    "FAC": "#64748B",
    "LAW": "#DC2626",
    "NORP": "#C026D3",
    "CARDINAL": "#475569",
    "ORDINAL": "#A16207",
    "QUANTITY": "#0F766E",
    "LANGUAGE": "#4F46E5",
    "WORK_OF_ART": "#BE185D"
}


# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_ner_model():

    device = 0 if torch.cuda.is_available() else -1

    ner = pipeline(
        "token-classification",
        model=MODEL_ID,
        tokenizer=MODEL_ID,
        aggregation_strategy="simple",
        device=device
    )

    return ner


# =====================================================
# SPLIT LONG DOCUMENTS INTO CHUNKS
# =====================================================

def split_into_chunks(text, max_chars=700, overlap=80):

    chunks = []
    start = 0

    while start < len(text):

        end = min(start + max_chars, len(text))

        if end < len(text):
            boundary = text.rfind(" ", start + max_chars // 2, end)

            if boundary > start:
                end = boundary

        chunks.append((start, text[start:end]))

        if end >= len(text):
            break

        start = max(start + 1, end - overlap)

    return chunks


# =====================================================
# ENTITY EXTRACTION
# =====================================================


def extract_entities(text, ner):

    chunks = split_into_chunks(text, max_chars=700, overlap=80)

    entities = []
    seen = set()

    for offset, chunk in chunks:

        # Run NER without unsupported pipeline arguments
        results = ner(chunk)

        for item in results:

            start = item["start"] + offset
            end = item["end"] + offset
            entity_type = item["entity_group"]

            key = (start, end, entity_type)

            if key in seen:
                continue

            seen.add(key)

            entities.append({
                "Entity": text[start:end],
                "Type": entity_type,
                "Confidence": round(float(item["score"]), 4),
                "Start": start,
                "End": end
            })

    entities.sort(key=lambda x: (x["Start"], x["End"]))

    return entities



# =====================================================
# HIGHLIGHT ENTITIES
# =====================================================

def highlight_entities(text, entities):

    highlighted = []
    current_position = 0

    for entity in entities:

        start = entity["Start"]
        end = entity["End"]

        if start < current_position:
            continue

        highlighted.append(
            html.escape(text[current_position:start])
        )

        color = ENTITY_COLORS.get(
            entity["Type"],
            "#475569"
        )

        highlighted.append(
            f'<span style="background-color:{color};'
            f'color:white;padding:3px 6px;'
            f'border-radius:4px;margin:2px;'
            f'font-weight:600;"'
            f' title="{entity["Type"]}">'
            f'{html.escape(entity["Entity"])}'
            f'<sup style="font-size:10px;">'
            f' {entity["Type"]}</sup></span>'
        )

        current_position = end

    highlighted.append(
        html.escape(text[current_position:])
    )

    return "".join(highlighted)


# =====================================================
# HEADER
# =====================================================

st.title("🔍 Named Entity Recognition System By Sameer Haroon")

st.caption(
    "Automatically identify and extract important entities "
    "from your text documents using Transformer-based AI."
)

st.divider()


# =====================================================
# INPUT SECTION
# =====================================================

st.subheader("Input Document")

uploaded_file = st.file_uploader(
    "Upload a text document",
    type=["txt"]
)

text_input = st.text_area(
    "Or enter your text here",
    height=180,
    placeholder="Paste your document text here..."
)

if uploaded_file is not None:

    try:
        document_text = uploaded_file.getvalue().decode("utf-8")
    except UnicodeDecodeError:
        document_text = uploaded_file.getvalue().decode(
            "utf-8",
            errors="replace"
        )

elif text_input.strip():
    document_text = text_input

else:
    document_text = ""


analyze = st.button(
    "Analyze Document",
    type="primary",
    use_container_width=True
)


# =====================================================
# PROCESS DOCUMENT
# =====================================================

if analyze:

    if not document_text.strip():

        st.warning("Please upload a document or enter some text.")

    else:

        try:

            with st.spinner("Loading model and analyzing document..."):

                ner = load_ner_model()

                entities = extract_entities(
                    document_text,
                    ner
                )

            st.success("Document analysis completed!")

            st.divider()

            # -----------------------------------------
            # SUMMARY
            # -----------------------------------------

            st.subheader("Analysis Summary")

            total_entities = len(entities)

            unique_types = len(
                set(e["Type"] for e in entities)
            )

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Entities", total_entities)
            col2.metric("Entity Categories", unique_types)
            col3.metric(
                "Document Words",
                len(document_text.split())
            )

            # -----------------------------------------
            # HIGHLIGHTED TEXT
            # -----------------------------------------

            st.subheader("Highlighted Document")

            highlighted_text = highlight_entities(
                document_text,
                entities
            )

            st.markdown(
                f"""
                <div style="
                    background-color: #F1F5F9;
                    color: #172033;
                    padding: 22px;
                    border-radius: 10px;
                    line-height: 2.1;
                    font-size: 15px;
                    white-space: pre-wrap;
                    overflow-wrap: anywhere;
                ">
                {highlighted_text}
                </div>
                """,
                unsafe_allow_html=True
            )

            # -----------------------------------------
            # ENTITY RESULTS
            # -----------------------------------------

            st.subheader("Extracted Entities")

            if entities:

                df = pd.DataFrame(entities)

                display_df = df[
                    ["Entity", "Type", "Confidence"]
                ].copy()

                display_df["Confidence"] = (
                    display_df["Confidence"] * 100
                ).round(2).astype(str) + "%"

                st.dataframe(
                    display_df,
                    use_container_width=True,
                    hide_index=True
                )

                # -------------------------------------
                # CATEGORY COUNTS
                # -------------------------------------

                st.subheader("Entity Distribution")

                counts = (
                    df["Type"]
                    .value_counts()
                    .rename_axis("Entity Type")
                    .reset_index(name="Count")
                )

                st.bar_chart(
                    counts,
                    x="Entity Type",
                    y="Count"
                )

                # -------------------------------------
                # DOWNLOAD RESULTS
                # -------------------------------------

                csv = df[
                    ["Entity", "Type", "Confidence", "Start", "End"]
                ].to_csv(index=False)

                st.download_button(
                    "Download Extracted Entities (CSV)",
                    data=csv,
                    file_name="ner_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )

            else:

                st.info("No named entities were detected.")

        except Exception as e:

            st.error(f"An error occurred: {str(e)}")


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "Powered by DistilBERT | Fine-tuned on OntoNotes 5.0 | "
    "Hugging Face Transformers"
)
