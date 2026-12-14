import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from groq import Groq

# Run: streamlit run app.py
# Set GROQ_API_KEY in .env or .streamlit/secrets.toml (never hardcode it).

st.set_page_config(page_title="Crop Yield Advisory Assistant", page_icon="🌾", layout="wide")

REQUIRED_COLUMNS = [
    "farm_id", "district", "crop", "season",
    "rainfall_mm", "fertilizer_kg", "yield_qtl",
]
NUMERIC_COLUMNS = ["rainfall_mm", "fertilizer_kg", "yield_qtl"]
DEFAULT_MODEL = "llama-3.3-70b-versatile"


def get_api_key():
    key = None
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        pass
    if not key:
        key = os.getenv("GROQ_API_KEY")
    if not key:
        try:
            from dotenv import load_dotenv
            load_dotenv(Path(__file__).resolve().parent / ".env")
            key = os.getenv("GROQ_API_KEY")
        except Exception:
            pass
    return key


def load_and_validate_csv(uploaded_file):
    try:
        data = pd.read_csv(uploaded_file)
    except pd.errors.EmptyDataError:
        raise ValueError("The uploaded CSV is empty.")
    except UnicodeDecodeError:
        raise ValueError("Could not decode the CSV. Save it as UTF-8 and upload again.")
    except Exception as exc:
        raise ValueError(f"Could not read the CSV: {exc}")

    if data.empty:
        raise ValueError("The CSV contains headers but no data rows.")

    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError("Missing required column(s): " + ", ".join(missing))

    data = data[REQUIRED_COLUMNS].copy()
    for column in ["farm_id", "district", "crop", "season"]:
        data[column] = data[column].astype("string").str.strip()
    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # Remove records missing fields required for yield comparisons.
    essential = ["farm_id", "district", "crop", "yield_qtl"]
    invalid = data[essential].isna().any(axis=1)
    for column in essential:
        invalid |= data[column].astype("string").str.strip().eq("")
    removed = int(invalid.sum())
    data = data.loc[~invalid].copy()

    if data.empty:
        raise ValueError("No usable rows remain. Check farm_id, district, crop, and yield_qtl.")
    if (data["yield_qtl"] < 0).any():
        raise ValueError("yield_qtl contains negative values. Correct the CSV and upload again.")
    return data, removed


def generate_groq_advisory(client, model, farm, district_avg, crop_district_avg, language):
    rainfall = f"{farm['rainfall_mm']} mm" if pd.notna(farm["rainfall_mm"]) else "Not available"
    fertilizer = (
        f"{farm['fertilizer_kg']} kg per acre"
        if pd.notna(farm["fertilizer_kg"]) else "Not available"
    )

    prompt = f"""
Prepare a short, farmer-friendly advisory using ONLY these data:
Farm ID: {farm['farm_id']}
District: {farm['district']}
Crop: {farm['crop']}
Season: {farm['season']}
Seasonal rainfall: {rainfall}
Fertilizer used: {fertilizer}
Farm yield: {farm['yield_qtl']} quintals per acre
District average yield (all crops): {district_avg:.2f} quintals per acre
District average for this crop: {crop_district_avg:.2f} quintals per acre

Return exactly these sections:
ENGLISH_ADVISORY:
[2-4 simple sentences, including the farm yield and relevant comparison.]
TRANSLATED_ADVISORY:
[Translate the English advisory into {language}.]
QUESTIONS_FOR_FARMER:
[Give 4-5 short questions in English, followed by the same questions in {language}.]

Important rules:
- Use cautious wording such as "The data suggests..." and "The recorded yield is...".
- Describe only what the data shows; do not claim a definite cause.
- Never recommend pesticides, chemical products, or doses.
- Do not invent missing rainfall or fertilizer values.
- State that local agricultural experts must confirm any action.
- Do not describe the district average as a guaranteed target.
"""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a careful agricultural data assistant. "
                    "Explain recorded data without diagnosing causes or prescribing chemicals."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=900,
    )
    return response.choices[0].message.content or ""


def parse_sections(response):
    expressions = {
        "english": r"ENGLISH_ADVISORY\s*:\s*(.*?)(?=TRANSLATED_ADVISORY\s*:|$)",
        "translated": r"TRANSLATED_ADVISORY\s*:\s*(.*?)(?=QUESTIONS_FOR_FARMER\s*:|$)",
        "questions": r"QUESTIONS_FOR_FARMER\s*:\s*(.*)$",
    }
    parsed = {}
    for name, expression in expressions.items():
        match = re.search(expression, response, flags=re.IGNORECASE | re.DOTALL)
        parsed[name] = match.group(1).strip() if match else ""
    return parsed


# ------------------------------- App -------------------------------

st.title("🌾 Crop Yield Advisory Assistant")
st.caption("Compare farm yields, identify low-yield records, and generate bilingual advisories with Groq.")

with st.sidebar:
    st.header("AI settings")
    model_name = st.text_input("Groq model ID", value=DEFAULT_MODEL)
    language = st.selectbox("Translation language", ["Tamil", "Hindi"])
    st.caption("Configure GROQ_API_KEY in .env or Streamlit secrets.")

uploaded_file = st.file_uploader("Upload crop_yield.csv", type=["csv"])

if uploaded_file is None:
    st.info("Upload a CSV file to start.")
    st.markdown("**Required columns:**")
    st.code(", ".join(REQUIRED_COLUMNS))
    st.stop()

try:
    df, removed_rows = load_and_validate_csv(uploaded_file)
except ValueError as error:
    st.error(str(error))
    st.stop()

if removed_rows:
    st.warning(f"{removed_rows} row(s) were excluded because required comparison fields were missing.")
st.success(f"Loaded {len(df)} usable farm record(s).")

st.subheader("1. Uploaded data preview")
st.dataframe(df, use_container_width=True, hide_index=True)

# All calculations, averages, totals, and filters are performed with pandas.
crop_avg = (
    df.groupby("crop", as_index=False)["yield_qtl"].mean()
    .rename(columns={"yield_qtl": "average_yield_qtl"})
    .sort_values("average_yield_qtl", ascending=False)
)
district_avg = (
    df.groupby("district", as_index=False)["yield_qtl"].mean()
    .rename(columns={"yield_qtl": "district_average_qtl"})
    .sort_values("district_average_qtl", ascending=False)
)
district_crop_avg = (
    df.groupby(["district", "crop"], as_index=False)["yield_qtl"].mean()
    .rename(columns={"yield_qtl": "average_yield_qtl"})
    .sort_values(["district", "crop"])
)

# Project rule: below 80% of the overall district average (all crops).
df = df.merge(district_avg, on="district", how="left")
df["low_yield_threshold_qtl"] = df["district_average_qtl"] * 0.80
df["is_low_yield"] = df["yield_qtl"] < df["low_yield_threshold_qtl"]
low_yield = df.loc[df["is_low_yield"]].copy().sort_values("yield_qtl")

st.subheader("2. Yield summary")
m1, m2, m3 = st.columns(3)
m1.metric("Total farms", f"{len(df):,}")
m2.metric("Overall average yield", f"{df['yield_qtl'].mean():.2f} qtl/acre")
m3.metric("Low-yield farms", f"{len(low_yield):,}")

left, right = st.columns(2)
with left:
    st.markdown("**Average yield by crop**")
    st.dataframe(crop_avg.round(2), use_container_width=True, hide_index=True)
with right:
    st.markdown("**Average yield by district**")
    st.dataframe(district_avg.round(2), use_container_width=True, hide_index=True)

st.markdown("**Average yield by district and crop**")
st.dataframe(district_crop_avg.round(2), use_container_width=True, hide_index=True)

st.subheader("3. District comparison chart")
st.bar_chart(district_avg.set_index("district")[["district_average_qtl"]])

st.subheader("4. Low-yield farm table")
st.caption("A farm is flagged when its yield is below 80% of its district's overall average.")
if low_yield.empty:
    st.success("No farms are below the 80% district-average threshold.")
else:
    table_columns = [
        "farm_id", "district", "crop", "season", "rainfall_mm",
        "fertilizer_kg", "yield_qtl", "district_average_qtl", "low_yield_threshold_qtl",
    ]
    st.dataframe(low_yield[table_columns].round(2), use_container_width=True, hide_index=True)
    st.download_button(
        "Download low-yield farms CSV",
        data=low_yield[table_columns].to_csv(index=False).encode("utf-8"),
        file_name="low_yield_farms.csv",
        mime="text/csv",
    )

st.subheader("5. AI advisory (Groq API)")
if low_yield.empty:
    st.info("No low-yield farm is available for advisory generation.")
else:
    farm_ids = low_yield["farm_id"].astype(str).tolist()
    selected_id = st.selectbox("Select a low-yield farm", farm_ids)
    farm = low_yield.loc[low_yield["farm_id"].astype(str) == selected_id].iloc[0]

    matching_crop_avg = district_crop_avg.loc[
        (district_crop_avg["district"] == farm["district"])
        & (district_crop_avg["crop"] == farm["crop"]),
        "average_yield_qtl",
    ]
    crop_district_value = (
        float(matching_crop_avg.iloc[0])
        if not matching_crop_avg.empty else float(farm["district_average_qtl"])
    )

    a, b, c = st.columns(3)
    a.metric("Farm yield", f"{farm['yield_qtl']:.2f} qtl/acre")
    b.metric("District average", f"{farm['district_average_qtl']:.2f} qtl/acre")
    c.metric("80% threshold", f"{farm['low_yield_threshold_qtl']:.2f} qtl/acre")

    if st.button("Generate advisory with Groq", type="primary"):
        api_key = get_api_key()
        if not api_key:
            st.error(
                "GROQ_API_KEY was not found. Add it to .env or "
                ".streamlit/secrets.toml, then restart the app."
            )
        elif not model_name.strip():
            st.error("Enter a Groq model ID in the sidebar.")
        else:
            try:
                groq_client = Groq(api_key=api_key)
                with st.spinner("Generating advisory..."):
                    answer = generate_groq_advisory(
                        groq_client, model_name.strip(), farm,
                        float(farm["district_average_qtl"]),
                        crop_district_value, language,
                    )
                sections = parse_sections(answer)
                if not answer.strip():
                    st.error("Groq returned an empty response. Please try again.")
                elif not sections["english"] or not sections["translated"]:
                    st.warning("The response format was unexpected. Full Groq response:")
                    st.write(answer)
                else:
                    st.session_state["advisory_result"] = {
                        "farm_id": selected_id,
                        "language": language,
                        **sections,
                    }
            except Exception as exc:
                st.error(
                    "Groq request failed. Check your API key, model ID, internet connection, "
                    f"and Groq account limits. Details: {exc}"
                )

    result = st.session_state.get("advisory_result")
    if result and result.get("farm_id") == selected_id:
        st.markdown(f"**Advisory: English and {result['language']}**")
        en_col, regional_col = st.columns(2)
        with en_col:
            st.markdown("##### English")
            st.write(result["english"])
        with regional_col:
            st.markdown(f"##### {result['language']}")
            st.write(result["translated"])
        st.markdown("**Questions to ask the farmer**")
        st.write(result["questions"] or "The model did not return the questions section.")

st.divider()
st.caption(
    "Responsible AI: This app reports patterns in uploaded data; it does not establish the "
    "cause of low yield or recommend pesticides or doses. Local agricultural experts must "
    "confirm any action. Use synthetic or non-confidential data."
)
