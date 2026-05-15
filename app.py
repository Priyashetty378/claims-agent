import streamlit as st
import os
import json
from openai import OpenAI
from pydantic import BaseModel, Field
from typing import List, Optional
from dotenv import load_dotenv

load_dotenv()

# Initialize OpenAI client (looks for OPENAI_API_KEY in environment variables)
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Define the exact JSON schema using Pydantic
class ExtractedFields(BaseModel):
    policy_number: Optional[str] = None
    policyholder_name: Optional[str] = None
    effective_dates: Optional[str] = None
    incident_date: Optional[str] = None
    incident_time: Optional[str] = None
    incident_location: Optional[str] = None
    incident_description: Optional[str] = None
    claimant: Optional[str] = None
    third_parties: List[str] = []
    contact_details: Optional[str] = None
    asset_type: Optional[str] = None
    asset_id: Optional[str] = None
    estimated_damage: Optional[float] = None
    claim_type: Optional[str] = None
    attachments: List[str] = []
    initial_estimate: Optional[float] = None

class ClaimsAgentResponse(BaseModel):
    extractedFields: ExtractedFields
    missingFields: List[str] = Field(description="Mandatory fields missing: Policy Number, Policyholder Name, Incident Date, Incident Location, Incident Description, Asset Type, Claim Type, Initial Estimate")
    recommendedRoute: str = Field(description="Must be one of: Fast-track, Manual review, Investigation Flag, Specialist Queue")
    reasoning: str = Field(description="Short sentence explaining the routing decision.")

# System Prompt detailing routing logic
SYSTEM_PROMPT = """
You are an AI Insurance Claims Processing Agent. Analyze the provided FNOL text, extract fields, identify missing mandatory fields, and determine the routing.

Routing Hierarchy:
1. Investigation Flag: If description contains words like 'fraud', 'inconsistent', 'staged'.
2. Specialist Queue: If claim_type is 'injury'.
3. Manual review: If ANY mandatory field is missing.
4. Fast-track: If estimated_damage OR initial_estimate is < 25000 and rules 1-3 don't apply.
"""

def process_fnol(text: str):
    try:
        completion = client.beta.chat.completions.parse(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text}
            ],
            response_format=ClaimsAgentResponse,
        )
        return completion.choices[0].message.parsed
    except Exception as e:
        st.error(f"Error calling OpenAI API: {e}")
        return None

# Streamlit UI
st.set_page_config(page_title="Claims Agent", layout="wide")
st.title("🤖 Autonomous Insurance Claims Processing Agent")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Input FNOL Text")
    sample_text = st.selectbox("Choose a Quick Sample:", [
        "Select sample...",
        "Fast-track Sample",
        "Missing Fields Sample",
        "Fraud Flag Sample"
    ])
    
    # Pre-populate based on choice
    input_default = ""
    if sample_text == "Fast-track Sample":
        input_default = "Policy: POL-12345. Holder: John Doe. Eff: 01/2026. Date: 05/12/2026. Loc: Highway 1. Car slid on wet road hitting a guardrail. Claimant: John Doe. Asset: 2022 Honda Civic (VIN: 98765). Claim Type: Auto. Estimate: $4,500. No injuries."
    elif sample_text == "Missing Fields Sample":
        input_default = "John Doe called reporting an accident yesterday on Main St. His truck has a dented bumper. Rough estimate is $12,000. He forgot his policy number."
    elif sample_text == "Fraud Flag Sample":
        input_default = "Policy: POL-888. Holder: Jane Smith. Date: 05/14/2026. Location: Parking lot. Claim Type: Auto. Estimate: $30,000. The driver claims another car hit them, but the structural damage looks entirely inconsistent with their story, almost like a staged impact."

    fnol_input = st.text_area("Paste FNOL document details here:", value=input_default, height=300)
    run_button = st.button("Process Claim", type="primary")

with col2:
    st.subheader("Agent Output (JSON)")
    if run_button and fnol_input:
        with st.spinner("Analyzing claim and routing..."):
            result = process_fnol(fnol_input)
            if result:
                # Color code routing for the demo video
                route = result.recommendedRoute
                if route == "Fast-track":
                    st.success(f"Route: {route}")
                elif route in ["Investigation Flag", "Manual review"]:
                    st.error(f"Route: {route}")
                else:
                    st.warning(f"Route: {route}")
                
                st.info(f"**Reasoning:** {result.reasoning}")
                st.json(result.model_dump())