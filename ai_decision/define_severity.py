import pandas as pd
import vertexai
from vertexai.generative_models import GenerativeModel, GenerationConfig, SafetySetting, HarmCategory, HarmBlockThreshold
import time
import random

# ========================= CONFIGURATION =========================
PROJECT_ID = "plenary-utility-463205-b7"
LOCATION = "us-west1"          # Strongly recommended for Hong Kong

# Use a stable model
MODEL_NAME = "gemini-2.5-pro"   # or "gemini-2.5-flash" / "gemini-2.5-pro"

MAX_RETRIES = 6
BASE_BACKOFF = 2
MAX_BACKOFF = 90

BATCH_SIZE = 25
SLEEP_BETWEEN_CALLS = 1.5          # Higher delay to reduce empty responses
# ================================================================

# Initialize Vertex AI
vertexai.init(project=PROJECT_ID, location=LOCATION)

# Create model with safety settings (this helps reduce blocked/empty responses)
safety_settings = [
    SafetySetting(
        category=HarmCategory.HARM_CATEGORY_HARASSMENT,
        threshold=HarmBlockThreshold.BLOCK_ONLY_HIGH,
    ),
    SafetySetting(
        category=HarmCategory.HARM_CATEGORY_HATE_SPEECH,
        threshold=HarmBlockThreshold.BLOCK_ONLY_HIGH,
    ),
    SafetySetting(
        category=HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        threshold=HarmBlockThreshold.BLOCK_ONLY_HIGH,
    ),
    SafetySetting(
        category=HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        threshold=HarmBlockThreshold.BLOCK_ONLY_HIGH,
    ),
]

model = GenerativeModel(
    model_name=MODEL_NAME,
    safety_settings=safety_settings,
)

generation_config = GenerationConfig(
    temperature=0.2,
    max_output_tokens=200,
    candidate_count=1,
)

def get_severity_from_gemini(eng_text, row_index):
    if pd.isna(eng_text) or str(eng_text).strip() == "":
        return 1

    prompt = f"""
You are an expert traffic incident severity classifier for Hong Kong roads.

Incident description:
{eng_text}

Classify the severity as a single number:
1 = Low severity 
2 = Medium severity 
3 = High severity 
4 = Extreme High severity 

Just decide 1-4 by yourself is ok, no restrictions
Return **only** the number 1, 2, 3 or 4. Nothing else.
"""

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = model.generate_content(
                prompt,
                generation_config=generation_config
            )

            # Safe text extraction
            if response and response.text:
                text = response.text.strip()
                print(f"Row {row_index} | Raw: '{text}'")   # Debug - you can comment out later

                for char in text:
                    if char in ['1', '2', '3', '4']:
                        return int(char)

                print(f"Row {row_index}: No valid digit in response → fallback 2")
                return 2
            else:
                # Empty response
                if attempt < MAX_RETRIES:
                    wait = min(BASE_BACKOFF * (2 ** attempt) + random.uniform(0, 2), MAX_BACKOFF)
                    print(f"Row {row_index}: Empty response (attempt {attempt+1}). Retrying in {wait:.1f}s...")
                    time.sleep(wait)
                    continue
                else:
                    print(f"Row {row_index}: Empty after retries → fallback to 2")
                    return 2

        except Exception as e:
            error_str = str(e).lower()
            if "429" in error_str or "resource exhausted" in error_str or "too many requests" in error_str:
                if attempt == MAX_RETRIES:
                    print(f"Row {row_index}: Rate limit persistent → fallback 2")
                    return 2
                wait = min(BASE_BACKOFF * (2 ** attempt) + random.uniform(0, 3), MAX_BACKOFF)
                print(f"Row {row_index}: Rate limit hit. Waiting {wait:.1f}s...")
                time.sleep(wait)
                continue
            else:
                print(f"Row {row_index}: Error: {e}")
                if attempt < MAX_RETRIES:
                    time.sleep(4)
                    continue
                return 2

    return 2


# ====================== MAIN PROCESSING ======================
df = pd.read_csv('full_filtered_with_lat_lng_no_sn.csv')
df['severity_numeric'] = pd.to_numeric(df['severity_numeric'], errors='coerce')

to_process = df[~df['severity_numeric'].isin([1, 2, 3])].copy()

print(f"Starting severity classification for {len(to_process)} rows...")
print(f"Model: {MODEL_NAME} | Location: {LOCATION}\n")

updated_count = 0

for idx, row in to_process.iterrows():
    severity = get_severity_from_gemini(row['eng_text'], idx)
    df.at[idx, 'severity_numeric'] = severity
    updated_count += 1

    if updated_count % BATCH_SIZE == 0:
        print(f"Progress: {updated_count} rows processed | Saving...")
        df.to_csv('full_filtered_with_lat_lng_vertex_severity_2.csv', index=False)

    time.sleep(SLEEP_BETWEEN_CALLS)

# Final save
df.to_csv('full_filtered_with_lat_lng_vertex_severity_2.csv', index=False)

print("\n✅ Processing completed!")
print(f"Total rows updated: {updated_count}")
print("Saved as: full_filtered_with_lat_lng_vertex_severity_2.csv")