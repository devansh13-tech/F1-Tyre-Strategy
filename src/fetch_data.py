import requests
import pandas as pd
import re

from requests_cache import Path
from pathlib import Path

BASE_URL = "https://api.openf1.org/v1"


params = {
    "year": 2024,
    "country_name": "Bahrain",
    "session_name": "Race"
}


response = requests.get(
    f"{BASE_URL}/sessions",
    params=params,
    timeout=30
)


response.raise_for_status()

sessions = response.json()

if not sessions:
    raise ValueError("2024 Bahrain Grand Prix Race not found.")


session = sessions[0]


print("Event:", session.get("country_name"))
print("Location:", session.get("location"))
print("Session:", session.get("session_name"))
print("Year:", session.get("year"))
print("Session Key:", session.get("session_key"))
print("Meeting Key:", session.get("meeting_key"))
print("Date:", session.get("date_start"))


lap_params = {
    "session_key": session["session_key"]
}

lap_response = requests.get(
    f"{BASE_URL}/laps",
    params=lap_params,
    timeout=30
)


lap_response.raise_for_status()


lap_data = lap_response.json()


if not lap_data:
    raise ValueError("No lap data found for this race.")


print("\nLap data retrieved successfully!")
print("Total lap records:", len(lap_data))

print("\nFirst three lap records:")
for lap in lap_data[:3]:
    print(lap)


    # Fetch tyre stint data
stint_params = {
    "session_key": session["session_key"]
}

stint_response = requests.get(
    f"{BASE_URL}/stints",
    params=stint_params,
    timeout=30
)

# Check the response
stint_response.raise_for_status()

# Convert response into Python data
stint_data = stint_response.json()

if not stint_data:
    raise ValueError("No tyre stint data found.")

# Display tyre information
print("\nTyre stint data retrieved successfully!")
print("Total stints:", len(stint_data))

print("\nFirst three stints:")
for stint in stint_data[:3]:
    print(stint)

    # Fetch pit-stop data
pit_params = {
    "session_key": session["session_key"]
}

pit_response = requests.get(
    f"{BASE_URL}/pit",
    params=pit_params,
    timeout=30
)

# Check the response
pit_response.raise_for_status()

# Convert JSON into Python data
pit_data = pit_response.json()

if not pit_data:
    raise ValueError("No pit-stop data found.")

# Display pit-stop information
print("\nPit-stop data retrieved successfully!")
print("Total pit stops:", len(pit_data))

print("\nFirst three pit stops:")
for pit in pit_data[:3]:
    print(pit)

# Convert API responses into DataFrames
laps_df = pd.DataFrame(lap_data)
stints_df = pd.DataFrame(stint_data)
pit_df = pd.DataFrame(pit_data)
# Save original pit-stop data
pit_df.to_csv("data/raw/pit_stops.csv", index=False)

print("\nPit-stop data saved successfully!")

# Select only the tyre information needed for merging
stints_for_merge = stints_df[
    [
        "driver_number",
        "stint_number",
        "lap_start",
        "lap_end",
        "compound",
        "tyre_age_at_start"
    ]
]

# Match lap records with tyre stints using driver number
candidates = laps_df.merge(
    stints_for_merge,
    on="driver_number",
    how="left"
)

# Keep laps belonging to the matching stint
combined_laps = candidates[
    (candidates["lap_number"] >= candidates["lap_start"]) &
    (candidates["lap_number"] <= candidates["lap_end"])
].copy()

# Calculate tyre age for each lap
combined_laps["tyre_age"] = (
    combined_laps["tyre_age_at_start"] +
    combined_laps["lap_number"] -
    combined_laps["lap_start"]
)

# Sort the combined data
combined_laps = combined_laps.sort_values(
    ["driver_number", "lap_number"]
).reset_index(drop=True)

# Check the combined dataset
print("\nCombined lap and tyre data")
print("Total combined records:", len(combined_laps))

print(
    "Unique driver-laps:",
    combined_laps[["driver_number", "lap_number"]]
    .drop_duplicates().shape[0]
)

print(
    "Duplicate driver-lap matches:",
    combined_laps.duplicated(
        subset=["driver_number", "lap_number"]
    ).sum()
)

print("\nCombined dataset preview:")
print(
    combined_laps[
        [
            "driver_number",
            "lap_number",
            "lap_duration",
            "compound",
            "tyre_age",
            "stint_number"
        ]
    ].head(10)
)


print("\nPit-stop records available:", len(pit_df))

# Fetch race-control data
race_control_response = requests.get(
    f"{BASE_URL}/race_control",
    params={"session_key": session["session_key"]},
    timeout=30
)

race_control_response.raise_for_status()

race_control_data = race_control_response.json()

race_control_df = pd.DataFrame(race_control_data)

print("\nRace-control data retrieved!")
print("Total race-control messages:", len(race_control_df))

if not race_control_df.empty:

    print("\nMessage categories:")
    print(race_control_df["category"].value_counts(dropna=False))

    print("\nFlag records:")
    flag_columns = [
        "lap_number",
        "category",
        "flag",
        "scope",
        "sector",
        "message"
    ]

    print(
        race_control_df[
            race_control_df["flag"].notna()
        ][flag_columns].to_string(index=False)
    )

# Check data quality before cleaning
print("\nData quality checks:")
print("Missing lap times:", combined_laps["lap_duration"].isna().sum())
print("Missing compounds:", combined_laps["compound"].isna().sum())
print("Missing tyre ages:", combined_laps["tyre_age"].isna().sum())
print("Pit-out laps:", laps_df["is_pit_out_lap"].sum())

# Inspect non-flag race-control messages
other_messages = race_control_df[
    ~race_control_df["category"].isin(
        ["Flag", "Drs", "SessionStatus"]
    )
]

print("\nOther race-control events:")

print(
    other_messages[
        ["lap_number", "category", "message"]
    ].to_string(index=False)
)

# Check sector timing completeness
sector_columns = [
    "duration_sector_1",
    "duration_sector_2",
    "duration_sector_3"
]

print("\nMissing sector timings:")
print(combined_laps[sector_columns].isna().sum())

# Inspect other race-control events before cleaning

events_to_review = race_control_df[
    race_control_df["category"].isin(
        ["Other", "CarEvent", "SafetyCar", "SessionStatus"]
    )
]

print("\nOther race-control events:")

print(
    events_to_review[
        ["lap_number", "category", "message"]
    ].to_string(index=False)
)

# Inspect caution flags
caution_flags = race_control_df[
    race_control_df["flag"].isin(
        ["YELLOW", "DOUBLE YELLOW", "RED"]
    )
]

print("\nCaution flag records:")

print(
    caution_flags[
        ["lap_number", "flag", "scope", "sector", "message"]
    ].to_string(index=False)
)

# Check sector timing completeness
sector_columns = [
    "duration_sector_1",
    "duration_sector_2",
    "duration_sector_3"
]

print("\nMissing sector timings:")
print(combined_laps[sector_columns].isna().sum())

# STEP 1: GREEN-FLAG CONDITION FILTERING

# Sort race-control messages chronologically
race_control_sorted = race_control_df.copy()

race_control_sorted["date"] = pd.to_datetime(
    race_control_sorted["date"],
    utc=True,
    errors="coerce"
)

race_control_sorted = race_control_sorted.sort_values("date")

# Select relevant track and sector flag messages
flag_events = race_control_sorted[
    (race_control_sorted["category"] == "Flag") &
    (race_control_sorted["scope"].isin(["Track", "Sector"]))
].copy()

# Store active cautions
active_cautions = {}

# Store affected laps
affected_laps = set()

for _, event in flag_events.iterrows():

    flag = str(event["flag"]).strip().upper()
    scope = str(event["scope"]).strip().upper()
    lap = event["lap_number"]

    if pd.isna(lap):
        continue

    lap = int(lap)

    sector = (
        int(event["sector"])
        if scope == "SECTOR" and pd.notna(event["sector"])
        else None
    )

    key = (scope, sector)

    # Caution begins
    if flag in ["YELLOW", "DOUBLE YELLOW", "RED"]:

        if key not in active_cautions:
            active_cautions[key] = lap

    # Caution ends
    elif flag == "CLEAR":

        if key in active_cautions:

            start_lap = active_cautions.pop(key)

            affected_laps.update(
                range(start_lap, lap + 1)
            )

# Handle any caution without a corresponding clear message
last_lap = int(combined_laps["lap_number"].max())

for start_lap in active_cautions.values():
    affected_laps.update(
        range(start_lap, last_lap + 1)
    )

affected_laps = sorted(affected_laps)

# Remove caution-affected laps
laps_after_flag_filter = combined_laps[
    ~combined_laps["lap_number"].isin(affected_laps)
].copy()

# Display results
print("\nSTEP 1: GREEN-FLAG FILTERING")

print("Affected laps:", affected_laps)
print("Records before:", len(combined_laps))
print("Records after:", len(laps_after_flag_filter))
print(
    "Records removed:",
    len(combined_laps) - len(laps_after_flag_filter)
)
# STEP 2: REMOVE PIT-IN AND PIT-OUT LAPS

# Identify pit-entry laps using OpenF1 pit records
pit_events = pit_df[
    ["driver_number", "lap_number"]
].dropna().drop_duplicates()

# Match driver and lap number
pit_keys = pd.MultiIndex.from_frame(pit_events)

lap_keys = pd.MultiIndex.from_frame(
    laps_after_flag_filter[
        ["driver_number", "lap_number"]
    ]
)

# Identify pit-in laps
pit_in_mask = lap_keys.isin(pit_keys)

# Identify pit-out laps
pit_out_mask = (
    laps_after_flag_filter["is_pit_out_lap"]
    .fillna(False)
    .astype(bool)
)

# Remove both types of laps
pit_lap_mask = pit_in_mask | pit_out_mask

laps_after_pit_filter = laps_after_flag_filter[
    ~pit_lap_mask
].copy()

# Display results
print("\nSTEP 2: PIT-IN AND PIT-OUT FILTERING")

print("Records before:", len(laps_after_flag_filter))
print("Pit-in laps identified:", pit_in_mask.sum())
print("Pit-out laps identified:", pit_out_mask.sum())
print("Laps matching both conditions:",
      (pit_in_mask & pit_out_mask).sum())

print("Records after:", len(laps_after_pit_filter))
print("Records removed:", pit_lap_mask.sum())

# STEP 3: APPLY 107% FASTEST-LAP FILTER

# Find the fastest lap in the current dataset
fastest_lap = laps_after_pit_filter["lap_duration"].min()

# Calculate the 107% threshold
lap_threshold = fastest_lap * 1.07

# Keep laps below the threshold
laps_after_quicklap_filter = laps_after_pit_filter[
    laps_after_pit_filter["lap_duration"] < lap_threshold
].copy()

# Display results
print("\nSTEP 3: 107% FASTEST-LAP FILTERING")

print(f"Fastest lap: {fastest_lap:.3f} seconds")
print(f"107% threshold: {lap_threshold:.3f} seconds")

print("Records before:", len(laps_after_pit_filter))
print("Records after:", len(laps_after_quicklap_filter))

print(
    "Records removed:",
    len(laps_after_pit_filter) - len(laps_after_quicklap_filter)
)

# STEP 4: CHECK TIMING COMPLETENESS

# Required timing columns
timing_columns = [
    "lap_duration",
    "duration_sector_1",
    "duration_sector_2",
    "duration_sector_3"
]

# Check missing values
missing_values = laps_after_quicklap_filter[
    timing_columns
].isna().sum()

print("\nMissing timing values before filtering:")
print(missing_values)

# Keep records with all timing values present
complete_mask = (
    laps_after_quicklap_filter[timing_columns]
    .notna()
    .all(axis=1)
)

# Also ensure timing values are positive
positive_mask = (
    laps_after_quicklap_filter[timing_columns]
    .gt(0)
    .all(axis=1)
)

# Create final timing-complete dataset
clean_laps = laps_after_quicklap_filter[
    complete_mask & positive_mask
].copy()

# Display results
print("\nSTEP 4: TIMING COMPLETENESS")

print("Records before:", len(laps_after_quicklap_filter))
print("Records after:", len(clean_laps))

print(
    "Records removed:",
    len(laps_after_quicklap_filter) - len(clean_laps)
)

print("\nRemaining missing timing values:")
print(clean_laps[timing_columns].isna().sum())

print("\nClean dataset preview:")
print(clean_laps.head(10))


# STEP 5: INSPECT LAP TIMES DELETED BY RACE CONTROL

# Find race-control messages containing the word "DELETED".
deleted_mask = race_control_df["message"].str.contains(
    "DELETED",
    case=False,
    na=False
)

deleted_messages = race_control_df[deleted_mask].copy()

# Show only columns that are available in the data.
display_columns = [
    column
    for column in ["lap_number", "driver_number", "message"]
    if column in deleted_messages.columns
]

print("\nSTEP 5: DELETED LAP-TIME MESSAGES")
print("Messages found:", len(deleted_messages))

print(
    deleted_messages[display_columns].to_string(index=False)
)

# Sort messages by their actual timestamp.
deleted_messages = deleted_messages.sort_values("date")

deleted_lap_records = []
last_deleted_lap = {}

for _, row in deleted_messages.iterrows():

    message = str(row["message"])

    # Extract driver number from messages such as CAR 4 (NOR).
    driver_match = re.search(r"CAR\s+(\d+)", message)

    # Extract explicit lap number, when available.
    lap_match = re.search(r"\bLAP\s+(\d+)\b", message)

    if not driver_match:
        continue

    driver_number = int(driver_match.group(1))

    if lap_match:
        actual_lap = int(lap_match.group(1))

    elif "NEXT LAP" in message.upper() and driver_number in last_deleted_lap:
        actual_lap = last_deleted_lap[driver_number] + 1

    else:
        continue

    last_deleted_lap[driver_number] = actual_lap

    deleted_lap_records.append({
        "driver_number": driver_number,
        "lap_number": actual_lap
    })

# Create a DataFrame of invalidated driver-lap combinations.
deleted_laps_df = pd.DataFrame(deleted_lap_records).drop_duplicates()

print("\nSTEP 6: IDENTIFIED DELETED LAPS")
print("Deleted driver-lap combinations:", len(deleted_laps_df))

print(deleted_laps_df.sort_values(
    ["driver_number", "lap_number"]
).to_string(index=False))

# Check which deleted laps are still present in clean_laps.
matching_deleted_laps = clean_laps.merge(
    deleted_laps_df,
    on=["driver_number", "lap_number"],
    how="inner"
)

print("\nDeleted laps currently present in clean_laps:")
print("Records to remove:", len(matching_deleted_laps))

print(
    matching_deleted_laps[
        ["driver_number", "lap_number", "lap_duration"]
    ].to_string(index=False)
)

# Count records before removal.
records_before = len(clean_laps)

# Create keys using driver number and lap number.
deleted_keys = pd.MultiIndex.from_frame(
    deleted_laps_df[["driver_number", "lap_number"]]
)

clean_keys = pd.MultiIndex.from_frame(
    clean_laps[["driver_number", "lap_number"]]
)

# Keep only laps that were not deleted by the stewards.
valid_mask = ~clean_keys.isin(deleted_keys)

clean_laps = clean_laps.loc[valid_mask].copy()

# Verify the result.
records_after = len(clean_laps)

print("\nSTEP 7: DELETED LAP FILTERING")
print("Records before:", records_before)
print("Records removed:", records_before - records_after)
print("Records after:", records_after)

print(
    "Remaining deleted laps:",
    len(clean_laps.merge(
        deleted_laps_df,
        on=["driver_number", "lap_number"],
        how="inner"
    ))
)

print(
    "Duplicate driver-lap records:",
    clean_laps.duplicated(
        ["driver_number", "lap_number"]
    ).sum()
)

# Define the output file.
output_path = Path("data/processed/clean_laps.csv")

# Create the directory if it does not exist.
output_path.parent.mkdir(parents=True, exist_ok=True)

# Save the cleaned dataset.
clean_laps.to_csv(output_path, index=False)

print("\nSTEP 8: DATASET SAVED")
print("File:", output_path)
print("Total records:", len(clean_laps))
print("Total columns:", len(clean_laps.columns))
print("Dataset shape:", clean_laps.shape)