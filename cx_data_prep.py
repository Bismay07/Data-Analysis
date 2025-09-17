# Requirements: pandas, numpy

import sys
import time
import pandas as pd
import numpy as np


def print_progress(message, progress, bar_length=40):
    """
    Print a single-line ASCII progress bar with a message.
    progress: float between 0 and 1
    """
    progress = max(0.0, min(1.0, float(progress)))
    filled_len = int(round(bar_length * progress))
    bar = '#' * filled_len + '-' * (bar_length - filled_len)
    pct_text = f"{int(progress*100):3d}%"
    sys.stdout.write(f"\r{message.ljust(40)} |{bar}| {pct_text}")
    sys.stdout.flush()
    if progress >= 1.0:
        sys.stdout.write("\n")
# ---------------------------
# Config
# ---------------------------

np.random.seed(42)
n = 5000  # number of synthetic records
customer_feedback_path = "Dataset/customer_feedback.csv"
chatbot_logs_path = "Dataset/chatbot_logs.csv"

# ---------------------------
# Data Cleaning & Preprocessing
# ---------------------------
print("Data Cleaning & Preprocessing are in process")
print_progress("Starting...", 0.0)

# small helper to step progress through N steps
def step_progress(step_idx, total_steps, msg):
    print_progress(msg, step_idx / total_steps)


# We'll use 7 logical steps for visualization
TOTAL_STEPS = 7
current_step = 0
# ---------------------------
# Step 1: Read CSVs
# ---------------------------
step_progress(current_step, TOTAL_STEPS, "Reading CSV files")
try:
    customer_feedback = pd.read_csv(customer_feedback_path)
    chatbot_logs = pd.read_csv(chatbot_logs_path)
except FileNotFoundError as e:
    # show error and exit cleanly
    print()
    print(f"ERROR: {e}")
    print("Make sure Dataset/customer_feedback.csv and Dataset/chatbot_logs.csv exist.")
    sys.exit(1)

current_step += 1
step_progress(current_step, TOTAL_STEPS, "CSV files loaded")

# ---------------------------
# Step 2: Parse Date column
# ---------------------------

customer_feedback["Date"] = pd.to_datetime(customer_feedback["Date"], errors="coerce")
current_step += 1
step_progress(current_step, TOTAL_STEPS, "Parsed Date column")

# ---------------------------
# Step 3: Extract useful date information
# ---------------------------
customer_feedback["Year"] = customer_feedback["Date"].dt.year
customer_feedback["Month"] = customer_feedback["Date"].dt.month
customer_feedback["Quarter"] = customer_feedback["Date"].dt.to_period("Q")
current_step += 1
step_progress(current_step, TOTAL_STEPS, "Extracted Year/Month/Quarter")

# ---------------------------
# Step 4: Flags & numeric mappings
# ---------------------------
customer_feedback["Resolved_Flag"] = customer_feedback["Resolved"].map({"Yes": 1, "No": 0})

customer_feedback["NPS_Score"] = customer_feedback["NPS"].map({"Promoter": 1, "Passive": 0, "Detractor": -1}) # NPS numeric mapping: Promoter=1, Passive=0, Detractor=-1

if "Resolution_Time" in customer_feedback.columns:
    customer_feedback["Resolution_Time"] = customer_feedback["Resolution_Time"].clip(lower=1)

current_step += 1
step_progress(current_step, TOTAL_STEPS, "Computed Resolved & NPS flags")

# ---------------------------
# Step 5: Chatbot logs preprocessing
# ---------------------------
chatbot_logs["Resolution_Flag"] = chatbot_logs["Resolution_Status"].map({"Resolved": 1, "Escalated": 0, "Dropped": -1})
chatbot_logs["Escalated_Flag"] = (chatbot_logs["Resolution_Status"] == "Escalated").astype(int)
current_step += 1
step_progress(current_step, TOTAL_STEPS, "Processed chatbot logs")

# ---------------------------
# Step 6: Merge datasets
# ---------------------------
merged_data = pd.merge(customer_feedback, chatbot_logs, on="Customer_ID", how="left", suffixes=("_fb", "_chat"))
current_step += 1
step_progress(current_step, TOTAL_STEPS, "Merged feedback & logs")

# ---------------------------
# Step 7: KPI Aggregation
# ---------------------------
kpi_summary = merged_data.groupby(["Region", "Channel", "Quarter"]).agg(
    avg_csat=("CSAT_Score", "mean"),
    nps_score=("NPS_Score", "mean"),
    resolution_rate=("Resolved_Flag", "mean"),  # fraction resolved
    avg_resolution_time=("Resolution_Time", "mean"),
    escalation_rate=("Escalated_Flag", "mean"),  # fraction of chat logs escalated (NaN -> handled below)
    total_cases=("Customer_ID", "count")
).reset_index()

# If escalation_rate has NaN because no chat logs matched, fill with 0
if "escalation_rate" in kpi_summary.columns:
    kpi_summary["escalation_rate"] = kpi_summary["escalation_rate"].fillna(0)

# Round numeric columns for nicer display
kpi_summary["avg_csat"] = kpi_summary["avg_csat"].round(3)
kpi_summary["nps_score"] = kpi_summary["nps_score"].round(3)
kpi_summary["resolution_rate"] = kpi_summary["resolution_rate"].round(3)
kpi_summary["avg_resolution_time"] = kpi_summary["avg_resolution_time"].round(2)
kpi_summary["escalation_rate"] = kpi_summary["escalation_rate"].round(3)

current_step += 1
step_progress(current_step, TOTAL_STEPS, "Aggregated KPIs")

# ---------------------------
# Save outputs
# ---------------------------
kpi_summary.to_csv("Saved/kpi_summary_by_region_channel_quarter.csv", index=False)
merged_data.to_csv("Saved/merged_cx_dataset.csv", index=False)

# Finalize progress
current_step = TOTAL_STEPS
step_progress(current_step, TOTAL_STEPS, "Saved outputs (CSV files)")

print("\nAll done. Files saved:")
print("- kpi_summary_by_region_channel_quarter.csv")
print("- merged_cx_dataset.csv")