import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def load_and_clean_data(file_path: str) -> pd.DataFrame:
    """Loads the air raid alerts dataset, drops rows with missing timestamps,

    and parses datetime columns in UTC.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")

    # Objective: Minimize memory footprint by loading only required columns
    cols_to_use = ["started_at", "finished_at", "level", "oblast"]
    df = pd.read_csv(file_path, usecols=cols_to_use)

    # Data Integrity: Drop rows where critical temporal metrics are missing
    df.dropna(subset=["started_at", "finished_at"], inplace=True)

    # Parse to UTC datetime objects
    df["started_at"] = pd.to_datetime(df["started_at"], utc=True)
    df["finished_at"] = pd.to_datetime(df["finished_at"], utc=True)

    # Validation: Remove logical anomalies where end precedes start
    df = df[df["finished_at"] >= df["started_at"]]

    return df


def transform_time_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Converts timestamps to Europe/Kyiv local time, handles DST automatically,

    and calculates alert durations.
    """
    # Timezone Handling: Convert from UTC to Europe/Kyiv (handles DST dynamically)
    df["started_local"] = df["started_at"].dt.tz_convert("Europe/Kyiv")
    df["finished_local"] = df["finished_at"].dt.tz_convert("Europe/Kyiv")

    # Duration Calculation: Exact duration in fractional minutes
    df["duration_minutes"] = (
        df["finished_local"] - df["started_local"]
    ).dt.total_seconds() / 60.0

    return df


def split_cross_midnight_alerts(df: pd.DataFrame) -> pd.DataFrame:
    """Resolves edge cases where alerts cross midnight.

    Splits a single alert into distinct daily intervals to prevent diurnal
    skewing.
    """
    expanded_records = []

    for row in df.itertuples():
        start = row.started_local
        end = row.finished_local

        # If start and end are on the same calendar day, preserve as is
        if start.date() == end.date():
            expanded_records.append(
                {
                    "date": start.date(),
                    "hour": start.hour,
                    "day_of_week": start.strftime("%A"),
                    "day_num": start.weekday(),
                    "duration": row.duration_minutes,
                }
            )
        else:
            # Cross-Midnight Edge Case Handling
            current_time = start
            while current_time < end:
                # Define the end of the current day (23:59:59.999999)
                next_midnight = pd.Timestamp(
                    current_time.date()
                ) + pd.Timedelta(days=1)
                next_midnight = next_midnight.tz_localize(
                    current_time.tz
                )  # Maintain TZ awareness

                segment_end = min(end, next_midnight)
                segment_duration = (
                    segment_end - current_time
                ).total_seconds() / 60.0

                expanded_records.append(
                    {
                        "date": current_time.date(),
                        "hour": current_time.hour,
                        "day_of_week": current_time.strftime("%A"),
                        "day_num": current_time.weekday(),
                        "duration": segment_duration,
                    }
                )
                current_time = segment_end

    return pd.DataFrame(expanded_records)


def plot_seasonality(processed_df: pd.DataFrame, output_dir: str = "."):
    """Generates and saves publication-quality visualizations for Diurnal

    and Weekly alert patterns.
    """
    sns.set_theme(style="whitegrid")
    os.makedirs(output_dir, exist_ok=True)

    # 1. Diurnal Analysis (Hourly Distribution)
    plt.figure(figsize=(12, 6))
    hourly_counts = (
        processed_df.groupby("hour").size().reset_index(name="alert_count")
    )
    sns.barplot(
        x="hour",
        y="alert_count",
        data=hourly_counts,
        palette="viridis",
        hue="hour",
        legend=False,
    )
    plt.title("Diurnal Seasonality: Air Raid Alerts by Hour of Day (Local Time)")
    plt.xlabel("Hour of Day (00:00 - 23:00)")
    plt.ylabel("Total Number of Alert Segments")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "diurnal_seasonality.png"), dpi=300)
    plt.close()

    # 2. Weekly Seasonality (Day of Week Distribution)
    plt.figure(figsize=(10, 6))
    weekly_profile = (
        processed_df.groupby(["day_num", "day_of_week"])
        .size()
        .reset_index(name="alert_count")
    )
    weekly_profile.sort_values("day_num", inplace=True)

    sns.barplot(
        x="day_of_week",
        y="alert_count",
        data=weekly_profile,
        palette="rocket",
        hue="day_of_week",
        legend=False,
    )
    plt.title("Weekly Seasonality: Air Raid Alerts by Day of Week")
    plt.xlabel("Day of the Week")
    plt.ylabel("Total Number of Alert Segments")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "weekly_seasonality.png"), dpi=300)
    plt.close()


def main():
    # Pipeline configuration
    input_file = "official_data_en.csv"

    print("[1/4] Loading and cleaning raw operational data...")
    raw_df = load_and_clean_data(input_file)

    print("[2/4] Executing timezone localization (Europe/Kyiv)...")
    localized_df = transform_time_metrics(raw_df)

    print("[3/4] Resolving cross-midnight edge cases via time-segmentation...")
    analysis_ready_df = split_cross_midnight_alerts(localized_df)

    print("[4/4] Generating seasonality analytics plots...")
    plot_seasonality(analysis_ready_df)

    print("\n[Success] Analysis completed. Plots saved to the current directory.")


if __name__ == "__main__":
    main()