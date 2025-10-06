#weather_analyze.py

#veri çek → temizle → model eğit → tahmin et → görselleştir → çıktı/log kaydet akışını yapan bir kod

import fastf1
import pandas as pd #lap verilerini burada tutuyoruz
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime
import numpy as np



def enable_cache():
    os.makedirs("cache", exist_ok=True)
    fastf1.Cache.enable_cache("./cache")

def get_user_input():
    valid_years = list(range(2021, 2025))
    print("Available years:")
    print(", ".join(map(str, valid_years)))
    year = int(input("Enter year:"))

    valid_gps = [
        'Bahrain', 'Saudi Arabia', 'Australia', 'Azerbaijan', 'Miami', 'Monaco',
        'Spain', 'Canada', 'Austria', 'Great Britain', 'Hungary', 'Belgium',
        'Netherlands', 'Italy', 'Singapore', 'Japan', 'Qatar', 'USA',
        'Mexico', 'Brazil', 'Las Vegas', 'Abu Dhabi'
    ]
    print("Available gps:")
    print(", ".join(valid_gps))
    gp = (input("Enter gp:"))

    valid_sessions = ['FP1', 'FP2', 'FP3', 'Q', 'SQ', 'R']
    print("Available sessions:")
    print(", ".join(valid_sessions))
    session_type = (input("Enter session:")).upper()

    session = fastf1.get_session(year, gp, session_type)
    session.load()
    all_drivers = sorted(session.laps['Driver'].unique())
    print("Available drivers in session:", ",".join(all_drivers))

    driver = None
    while True:
        user_input = input("Enter driver code from the list or leave blank for all:").upper()
        if user_input == "" : 
            driver = None
            break
        elif user_input in all_drivers:
            driver = user_input
            break
        else:
            print("Invalid driver code. Please enter one from the list above")

    return year, gp, session_type, driver


def load_session(year, gp, session_type):
    session = fastf1.get_session(year, gp, session_type)
    session.load()
    return session

def extract_lap_weather_data(session, driver = None):
    laps = session.laps.pick_quicklaps() #temiz turları çekiyoruz, fastf1dan

    if driver:
        laps = laps[laps['Driver'] == driver]
    weather = session.weather_data

    lap_data = []

    for _, lap in laps.iterlaps():
        drv = lap.Driver
        lap_start_time = lap.LapStartTime.total_seconds()
        wd = weather.iloc[(weather['Time'].dt.total_seconds() - lap_start_time).abs().argsort()[:1]]

        if not wd.empty:
            lap_data.append({
                'Driver': drv,
                'LapTime': lap.LapTime.total_seconds(),
                'AirTemp': wd['AirTemp'].values[0],
                'TrackTemp': wd['TrackTemp'].values[0],
                'Rainfall': wd['Rainfall'].values[0]
            })
    return pd.DataFrame(lap_data)

def get_weather_feature_ranges(df):
     return {
        'air_min': df['AirTemp'].min(),
        'air_max': df['AirTemp'].max(),
        'track_min': df['TrackTemp'].min(),
        'track_max': df['TrackTemp'].max(),
        'rain_min': 0,
        'rain_max': 1
    }

def save_dataframe(df, year, gp, session_type):
    os.makedirs("outputs", exist_ok=True)
    path = f"outputs/{year}_{gp}_{session_type}_lap_data.csv"
    df.to_csv(path, index=False, sep=';', encoding='utf-8-sig')
    print(f"\nLap data saved to (Excel-friendly): {path}")
    return path

def train_model(df):
    df['Driver'] = df['Driver'].astype('category').cat.codes
    df['Rainfall'] = (df['Rainfall'] > 0).astype(int)
    x = df[['AirTemp', 'TrackTemp', 'Rainfall']]
    y = df['LapTime']
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)
    y_pred = pd.Series(model.predict(x_test), index=y_test.index)
    y_pred = pd.Series(y_pred, index=y_test.index)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"\nModel RMSE: {rmse:.2f} seconds")
    return model, x_test, y_test, y_pred

def plot_predictions(y_test, y_pred, x_test):
    plt.figure(figsize=(10,6))
    sns.scatterplot(x=y_test, y=y_pred, hue=x_test['TrackTemp'])
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], '--r')
    plt.xlabel("Actual Lap Time (s)")
    plt.ylabel("Predicted Lap Time (s)")
    plt.title("Actual vs Predicted Lap Times (Colored by Track Temp)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def predict_custom_weather(model, feature_ranges):
    air_temp = float(input(f"Enter air temperature (°C) [range {feature_ranges['air_min']:.1f}-{feature_ranges['air_max']:.1f}]: "))
    track_temp = float(input(f"Enter track temperature (°C) [range {feature_ranges['track_min']:.1f}-{feature_ranges['track_max']:.1f}]: "))
    while True:
        rainfall_str = input("Is it raining? Enter 0 (no) or 1 (yes): ").strip()
        if rainfall_str in ("0","1"):
            rainfall = int(rainfall_str)
            break
        print("Please enter 0 or 1.")

    df_weather = pd.DataFrame([{'AirTemp': air_temp, 'TrackTemp': track_temp, 'Rainfall': rainfall}])
    predicted_time = model.predict(df_weather)[0]
    print(f"Predicted lap time: {predicted_time:.2f} seconds")
    return air_temp, track_temp, rainfall, predicted_time

def log_prediction(air_temp, track_temp, rainfall, predicted_time):
    log_path = "outputs/prediction_logs.csv"
    log_entry = pd.DataFrame([{
        'Timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'AirTemp': air_temp,
        'TrackTemp': track_temp,
        'Rainfall': rainfall,
        'PredictedLapTime': round(predicted_time, 2)
    }])
    if os.path.exists(log_path):
        log_entry.to_csv(log_path, mode='a', header=False, index=False, sep=';', encoding='utf-8-sig')
    else:
        log_entry.to_csv(log_path, index=False, sep=';', encoding='utf-8-sig')
        print(f"Prediction logged in: {log_path}")
        return log_path
    

def main():
    """Main orchestrator function to execute all steps in sequence."""
    enable_cache()
    year, gp, session_type, driver = get_user_input()
    session = load_session(year, gp, session_type)
    df = extract_lap_weather_data(session, driver)
    if df.empty:
        print("\nNo data available for the selected driver.")
        return
    print("\nLap Data Preview:")
    print(df.head())
    save_dataframe(df, year, gp, session_type)
    model, X_test, y_test, y_pred = train_model(df)
    plot_predictions(y_test, y_pred, X_test)
    feature_ranges = get_weather_feature_ranges(df)
    air_temp, track_temp, rainfall, predicted_time = predict_custom_weather(model, feature_ranges)
    log_path = log_prediction(air_temp, track_temp, rainfall, predicted_time)

main()
