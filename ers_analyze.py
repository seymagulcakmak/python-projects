#ers_analyze.py

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import fastf1

def ers_analyze(driver_code, year, gp, session_type):

    #creating cache directory
    cache_path = Path("./cache")
    cache_path.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_path))

    #Choosing and upploading the race
    session = fastf1.get_session(year, gp, session_type)
    session.load()

    #Picking the fastest lap
    laps = session.laps.pick_drivers(driver_code)
    fastest = laps.pick_fastest()
    if fastest is None:
        print(f"[!] No fastest lap found for driver {driver_code} in {gp} {year} {session_type}")
        return
    telemetry_data = fastest.get_car_data().add_distance()


    #Upploading datas to DataFrame
    df = pd.DataFrame({
        'Distance' : telemetry_data['Distance'],
        'Speed' : telemetry_data['Speed'],
        'Throttle' : telemetry_data['Throttle'],
        'Brake' : telemetry_data['Brake'],
        'RPM' : telemetry_data['RPM'],
        'Gear' : telemetry_data['nGear'],
    })

    #Determining ERS state
    df['ERS_State'] = 'neutral'
    df.loc[(df['Throttle'] > 80) & (df['Brake'] == False), 'ERS_State'] = 'discharge'
    df.loc[df['Brake'] == True, 'ERS_State'] = 'charge'

    #Determining colors for plotting
    colors = {'charge': 'green', 'discharge': 'red', 'neutral':'gray'}
    df['Color'] = df['ERS_State'].map(colors)

    #Save to CSV
    csv_name =f"{driver_code.lower()}_{gp.lower()}_{session_type.lower()}_telemetry.cvs"
    df.to_csv(csv_name, index=False) 

    #Plotting   
    fig, axs = plt.subplots(2, 1, figsize=(14,8)) 

    #Plotting first graph
    axs[0].scatter(df['Distance'], df['Speed'], c=df['Color'], s=3)
    axs[0].set_title(f"{driver_code} ERS Usage Zones")
    axs[0].set_xlabel('Distance (m)')
    axs[0].set_ylabel('Speed (km/h)')
    axs[0].grid(True)
    

    #Plotting second graph
    axs[1].plot(df['Distance'], df['RPM'], label='RPM', alpha=0.7 )
    axs[1].plot(df['Distance'], df['Speed'], label='Throttle', alpha=0.7)
    axs[1].set_title(f"{driver_code} Engine RPM and Throttle Input")
    axs[1].set_xlabel('Distance (m)')
    axs[1].set_ylabel('Value')
    axs[1].legend()
    axs[1].grid(True)

    plt.tight_layout()
    plot_name = f"{driver_code.lower()}_{gp.lower()}_{session_type.lower()}_ers_plot.png"
    plt.savefig(plot_name,dpi=300)
    plt.close()

    print(f"CSV saved to this location: {Path(csv_name).resolve()}")
    print(f"Plot saved to this location: {Path(plot_name).resolve()}")


def get_user_input():
    valid_sessions = ['FP1', 'FP2', 'FP3', 'Q', 'SQ', 'R']
    valid_gps = [
        'Bahrain', 'Saudi Arabia', 'Australia', 'Azerbaijan', 'Miami', 'Monaco',
        'Spain', 'Canada', 'Austria', 'Great Britain', 'Hungary', 'Belgium',
        'Netherlands', 'Italy', 'Singapore', 'Japan', 'Qatar', 'USA',
        'Mexico', 'Brazil', 'Las Vegas', 'Abu Dhabi'
    ]
    valid_years = list(range(2021, 2025))

    print("Available Grand Prix options:")
    print(", ".join(valid_gps))

    print("Available session types to:")
    print(", ".join(valid_sessions))

    print("Available years:")
    print(", ".join(map(str, valid_years)))


    driver = input("Driver code (e.g. HAM, SAI, LEC): ")

    while True:
        try:
            year = int(input("Year (e.g. 2023): "))
            if year in valid_years:
                break
            else:
                print("Please enter a valid year.")
        except ValueError: 
            print("Please enter a valid year.")

    while True:
        gp = input("Grand Prix name(e.g. Italy): ")
        if gp in valid_gps:
            break
        print("Invalid Grand Prix name, please choose from the list above.")

    while True:
        session = input("Session type (e.g. FP1, Q, R): ").upper()
        if session in valid_sessions:
            break
        print("Invalid session type, please choose from the list above.")


    return driver, year, gp, session

driver,year,gp,session = get_user_input()
print(f"\n Analyzing {driver} - {gp} - {year} - {session}...")
ers_analyze(driver, year, gp, session)
