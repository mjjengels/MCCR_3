# Simulation: Passive overflow pipe from the Rhine (near Cologne) to Hambach Tagebau
# ---------------------------------------------------------------------------------
# Simplified physics to demonstrate the concept.
# Outputs: Rhine level, pipe flow, and storage volume over 24 hours.
#
# Assumptions:
# - 154 mm extreme rain falls in a 12 h triangular pulse within a 24 h window.
# - 100% of rainfall over the Cologne area contributes to Rhine inflow instantly.
# - Rhine near the city is represented by a single "box" with fixed surface area.
# - Passive pipe starts flowing only when Rhine level exceeds a threshold height.
# - Pipe outflow uses an orifice-like relation (no friction/energy losses).
# - Transport from Rhine to Hambach has a simple delay L / v with v capped.
# - Hambach accepts inflow until capacity; overflow is simply not accepted.
#

# - 6490.000 mean daily discharge (m^3/s) at Cologne (Rhine)
# ---------------------------------------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import pandas as pd

# --------------------------
# Configurable parameters
# --------------------------
T_hours = 24                        # total simulation window [h]
dt = 60.0                           # timestep [s]
g = 9.81                            # gravity [m/s^2]

# City / Rhine geometry
city_area = 405.17e6 * 0.5              # Cologne area contributing runoff [m^2]
area_rhine = 3.5e6             # Effective Rhine surface area near city center [m^2]

# Initial & threshold levels (relative to an arbitrary datum)
rhine_initial_level = 2.50         # [m]
threshold_level = 2.51             # [m] passive pipe crest elevation

# Extreme rainfall: total 154 mm in a 12 h triangular event (centered in 24 h)
total_rainfall_m = 154e-3          # [m] total depth
event_duration_h = 12.0            # [h]
runoff_coeff = 0.03                # 3% runoff into Rhine 

# Pipe / storage (very bold)
pipe_length = 50e3                 # to Hambach [m]
pipe_diameter = 2.5                # large passive pipe [m]
Cd = 1                          # discharge coefficient, no friction
v_cap = 5.0                        # cap average pipe velocity [m/s] used for delay
tagebau_volume = 85_000_000 * 400  # available storage [m^3] 

# --------------------------
# Derived quantities
# --------------------------
A_pipe = np.pi * (pipe_diameter/2)**2  # [m^2]

# Time base
N = int(T_hours*3600/dt) + 1
t = np.arange(N)*dt                    # [s]
t_hours = t/3600.0

# --------------------------
# Build rainfall hyetograph
# --------------------------
rain = np.zeros_like(t, dtype=float)   # rainfall intensity [m/s]

event_start = (T_hours - event_duration_h)/2   # [h]
event_end = event_start + event_duration_h     # [h]
peak_time = (event_start + event_end)/2        # [h]

mask = (t_hours >= event_start) & (t_hours <= event_end)
tri = np.zeros_like(t_hours)
rise = (t_hours >= event_start) & (t_hours <= peak_time)
fall = (t_hours > peak_time) & (t_hours <= event_end)
tri[rise] = (t_hours[rise] - event_start) / (peak_time - event_start + 1e-12)
tri[fall] = (event_end - t_hours[fall]) / (event_end - peak_time + 1e-12)

# Scale so that the integral equals total_rainfall_m
S = total_rainfall_m / (np.sum(tri*dt))
rain[mask] = S*tri[mask]  # [m/s]

# Runoff into Rhine (volume rate) — 30% routed 
Q_rain_to_rhine = runoff_coeff * rain * city_area  # [m^3/s]

# --------------------------
# State arrays
# --------------------------
rhine_level = np.zeros_like(t, dtype=float)
rhine_level[0] = rhine_initial_level

Q_pipe = np.zeros_like(t, dtype=float)       # outflow at Rhine [m^3/s]
Q_accepted = np.zeros_like(t, dtype=float)   # accepted by storage [m^3/s]
storage_volume = np.zeros_like(t, dtype=float)

# Transport delay buffer between Rhine outlet and Hambach inlet
min_v = 0.1
nominal_delay_s = pipe_length/max(v_cap, min_v)
nominal_steps = max(1, int(nominal_delay_s/dt))
delay_buffer = deque([0.0]*nominal_steps, maxlen=nominal_steps)

def reset_delay_buffer_for_velocity(v_est, buf, current_flow):
    """Rebuild delay buffer when velocity estimate changes."""
    v_use = float(np.clip(v_est, min_v, v_cap))
    steps = max(1, int((pipe_length/v_use)/dt))
    return deque([current_flow]*steps, maxlen=steps)

# --------------------------
# Main simulation loop
# --------------------------
for k in range(1, N):
    # 1) Inflow to Rhine from rainfall minus baseflow (simplified)
    Qin = Q_rain_to_rhine[k]  # [m^3/s]

    # 2) Passive pipe discharge above threshold (orifice-like, no friction)
    head = max(0.0, rhine_level[k-1] - threshold_level)  # [m]
    if head > 0.0:
        Qout = Cd * A_pipe * np.sqrt(2*g*head)  # [m^3/s]
    else:
        Qout = 0.0

    # 3) Rhine mass balance -> level
    dV = (Qin - Qout) * dt
    dh = dV / area_rhine
    rhine_level[k] = rhine_level[k-1] + dh
    Q_pipe[k] = Qout

    # 4) Transport delay to Hambach
    if Qout > 0 and A_pipe > 0:
        v_est = Qout/A_pipe
        new_steps = max(1, int((pipe_length/np.clip(v_est, min_v, v_cap))/dt))
        if new_steps != delay_buffer.maxlen:
            delay_buffer = reset_delay_buffer_for_velocity(v_est, delay_buffer, Qout)
    delay_buffer.append(Qout)
    Q_arrival = delay_buffer[0] if len(delay_buffer) > 0 else 0.0

    # 5) Fill storage if capacity available
    remaining = max(0.0, tagebau_volume - storage_volume[k-1])  # [m^3]
    potential_in = Q_arrival * dt                               # [m^3]
    accepted = min(remaining, potential_in)                     # [m^3]
    Q_accepted[k] = accepted/dt                                 # [m^3/s]
    storage_volume[k] = storage_volume[k-1] + accepted

# --------------------------
# Plots
# --------------------------
plt.figure(figsize=(10, 5))
plt.plot(t_hours, rhine_level)
plt.xlabel("Time [h]")
plt.ylabel("Rhine level [m]")
plt.title("Rhine level in Cologne during 24h extreme rainfall with passive overflow pipe")
plt.grid(True)
plt.tight_layout()
plt.savefig("rhine_level.png", dpi=300)

plt.figure(figsize=(10, 5))
plt.plot(t_hours, Q_pipe)
plt.xlabel("Time [h]")
plt.ylabel("Pipe flow at Rhine outlet [m³/s]")
plt.title("Passive pipe outflow from Rhine (threshold-activated)")
plt.grid(True)
plt.tight_layout()
plt.savefig("pipe_flow.png", dpi=300)

plt.figure(figsize=(10, 5))
plt.plot(t_hours, (storage_volume/tagebau_volume)*100)
plt.xlabel("Time [h]")
plt.ylabel("Stored volume [% of capacity]")
plt.title("Hambach storage fill")
plt.grid(True)
plt.tight_layout()
plt.savefig("storage_fill.png", dpi=300)


# Print a brief summary
print({
    "Total rainfall [mm]": total_rainfall_m*1e3,
    "Max Rhine level [m]": float(np.max(rhine_level)),
    "Hours above threshold [h]": float(np.sum(rhine_level > threshold_level)*dt/3600.0),
    "Peak pipe flow [m3/s]": float(np.max(Q_pipe)),
    "Final stored volume [million m3]": float(storage_volume[-1]/1e6),
    "Storage used [%]": float(100.0*storage_volume[-1]/tagebau_volume)
})


# make a double plot with both the rhine level and the pipe flow in a single figure
plt.figure(figsize=(10, 5))
fig, ax1 = plt.subplots()
ax2 = ax1.twinx()
ax1.plot(t_hours, rhine_level, 'g-')
ax2.plot(t_hours, Q_pipe, 'b-')
ax1.set_xlabel("Time [h]")
ax1.set_ylabel("Rhine level [m]", color='g')
ax2.set_ylabel("Pipe flow at Rhine outlet [m³/s]", color='b')
plt.title("Rhine level and Passive pipe outflow from Rhine")
plt.grid(True)
plt.tight_layout()
plt.legend()
plt.savefig("rhine_level_and_pipe_flow.png", dpi=300)

# make a double plot with both the rainfall and the runoff into the rhine in a single figure
plt.figure(figsize=(10, 5))
fig, ax1 = plt.subplots()
ax2 = ax1.twinx()
ax1.plot(t_hours, rain*1e3, 'g-')
ax2.plot(t_hours, (storage_volume/tagebau_volume)*100, 'b-')
ax1.set_xlabel("Time [h]")
ax1.set_ylabel("Rainfall intensity [mm/s]", color='g')
ax2.set_ylabel("Stored volume [% of capacity]", color='b')
plt.title("Rainfall intensity and Runoff into Hambach storage")
plt.grid(True)
plt.tight_layout()
plt.legend()
plt.savefig("rainfall_and_stored_volume.png", dpi=300)