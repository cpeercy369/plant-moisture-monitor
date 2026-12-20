# What a $20 plant sensor can and can't tell you

Analysis of 24 days (Sep 23 – Oct 17, 2026) of Arduino data from a potted plant: soil moisture (resistive probe), light (photoresistor), air temperature and relative humidity (DHT11). About 288k readings, but only about 38% of the calendar time was actually logged.

```bash
python3 drying_forecast.py           path/to/smart_nursery_data.csv   # Part 0
python3 s_curve_and_environment.py   path/to/smart_nursery_data.csv   # Parts 1–4
```
Every number below is written to `results.txt` by the second script.

---

## 0. Cleaning: three things that are not drying

Before modelling, I flagged moisture events that the physics of drying can't produce:

| When | What the sensor did | Why it isn't real moisture change |
|---|---|---|
| Sep 24, 10:30→16:00 | Fell from 32 to 24 during a 5.5 h logging gap, then stayed flat for 16 h | Typical drying here is about 0.1 pts/h, so 8 points in 5.5 h is about 15× too fast. It most likely came from handling the probe when the logger was restarted. |
| Oct 1 09:30, Oct 4 12:30, Oct 6 19:30 | Jumped 5–30 points, then fell back to the old level within hours | Watering raises moisture and keeps it raised. A jump that reverses points to poor contact or a bumped probe, not water. |

These are excluded from the fits, and the plots mark them.

## 1. Can the past predict the future? (`drying_forecast.py`)

**Setup.** Fit models only to cycle 2 before the 130-hour logging gap (Sep 28 – Oct 8). Then predict the readings after the gap (Oct 13–17), which the models never saw. This is an **out-of-sample test**, the honest way to judge a forecast. A model can fit its own training data well and still predict badly.

| Model | Training RMSE | **Held-out RMSE** |
|---|---|---|
| No change (persistence) | 1.95 | 7.07 |
| Exponential, $M_\infty + (M_0-M_\infty)e^{-t/\tau}$ | **0.78** | 5.63 |
| Straight line | 0.89 | **1.86** |

The exponential (Newton-style) drying law fit the training data best and predicted worst. It saw readings leveling off and concluded that drying was nearly over. In fact moisture fell **2.7× faster** after the gap. Something makes drying *speed up*, which leads to Part 1.

## 1b. The S-curve (logistic) model

### The math
$$M(t) = L + \frac{U-L}{1+e^{(t-t_0)/s}}$$

- $U$ is the **ceiling** (the reading for soaked soil) and $L$ is the **floor** (the reading for dry soil).
- $t_0$ is the **midpoint** in time, and $s$ is the **width** in hours.
- Differentiating gives the drying speed $-\frac{dM}{dt} = \frac{(M-L)(U-M)}{s\,(U-L)}$. It is zero at both ends and largest at $t_0$, where it equals $(U-L)/(4s)$.

So the logistic is the simplest smooth curve that is flat when wet, steep in the middle and flat again when dry.

### Why a resistive probe should give an S-curve (a hypothesis)
1. **Physical drying is roughly exponential.** Water content falls as $\theta(t)=\theta_0 e^{-t/\tau}$. Evaporation and transpiration remove a fraction of what's left each hour.
2. **Soil conductance is a power law of water content.** Archie's law says $\sigma \propto \theta^{n}$ with $n\approx 2$. Current flows through connected water films, which thin out and break as the soil dries.
3. **The Arduino reads a voltage divider.** $V/V_{cc} = R_f/(R_f+R_{soil})$, and $R_{soil}\propto\theta^{-n}$, which gives

$$\frac{V}{V_{cc}} = \frac{1}{1+(\theta_c/\theta)^n}$$

This is a **Hill function**, which is a logistic in $\ln\theta$. Substituting the exponential $\theta(t)$ makes $\ln\theta$ linear in time, so $V(t)$ is **exactly logistic in time**, with width $s=\tau/n$.

So "exponential drying" and "S-shaped readings" don't conflict: the sensor turns one into the other. *Caveat:* the resistor value and wiring aren't documented, and the observed plateau (35% of the sensor's 0–430 range) is far from the supply voltage. Treat this as a plausible mechanism, not a proven one.

### The test
- The **floor** $L$ comes from cycle 1 (Sep 24–28), the only cycle that reaches the dry end.
- The **ceiling** $U$ is fixed at 35.5. Arduino's integer `map()` *truncates*, so a printed 35 means the true value was somewhere in [35, 36).
- With $U$ and $L$ fixed, fit $s$ and $t_0$ to cycle 2 before the gap, then predict after it.

### Results (`s_curve_fit.png`)
- Cycle 1 width: $s_1$ = 76 h. Cycle 2 width: $s_2$ = 142 h. **Cycle 2 dried 1.9× more slowly.** Forcing cycle 2 to cycle 1's speed fails badly (RMSE 12.5).
- The temperature, humidity and VPD (vapor pressure deficit, see Part 3) in the two cycles were nearly identical: VPD 1.04 vs 1.00 kPa. **The air doesn't explain the difference.** Possible causes: a different amount of water given, the pot draining differently, or the probe sitting differently after it was disturbed.
- Held-out RMSE is 2.45 at $U$=35.5, compared with 1.88 for the straight line. The sensitivity panel shows the logistic only beats the line if you assume $U\ge36.25$.

**Conclusion: identifiability.** Cycle 2's training data covers only the flat top of the S, and the S has four parameters. Many different S-curves fit that top equally well and then disagree about where it bends. The model is physically sensible but **under-determined by this data**. Pinning it down needs one complete, uninterrupted wet-to-dry cycle, with the raw ADC counts logged.

## 2. Does the soil dry faster in daylight?

Plants open their stomata in light and transpire, so you'd expect faster drying during the day. I compared drying rates (from 30-minute means) in lit periods (light > 100 counts) and dark ones, using a **block bootstrap** that resamples whole days.

| | Lit | Dark | Lit − dark, 90% CI |
|---|---|---|---|
| Cycle 1 | −0.22 pts/h | −0.16 pts/h | [−0.12, +0.05] |
| Cycle 2, after gap | −0.17 pts/h | −0.24 pts/h | [−0.09, +0.16] |

**Null result.** Both intervals include zero, and the two cycles disagree in sign.

The reason is **quantization**. The firmware sends integer percentages, and in 72% of 30-minute windows every reading is identical. At about 0.1 pts/h, one integer step takes about 10 hours, so a 12-hour day contains about one step. Day-vs-night differences are smaller than the sensor's resolution.

**Fix:** log the raw `analogRead` value. The 0–430 range spans 430 counts, about 4.3 counts per percentage point, so raw values give about 4× finer resolution for free.

*Why average over the 2-second samples?* When a signal sits between two levels and the noise flips it back and forth, the **mean** of many samples recovers the in-between value (**dithering**). This only works where there is flicker, which is the other 28% of windows.

## 3. Humidity: thermometer effect vs. weather (`humidity_physics.png`)

Relative humidity is a ratio: $RH = e/e_s(T)$. Here $e$ is the actual water vapor pressure, and $e_s(T)$ is the saturation vapor pressure, which grows about 6–7% per °C:

$$e_s(T) = 0.6108\,\exp\!\left(\frac{17.27\,T}{T+237.3}\right)\ \text{kPa (Tetens)}$$

So RH can change even when no water enters or leaves the air: warming the room lowers RH. To separate the two effects, I recomputed RH with **temperature held at its average** (only vapor varies) and with **vapor held at its average** (only temperature varies).

- **Within a day:** the average daily RH swing is 6.0 points, and temperature alone predicts 6.3 (r = 0.75). The afternoon dip in humidity is the room warming up, not the air drying out.
- **Day to day:** daily-mean RH tracks the vapor content (r = 0.75) and not temperature (r = −0.02). Day-to-day variation is also larger than within-day variation (16.3 vs 7.0 pts²). That's weather and ventilation bringing in wetter or drier air.
- **VPD** $=e_s-e$ is what actually pulls water out of leaves and soil. Here the median is 0.96 kPa (range 0.79–1.27), a comfortable indoor range for most houseplants.

*Caveat:* the DHT11 reports RH in whole percent with about ±5% accuracy. Hourly averaging smooths the steps but not the bias.

## 4. The light sensor sees the sunrise (`sunrise_tracking.png`)

Sunrise is computed from NOAA's solar equations (solar declination + equation of time). The location is College Park, MD, which I assumed. For each morning with good data, I found when the light first passed 50 counts.

- On 11 usable mornings, the light onset came a **median 20 minutes after sunrise**. That's the sun clearing buildings and trees and getting bright enough through a window.
- One morning (Oct 7) was excluded because the room light came on at 5:00.
- The onset drifted later by about 2.1 min/day; the computed sunrise drifts 1.0 min/day. The gap growing is plausible (a lower autumn sun takes longer to clear obstacles), but 11 points can't separate that from cloudy mornings.
- Evenings don't work because the room lights mask sunset.

## What I'd change for the next run

1. Log the raw ADC value (4× resolution) and a "watered" button event.
2. Log on a Raspberry Pi or SD card so a sleeping laptop doesn't create gaps. That's 62% of the timeline lost here.
3. Record DHT read errors instead of silently skipping them.
4. Capture **one full, untouched wet-to-dry cycle**. That's what the S-curve needs to be identifiable.
5. Add a soil thermometer (DS18B20). Resistive probes drift about 2%/°C, so a second sensor would let you separate that drift from drying.
