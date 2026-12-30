# REV 8 mission studio

From the repository root run `python -m scripts.rev8_live --port 8788` and open [the local studio](http://127.0.0.1:8788/). The default port without the flag is 8787. A modern WebGL browser is required. The app serves Three.js r160 and its controls and line modules locally under the [MIT license](../scripts/rev8_web/THREE-LICENSE.txt). Use the loopback address as written. Each tab has a separate simulated flight. Refreshing discards the session and replay.

![Search grid](../reports/rev8/studio_survey.png)

1. Choose an example or clear the mission. Select a command type and enable **Place point**. Click where the ray intersects the altitude plane. A new point inherits the selected altitude or starts at 200 m MSL. Escape exits placement. Drag spheres to move them horizontally or type precise local north/east offsets.
2. Select a point and adjust its altitude by slider or numeric input. WGS84 origin defaults to 10° N, 76° E. Start altitude is 200 m MSL. The 50 m grid lies at zero MSL and supplies no terrain or obstacle data. A waypoint can be rounded through a fly-by turn. An orbit marker represents the center. A survey point ends the first pass. Subsequent passes alternate with twice the radius as spacing.
3. The gold dashed path is the computed three-dimensional route. A brown polyline is an unvalidated draft. Check the message above the point list for any invalid turn, slope or join. Validation uses the coordinate compiler with 13 m/s design speed, 25° bank and 1.5 m/s vertical limit. Route feasibility does not establish successful tracking.
4. Left drag orbits, right drag pans, and the wheel zooms. **Route** and **Top** frame the planned route. **Follow** translates the camera with the plane. **Chase** locks behind its heading. **Airframe** opens a true-scale close-up with free rotation. The overview enlarges the aircraft by the displayed factor for visibility. True scale can be selected in scene settings.
5. **Fly** resets the simulated flight on the displayed valid route. **Apply future edits** changes later legs while preserving the flown and current legs. Until applied, changes affect the preview only. The green trace records simulator positions. Pause to scrub the timeline or inspect the model. Replay uses recorded browser samples, so 16× flight records fewer frames per simulated second. Live returns to the latest sample. Use 1× for detailed control motion.
6. Save editable JSON for later point editing. Save WGS84 exports the compiled version 3 command sequence. Imported command sequences are edited via JSON. **Clear** returns to point editing. The classic editor remains available under Scene settings.

![Live aircraft](../reports/rev8/studio_airframe.png)

The model uses the seven cut mesh components plus the airframe, with counter-rotating props separated at the shaft locations. Heading, pitch and roll come from JSBSim. The normalized aileron channel drives opposite physical deflections with assumed ±20° travel. The clipped right and left ruddervator channels drive ±25° around the recorded local hinges. Prop animation is illustrative and throttle-dependent. The manual mixer is a visual inspection tool during pause or idle and cannot change the simulator. It has no connection to flight hardware.

The default session runs the calm feedback controller. Supply `--model path/to/final_model.zip` for a compatible REV 8 PPO policy. In Chrome the orbit, climbing spiral, figure eight, racetrack and 5,142 m survey compiled. The [1,802 m orbit run](../reports/rev8/studio_complete.png) completed in 154.9 simulated seconds. The other presets were checked for geometry only.

## V-tail design study

Keep the current wing at +2°, cant at 40° above horizontal, mass at 2.2 kg and CG 303 mm aft of the nose for the first comparisons. The current tail has zero incidence, 255.60 mm span per panel along the surface, 120.32 mm root chord and 62 mm tip chord. The [trim table](../reports/rev8/trim.csv) gives −17.55°, −16.11° and −14.97° at 10, 11 and 12 m/s IAS respectively. At 11 m/s only 8.89° remains toward the negative stop for simultaneous pitch and yaw. The [pitch sweep](../reports/rev8/aerodynamics.csv) at zero body alpha gives ΔCm ≈ −0.062 for +10° symmetric command. That measures control response, not whole-tail incidence response.

**First vary incidence alone.** Compare 0°, −2°, −4° and −6° around the local span direction of each mirrored panel. Negative means leading edge down relative to the trailing edge on both panels. Use −4° as the first simulation candidate. The aim is more nose-up moment at neutral controls. Do not subtract the incidence change directly from the trim angle. Whole-tail incidence, flap effectiveness, downwash and changes in lift all affect the result. [NACA TN 3127](https://ntrs.nasa.gov/api/citations/19930083917/downloads/19930083917.pdf) describes the distinction between flap deflection and equivalent section angle. It does not supply the REV 8 derivative.

**Then compare span.** Retain the root and tip chords, cant and fractional control limits, with geometrically adjusted hinges. For a first-order comparison use the total trapezoid area times cos²(40°) for pitch and sin²(40°) for yaw as in [Tails for Models](https://library.modelaviation.com/article/tails-models). These are geometric proxies and exclude interference.

| Panel span | Total area | Pitch proxy | Yaw proxy |
|---|---:|---:|---:|
| 255.6 mm | 466 cm² | 273 cm² | 193 cm² |
| 281.2 mm | 513 cm² | 301 cm² | 212 cm² |
| 306.7 mm | 559 cm² | 328 cm² | 231 cm² |

Prioritize 281.2 mm if incidence alone leaves insufficient authority. Reserve 306.7 mm for comparison if needed. Increasing span can also increase drag, hinge load, structural mass and static margin. Recalculate CG and inertia after including the added structure. Compare full-aircraft Cm versus alpha, sideslip stability, pitch and yaw derivatives, combined saturation, trim and power at 10–12 m/s with and without propwash. Check the 2.0 and 2.4 kg cases and banked turns. Seek ≤5° symmetric cruise trim at 11 m/s with retained stability and yaw reserve. Check tail stall and control reversal before accepting a variant. These are proposed simulation cases. The existing model and coefficients remain unchanged. No new VSPAERO load runs were used.
