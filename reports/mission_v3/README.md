# Coordinate missions in JSBSim

The [route showcase](route_showcase.mp4) opens with a completed 46.60 km search grid and then shows a slalom, transit, orbit, hold, spiral, figure eight and mixed mission. The [chapter index](route_showcase.csv) gives the start time and seed for each flight. The [long-route gallery](long_routes_gallery.png) includes all 32 long test flights, including six grids of 7–13 passes. The longest flight covered 76.86 km in simulation.

| Held-out test | Survived and completed | Mean indicated airspeed RMS |
| --- | ---: | ---: |
| Ordinary routes | 32/32 | 0.69 m/s |
| Unseen combinations | 32/32 | 0.68 m/s |
| Long routes | 32/32 | 0.59 m/s |
| Difficult starts | 24/32 | 1.04 m/s |

All eight difficult-start failures crossed the 60° bank limit within 4.6 simulated seconds. [Held-out summary](held_out_summary.csv) · [Acquisition flights](acquisition_flights.csv) · [Long-flight index](long_routes_index.csv)

The demo checkpoint was selected at 8,794,124 transitions. The main run reached 26,534,340. The lower-learning-rate continuation improved airspeed error across its four test groups and exceeded the allowed cross-track error increase on long routes and unseen combinations. [Learning curves](learning_curves.png) · [Fine-tune results](fine_tune_results.md)

The demo uses the simulated C172P and onboard measurements. See the [coordinate mission guide](../../docs/COORDINATE_MISSIONS.md) for plan examples and portable training commands.
