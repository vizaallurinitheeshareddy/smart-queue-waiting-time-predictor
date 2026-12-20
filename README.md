# Smart Queue Waiting Time Predictor

Estimates waiting time at hospital, bank and college counters in Andhra Pradesh, with a likely range and an "if extra counters were added" comparison.

**Live demo:** https://nitheeshaaa-smart-queue-waiting-time-predictor.hf.space

## Features
- Three simple steps: choose the place, enter the queue details, see the result.
- Choose organisation, district and place (type to search). Open counters are filled in automatically.
- Estimated wait in minutes with a likely range.
- Bar charts for extra counters and for the best time of day to visit.
- Option to enter any other place in India manually.
- Model performance and About tabs.

## Data files
| File | Contents |
|---|---|
| `places.csv` | Hand-made list for Vadlamudi and Guntur (some counter numbers verified) |
| `banks_ap.csv` | 8,757 Andhra Pradesh bank branches |
| `hospitals_ap.csv` | 846 hospitals |
| `colleges_ap.csv` | 2,686 colleges |

Counter numbers for most places are estimates (default 3 for banks and colleges). Edit the CSV files with real values to improve results.

## How it works
1. A simulator generates 6,000 queues (random service times, multiple counters).
2. The formula `people ahead x service time / counters` gives a baseline.
3. Gradient boosting learns the correction to that baseline.
4. Quantile models with conformal calibration give a likely range.

## Results (1,200 held-out simulated queues)
| Method | Mean absolute error (minutes) |
|---|---|
| Queue formula | 31.3 |
| Model | 14.7 |

Range coverage: 77% (target 80%).

## Limitations
- The training data is simulated, so real-world accuracy is unknown.
- Time-slot and organisation effects are assumptions.
- Most counter numbers are estimates, and some place names in the source CSV files are messy.
- The user must enter the people ahead and the average service time.
- Place lists cover Andhra Pradesh only; other places are entered manually.

## Run locally
    pip install -r requirements.txt
    python app.py

Keep all files in the same folder as `app.py`.

Developed by Viza Alluri Nitheesha Reddy, ACSE, VFSTR University.
