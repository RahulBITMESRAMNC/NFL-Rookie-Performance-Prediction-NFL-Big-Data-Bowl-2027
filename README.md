## Beyond the 40-yard dash

**Can the way a wide receiver runs the Gauntlet help forecast rookie separation?**

Two receivers covered the middle 25 yards of the drill at almost exactly the same speed. One averaged **8.49 yards per second** and the other **8.51**. Their paths told a different story. The first receiver’s path deviated by **1.02°** from straight ahead on average. The second averaged **2.32°**. I wanted to know whether that difference would help a scout predict who would get open in the NFL.

**The movement differences were repeatable.** Adding speed and heading to six traditional Combine measurements raised the average absolute forecast error from **0.1443 to 0.1542 yards** in the 2025 holdout. The model ranked receivers slightly better, but both changes were uncertain. For now, I would use the paths to guide film review and keep the six-test forecast.

**Python · pandas · NumPy · SciPy · scikit-learn · LightGBM · time-series feature engineering · temporal validation · paired bootstrapping**

[Project story](#project-story) · [Results](#results) · [Data and setup](#data-and-setup) · [Cell guide](#cell-guide) · [Feature dictionary](#feature-dictionary) · [Formula sheet](#formula-sheet) · [Interview practice](#interview-practice) · [Troubleshooting](#troubleshooting)

## Project story

| STAR | How I would explain the project |
| --- | --- |
| **Situation** | A 40-yard dash tells me how fast someone sprints. In the Gauntlet, receivers run across the field while handling passes from alternating sides. Two players can finish at the same pace while taking different paths. |
| **Task** | Measure speed and directional movement consistently, then test whether either adds useful information to an existing Combine forecast of rookie separation. |
| **Action** | I checked the tracking data, engineered 26 measures, tested repeatability across opposite runs and selected two complementary measures. I used a route model to account for game context, trained receiver forecasts on 2023–24, saved the 2025 forecasts and compared them with outcomes using 10,000 paired receiver resamples. |
| **Result** | In the primary test, the augmented model reduced error for 10 of 23 receivers and increased it for 13. Mean absolute error rose by 0.009893 yards. The study supports measuring how receivers run the drill. The evidence for changing a separation forecast is still weak. |

### Two models answer two questions

| | Route context model | Receiver forecast |
| --- | --- | --- |
| Question | How much space would I expect on a route in this situation? | How far above or below that expectation will this rookie average? |
| One row | One receiver on one pass play | One rookie receiver |
| Inputs | 13 NFL context fields including route, coverage and throw timing | Six Combine measurements, optionally supplemented by Gauntlet movement |
| Method | LightGBM regression, specification E7 | Precision-weighted ridge regression, α = 10 |
| Output | Expected separation at pass release, in yards | Forecast of receiver mean separation over expectation, in yards |
| Where to look | Cells 21–36 and 51–54 | Cells 43–50 and 55–56 |

**Separation over expectation (SOE)** is observed separation at pass release minus the route model’s estimate. Suppose a receiver has 3.4 yards of space when the model expects 2.8. That route contributes +0.6 yards. If another route contributes −0.2, the receiver’s two-route mean is +0.2. A Combine forecast of +0.05 then misses by 0.15 yards. This is an illustrative calculation.

The receiver models learn from earlier classes’ NFL outcomes. Their inputs for a new player come entirely from the Combine. The 2025 game context is needed to **score** the forecasts. A scout can generate the forecasts before knowing a rookie’s routes, opponents or playing time.

### Follow the sample sizes

| Class | Gauntlet receivers | Runs | Receivers with eligible NFL routes | All eligible routes (T3) | Common routes (T2) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2023 | 38 | 69 | 29 | 6,536 | 6,113 |
| 2024 | 31 | 58 | 27 | 4,496 | 4,238 |
| Development total | **69** | **127** | **56** | **11,032** | **10,351** |
| 2025 holdout | **37** | **71** | **23** | **3,701** | **3,510** |

- **58 of 69** development receivers ran both directions. The other 11 still contribute to receiver averages where eligible. The arithmetic is 58 × 2 + 11 = 127.
- **63** had a recorded 40-yard dash. **55** had two Gauntlet runs and both sprint times. These samples answer different questions.
- **37** rookies received forecasts in 2025. **23** had outcomes, **14** had no eligible routes, and **18** reached 20 routes under both definitions. The primary evaluation covers 62.2% of the 2025 cohort.
- **3,701** routes help construct 23 averages. The final test scores 23 receivers. One receiver with 401 routes and one with two routes each get one vote in the primary MAE.

## Results

### What repeated across opposite runs?

| Measure | Paired receivers | Within-class Spearman ρ | 95% bootstrap interval | Median absolute gap | Correlation with 40-yard time, 63 receivers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forward speed | 58 | 0.6519 | [0.4136, 0.7994] | 0.2189 yd/s | +0.0332 |
| Mean absolute heading | 58 | 0.6336 | [0.4104, 0.7867] | 0.4735° | +0.0788 |

The first correlation asks whether a receiver ranks similarly in both directions. The last compares receiver averages with sprint time. A low correlation with sprint time leaves room for a distinct measurement. Its predictive value still needs a separate test.

### What happened on the 2025 holdout?

The primary comparison uses all eligible routes for the same 23 receivers. Smaller mean absolute error (MAE) and root mean squared error (RMSE) are better. Bias is predicted minus observed SOE.

| Forecast | MAE in yards ↓ | RMSE in yards ↓ | Bias in yards | R² | Spearman ρ ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Traditional Combine | **0.144307** | 0.185530 | +0.032664 | 0.225775 | 0.492095 |
| Traditional + speed and heading | 0.154200 | **0.183827** | +0.014605 | **0.239918** | 0.519763 |
| Traditional + heading | 0.150367 | 0.184253 | +0.020293 | 0.236396 | **0.532609** |
| Always predict zero SOE | 0.185416 | 0.210973 | −0.007127 | −0.001143 | Undefined |

**The primary test** uses traditional MAE minus augmented MAE. The observed gain was **−0.009893 yards** (95% interval **[−0.025039, +0.004943]**). The augmented forecast had 6.86% higher MAE. Its rank correlation rose by **0.027668** (95% interval **[−0.143150, +0.227659]**). The intervals allow movement in either direction.

**Against zero SOE**, traditional measurements alone reduced MAE by 0.041108 yards against a zero forecast, with a 95% interval of [0.010665, 0.072215]. The augmented forecast also beat zero. The practical question was whether it improved on the existing six-test forecast.

<details>
<summary><strong>All eight comparisons with the six-test forecast</strong></summary>

The heading model includes all six traditional measurements. “20+” requires at least 20 eligible routes under both definitions. Positive gains favor the augmented model for both metrics.

| Target | Sample | Added measures | MAE gain in yards [95% interval] | Change in ρ [95% interval] |
| --- | --- | --- | --- | --- |
| T3 | All (23) | Speed + heading | −0.009893 [−0.025039, +0.004943] | +0.027668 [−0.143150, +0.227659] |
| T3 | All (23) | Heading | −0.006060 [−0.019548, +0.006571] | +0.040514 [−0.114314, +0.240763] |
| T2 | All (23) | Speed + heading | −0.006770 [−0.022563, +0.008499] | +0.043478 [−0.127319, +0.259189] |
| T2 | All (23) | Heading | −0.004227 [−0.018065, +0.008586] | +0.028656 [−0.121705, +0.194003] |
| T3 | 20+ (18) | Speed + heading | −0.011589 [−0.029598, +0.005923] | +0.018576 [−0.184686, +0.268474] |
| T3 | 20+ (18) | Heading | −0.005516 [−0.022432, +0.009792] | +0.055728 [−0.118998, +0.308659] |
| T2 | 20+ (18) | Speed + heading | −0.009013 [−0.027810, +0.009148] | +0.026832 [−0.167200, +0.253126] |
| T2 | 20+ (18) | Heading | −0.005037 [−0.022242, +0.010735] | +0.041280 [−0.156909, +0.268192] |

All eight MAE gains were negative and all eight rank changes were positive. Every interval included zero. The panels reuse receivers, routes and predictors, so they represent related sensitivity checks. The primary test remains T3 with both measures for all 23 eligible receivers.

</details>

### What I would tell a scout

If two prospects run at the same pace and one moves farther off line, I would review the placement of the throws and watch both attempts. A receiver might be adjusting to a pass. I would check whether the pattern persists on film before interpreting it as a skill. This analysis cannot establish whether running straighter causes better separation.

## Data and setup

**Source** · [NFL Big Data Bowl 2027 competition data on Kaggle](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/data). I used the 2023–25 classes. The analysis needs eight CSV files. Obtain the competition data through your own authorized account.

| File | What I used it for |
| --- | --- |
| `players.csv` | Receiver identity, position and draft year |
| `combine_results.csv` | Traditional tests and physical measurements |
| `combine_tracking.csv` | Combine event IDs, entities, timestamps, coordinates and movement |
| `games.csv` | Season, regular-season filter, week and team context |
| `player_play.csv` | Receiver routes, context and separation at pass release |
| `game_tracking_2023.csv` | Development snap and throw times, receiver movement and snap positions |
| `game_tracking_2024.csv` | Same reconstruction for the later development class |
| `game_tracking_2025.csv` | Timing for the final holdout evaluation |

### Join keys

Use `nfl_id` for a player, `draft_year` and `nfl_id` for a receiver cohort, `event_id` with player ID for a drill run, `game_id` and `play_id` for a play, and all three of game, play and player IDs for one receiver-route. Joining route rows on play alone can duplicate teammates.

The executed notebook used for this guide is `notebook1df4a7a585.ipynb`. The companion portfolio copy is named `Gauntlet.ipynb` and has the same cell sources. The six figure descriptions below point to the exports generated by the notebook.

1. **On Kaggle**, accept the competition rules if prompted, attach the competition data as an input and run from Cell 01 on a CPU. The successful run found a nested folder under `/kaggle/input/competitions/nfl-big-data-bowl-2027/`. Cell 01 searches recursively.
2. **Locally**, use a fresh Python environment with Jupyter. Set `NFL_DATA_DIR` before starting the notebook, or set `DATA_DIR` in Cell 01 to the single directory containing the eight files. With local inputs, `USE_KAGGLEHUB = False` avoids the optional download attempt.
3. **Run all 63 code cells in order.** The cells share objects, fitted pipelines and checkpoints. Set `SHOW_DIAGNOSTICS = True` in Cell 01 for the full exploration. The default hides much of the diagnostic output but still executes the code.
4. **Check Cell 63.** Look for the reported-precision match, six verified PNGs, four tables and the manifest. On Kaggle the export goes to `/kaggle/working/`. Locally it goes to the current directory. Save the ZIP before ending a temporary session.

<details>
<summary><strong>Python environment and local installation</strong></summary>

The saved Kaggle run used Python 3.13.18. These are the observed package versions. Different systems can produce small numeric changes and different serialized file hashes.

```bash
python -m pip install jupyterlab numpy==2.1.3 pandas==2.3.3 scipy==1.16.3 matplotlib==3.10.0 seaborn==0.13.2 scikit-learn==1.6.1 joblib==1.6.0 lightgbm==4.6.0 xgboost==3.4.1 catboost==1.2.10 Pillow==13.0.0
python -m jupyter lab
```

For a Windows path, set `DATA_DIR = r"D:\nfl\competition"` in Cell 01, replacing the example with your folder. For Linux or macOS, set `DATA_DIR = "/path/to/competition"`. KaggleHub is optional when the files are already available. Some checks assert exact counts for the original data release. Investigate differences before changing an assertion.

</details>

## Cell guide

The notebook has **63 code cells and 13 Markdown cells**. STAR stands for **Situation, Task, Action and Result**. I use the stable numbers in the first comment of each code cell. Execution numbers such as `In [9]` can change after a restart. Use the question in the table to choose a starting point, or search for a label such as `Cell 38`.

**Quick revision** · If I have five minutes, I revisit Cells [16](#cell-16), [21](#cell-21), [34](#cell-34), [36](#cell-36), [38](#cell-38), [39](#cell-39), [45](#cell-45), [49](#cell-49), [50](#cell-50), [54](#cell-54), [55](#cell-55) and [56](#cell-56). That covers eligibility, leakage, target precision, features, training and the main result.

| Code cells | Jump to a section | What I can explain |
| --- | --- | --- |
| 01–07 | [Inputs and player tracking](#inputs-and-player-tracking) | Which rows identify an athlete, an attempt and a tracking frame? |
| 08–15 | [Movement and the Speed Out experiment](#movement-and-the-speed-out-experiment) | Why did a promising cut measurement stay exploratory? |
| 16–20 | [Defining NFL routes](#defining-nfl-routes) | Which routes count and how is time to throw reconstructed? |
| 21–31 | [Estimating expected separation](#estimating-expected-separation) | How did I evaluate the route model without sharing players or plays? |
| 32–36 | [Building a reliable target](#building-a-reliable-target) | How do I turn thousands of routes into credible player labels? |
| 37–42 | [Measuring Gauntlet movement](#measuring-gauntlet-movement) | Which two measures survived the repeatability and redundancy checks? |
| 43–48 | [Developing the forecast](#developing-the-forecast) | What changed when I looked at a two-route receiver? |
| 49–51 | [Freezing the forecasts](#freezing-the-forecasts) | How did I save predictions before computing 2025 outcomes? |
| 52–54 | [Constructing holdout outcomes](#constructing-holdout-outcomes) | Why are only 23 of the 37 prospects scorable? |
| 55–56 | [Evaluating the forecasts](#evaluating-the-forecasts) | What does the main comparison show and how uncertain is it? |
| 57–63 | [Figures and reproducibility](#figures-and-reproducibility) | How are the six figures and four tables verified? |

**Evidence behind the guide** · The figures and headline scores come from the saved Kaggle run. Where the default display hides an exploratory table, the guide uses the matching detailed development output and the code that produced it. Worked examples are marked separately. All distances are in yards unless indicated otherwise.

<details>
<summary><strong>Where the 13 Markdown cells fit into the story</strong></summary>

These are reading checkpoints. The position counts every notebook cell, starting from 1. The code labels below remain unchanged if the kernel restarts.

| Position | Situation | Task | Action in the text | Result for the reader |
| ---: | --- | --- | --- | --- |
| 1 | Several years of football data | State the main question | Introduce the holdout finding and run order | A preview of the decision and setup |
| 9 | Multiple Combine drills | Explain the early tracking work | Separate exploratory Speed Out checks from the final drill | Clear scope for Cells 08–15 |
| 18 | Many possible NFL plays | Define the target population | List route and season eligibility | A rule reusable in 2025 |
| 24 | Context changes raw separation | Explain the first model | Describe grouped evaluation and E7 | A distinction between route estimation and player forecasting |
| 36 | Small route samples | Choose a stable outcome | Introduce split-half tests and route families | A reason to compare T2 with T3 |
| 41 | Development years serve different roles | Preserve time order | Explain 2023 folds and the 2024 forward test | A definition of the labels in Cell 36 |
| 43 | Runs point in opposite directions | Make comparable features | Introduce orientation, distance crossings and averaging | A common unit for the two directions |
| 50 | Candidate measures are ready | Set up model development | Describe the 2023–24 split and training weights | A boundary between exploration and testing |
| 57 | The next class must stay unseen | Specify the main test | Define the gain sign and lock sequence | A fixed metric and comparison |
| 61 | Only some rookies have routes | Handle unavailable labels | Explain the cohort join and missing values | Missing outcomes stay separate from zero |
| 65 | Multiple forecasts share the same players | Describe uncertainty | Specify the primary sample, subset and paired draws | Correct reading of the intervals |
| 68 | The notebook and article have different figure orders | Organize presentation | Explain why the main result appears first | A map from Cell 57 to Figure 6 |
| 75 | A rerun creates intermediate and final files | Define the export boundary | Explain checksums and aggregate exports | A checklist for the final archive |

</details>

<details>
<summary><strong>Which Python object should I inspect when a number looks wrong?</strong></summary>

| Cells | Object to inspect | Check before moving on |
| --- | --- | --- |
| 01–09 | `files`, `players`, `wr_motion`, `motion` | Eight file keys, unique IDs and a 0.1-second interval within events |
| 10–15 | `turn_df`, `sensitivity_common`, `adaptive_valid`, `repeat_df` | Each Speed Out attempt is matched once before comparing the two methods |
| 16–20 | `rookie_routes`, `dev_timing`, `out_phase` | Counts differ when valid timing and complete tracking are required |
| 21–31 | `model_data`, `cv_folds`, `temporal_predictions` | No receiver or play overlap in a fold. The 2024 expectation is trained on 2023. |
| 32–36 | `sample_growth_results`, `receiver_route_data`, `receiver_targets` | Separate the 26-person volume experiment from the 56 labeled receivers |
| 37–42 | `gauntlet_features`, `gauntlet_reliability`, `players41`, `gauntlet_combine42` | Reduce 127 attempts to 69 receivers before merging with the 56 targets |
| 43–48 | `train43`, `val43`, `w45`, `preds47` | Use only the 29 training receivers to fit each early pipeline and its weights |
| 49–51 | `plan49`, `models49`, `X50`, `pred50`, `file51` | Confirm all six prediction columns and the zero column before scoring |
| 52–54 | `routes52`, `X53`, `routes53`, `targets54` | Check 3,701 rows and 23 nonmissing T3 receiver means |
| 55–56 | `scores55`, `gains55`, `ci56`, `vszero56` | Expect 16, 8, 8 and 12 rows respectively |
| 57–63 | `out54`, `publication_archive` | Distinguish the working folder from the verified aggregate ZIP |

</details>

## Inputs and player tracking

[All sections](#cell-guide) · [01](#cell-01) · [02](#cell-02) · [03](#cell-03) · [04](#cell-04) · [05](#cell-05) · [06](#cell-06) · [07](#cell-07)

<a name="cell-01"></a>

### Cell 01 · Locate the competition data

- **Situation** The same project runs on Kaggle and a local machine, where input folders and writable directories differ.
- **Task** Find one complete source for all eight CSVs and make the run reproducible.
- **Action** I use `competition_inputs()` to check an explicit `NFL_DATA_DIR` first, then known input and cache locations when no override is set. The search handles nested folders and compressed CSVs. I reject duplicate required names within a candidate folder and allow an optional KaggleHub fallback. I record package versions and set up `diagnostics()`.
- **Result** The saved run found **8/8** files. `files` maps each filename stem to its path. `run_parent` separates working checkpoints from the final `publish_dir` on Kaggle.

<a name="cell-02"></a>

### Cell 02 · Check the player identity table

- **Situation** Every later merge depends on identifying the same player across files. Two players can share a name.
- **Task** Establish whether the roster supports a unique player lookup.
- **Action** I load `players`, compare row count with `nfl_id.nunique()`, inspect duplicate rows and review field types and missingness.
- **Result** The roster has **510 rows, 10 columns and 510 distinct IDs**, with no duplicate rows. Player ID becomes the link between tracking, Combine tests and NFL records.

<a name="cell-03"></a>

### Cell 03 · Count players by position and class

- **Situation** Missing draft details could silently shrink the pool if every column were required.
- **Task** Understand who is represented before filtering for wide receivers.
- **Action** I cross-tabulate position and draft year in `position_summary`. I check draft round, pick within round and overall pick together to distinguish fully absent from partly recorded information.
- **Result** The roster has **383** records contain all three fields, **127** lack all three and **zero** are partially filled. The receiver model does not depend on draft position. I avoid inferring a reason for missing picks from these blanks alone.

<a name="cell-04"></a>

### Cell 04 · Audit traditional Combine measurements

- **Situation** A player can have a Combine record and still lack an individual test time.
- **Task** Find the receiver cohort and distinguish missing rows from missing measurements.
- **Action** I audit `combine_results` for repeated IDs and null rates, create `wr_ids` from the roster and inspect `wr_combine` separately.
- **Result** All **106 wide receivers** have a Combine record. Individual measurements remain incomplete. This matters later when fitting the training-only median imputer.

<a name="cell-05"></a>

### Cell 05 · Count drill coverage without counting frames as attempts

- **Situation** A longer run generates more tracking rows. Ball and player observations also share an event.
- **Task** Compare drill participation using distinct athletes and attempts.
- **Action** I read six identifying columns from `combine_tracking`, group by drill type and name, and count distinct `nfl_id` and `event_id` values alongside raw rows. Coverage uses the 106 receiver IDs as the denominator.
- **Result** The full tracking file contains **463,189 rows across 6,310 events**. The receiver subset contains 132,378 rows across 106 players. The drill summaries reveal which tasks offer enough players to study.

<a name="cell-06"></a>

### Cell 06 · Separate entities and reconcile drill names

- **Situation** The same type of movement can have different names across classes, and the ball can move faster than the runner.
- **Task** Identify player-only observations and determine which drills have repeat attempts.
- **Action** I split `wr_player` from `wr_ball`, join draft year with a many-to-one check and count unique events per receiver per drill. I compare the player sets behind `SPEED_OUT_ROUTE_LEFT` and `SPEED_OUT_LEFT`.
- **Result** There are **108,403 player rows** and **23,975 ball rows**. The two Speed Out names cover 75 and 31 receivers respectively, with no overlap. Searching only one name would omit a group.

<a name="cell-07"></a>

### Cell 07 · Check the movement frames

- **Situation** Duplicated timestamps, invalid coordinates or implausible values can distort speed and direction calculations.
- **Task** Establish a reliable player-frame table before taking differences.
- **Action** I reload all tracking fields into `combine_tracking` and keep receiver rows marked `PLAYER` in `wr_motion`. I inspect position, speed, acceleration, reported distance, direction, event length and duplicate player-event-time keys.
- **Result** The table has **108,403 rows, 14 columns and 1,753 events**. The checks found zero repeated player-event timestamps, negative speeds or out-of-range recorded directions.

## Movement and the Speed Out experiment

[All sections](#cell-guide) · [08](#cell-08) · [09](#cell-09) · [10](#cell-10) · [11](#cell-11) · [12](#cell-12) · [13](#cell-13) · [14](#cell-14) · [15](#cell-15)

I first tried to compare a receiver’s Combine cut with an NFL OUT route. It taught me how to check tracking quality and how an appealing feature can fail a repeatability test. The final forecast uses the Gauntlet. Some exploratory plots here include 2025 Combine movement only.

<a name="cell-08"></a>

### Cell 08 · Reconstruct speed and direction changes

- **Situation** Differencing consecutive rows across two different runs would create a fictitious movement.
- **Task** Check the sampling clock and derive motion within each player-event sequence.
- **Action** I parse time, sort within `nfl_id` and `event_id`, calculate `dt`, and divide `hypot(dx, dy)` by elapsed time. I compute signed acceleration from changes in supplied speed and wrap direction changes to [−180°, 180°). A move from 359° to 1° is +2°.
- **Result** All **106,650** valid intervals were 0.1 seconds, or 10 Hz. Calculated and supplied speed correlated **0.9983**. The first row of each event naturally lacks a previous frame.

<a name="cell-09"></a>

### Cell 09 · Investigate distance and unstable headings

- **Situation** A field named `dis` may use a different calculation than step length. Direction also becomes unstable when a player barely moves.
- **Task** Identify which quantities can be interpreted safely before fitting turn rules.
- **Action** I compare `dis` with Euclidean distance, squared distance and `sqrt(dx⁴ + dy⁴)`. I inspect turns above 500°/s by speed and examine acceleration changes over time, also called jerk.
- **Result** The last expression tracked `dis` most closely in this sample, with correlation about 0.99998. The match is empirical. I would verify the field definition before using it as a physical distance. All **526** extreme angular changes occurred below 2 yd/s. Later turn checks use speed thresholds.

<a name="cell-10"></a>

### Cell 10 · Inspect raw and smoothed Speed Out paths

- **Situation** Small fluctuations in speed can become large spikes when differentiated.
- **Task** Check how much smoothing changes the shape and timing of a cut.
- **Action** I combine both Speed Out labels. For each class I inspect all paths and select a representative run near the median frame count. I compare raw speed with a five-frame, second-order Savitzky–Golay smooth, then differentiate both at 0.1-second spacing.
- **Result** The plots show where smoothing changes acceleration. I use the smoothed series for the exploratory turn detector. The final Gauntlet features use distance crossings and a separate calculation.

<a name="cell-11"></a>

### Cell 11 · Find a sustained Speed Out turn

- **Situation** A single noisy frame can look like a player turning.
- **Task** Mark a reproducible point near the middle of the cut.
- **Action** In `detect_speed_out_turn()` I smooth coordinates and speed, estimate velocities and obtain heading from `atan2`. I require an approach within 20° at ≥3 yd/s, then a crossing into 45°–135° sustained for three frames at ≥2 yd/s. I compare local braking with the strongest braking anywhere in the run.
- **Result** The rule detected turns in **45, 37 and 41** events across the three classes. Most maximum braking occurred outside the cut window. An athlete slowing down at the end of a drill can dominate a whole-run braking statistic.

<a name="cell-12"></a>

### Cell 12 · Test five fixed turn windows

- **Situation** The measurement changes if the window begins earlier or ends later.
- **Task** Separate sensitivity to the time window from changes in which athletes are included.
- **Action** I evaluate symmetric windows of ±0.3, 0.4, 0.5, 0.6 and 0.8 seconds. I keep events complete in every window, derive entry speed, minimum speed, recovery and braking, then compare receiver rankings after taking the median across attempts.
- **Result** All **123 events** support every window. In the ±0.6-second window, only **14.63%** of whole-run peak braking events were inside the cut. Widening the window to ±0.8 seconds gave the same proportion.

<a name="cell-13"></a>

### Cell 13 · Check what the window boundaries capture

- **Situation** A window can include the middle of the cut while missing the straight approach or the exit.
- **Task** Confirm that each window represents the intended movement phases.
- **Action** I test whether entry is within 20° of straight ahead, exit is within 20° of 90°, and the corresponding speed is at least 2 yd/s. I also flag whether minimum speed lies on a boundary.
- **Result** The ±0.5-second window captured both phases in **61.79%** of events. The ±0.6-second window reached **96.75%**. At ±0.8 seconds, both phases appeared in every event, but more minima fell on the final frame.

<a name="cell-14"></a>

### Cell 14 · Let the runner define the cut

- **Situation** Two receivers can take different amounts of time to perform the same turn.
- **Task** Build a movement-based alternative to a fixed time window.
- **Action** In `extract_adaptive_features()` I locate the last valid 20° crossing before the midpoint and the first valid 70° crossing around or after it. I interpolate between frames, measure duration, speed loss, braking, path geometry and speed 0.3 seconds after exit.
- **Result** All **123 events** produced complete values for 14 movement features. Here, speed retention means minimum speed divided by entry speed, expressed as a percentage. Gauntlet late-speed retention uses a different denominator.

<a name="cell-15"></a>

### Cell 15 · Check Speed Out repeatability

- **Situation** A detector that returns a value on every run can still produce inconsistent player rankings.
- **Task** Compare adaptive and ±0.6-second features on repeat attempts from the development classes.
- **Action** I match the same events, sort by actual start time, pair first and second attempts and compute Spearman correlation, absolute differences and relative noise.
- **Result** Of **82 runs by 69 development receivers**, only **13 receivers** had two attempts. Adaptive entry speed repeated well in this small group (ρ = 0.8407), while speed retention was near zero (ρ = −0.0248). The small paired sample limited confidence in the Speed Out features.

## Defining NFL routes

[All sections](#cell-guide) · [16](#cell-16) · [17](#cell-17) · [18](#cell-18) · [19](#cell-19) · [20](#cell-20)

<a name="cell-16"></a>

### Cell 16 · Define the rookie route cohort

- **Situation** A Combine result needs a specific NFL outcome and a consistent population.
- **Task** Create one eligibility rule that can be applied to development and holdout classes.
- **Action** In `eligible_routes16(years)` I join receiver IDs to player-play records and games. I require the rookie regular season, a recorded route, pass result `C`, `I` or `IN`, and no nullifying penalty. I include untargeted receivers. I assert complete separation and unique game-play-player keys in the selected rows.
- **Result** Calling the function for 2023–24 produces **6,536 + 4,496 = 11,032 routes** for 56 receivers. Cell 52 applies the same rule to 2025 after predictions are locked.

<a name="cell-17"></a>

### Cell 17 · Reconstruct time to throw

- **Situation** Tracking repeats a play event across several players. Conflicting timestamps can make the interval ambiguous.
- **Task** Calculate one defensible snap-to-release time per play.
- **Action** I read the development tracking files in chunks, filter eligible plays and keep `ball_snap` and `pass_forward`. I remove identical time records, discard conflicting times for a play-event and subtract snap time from pass time. The resulting play-level value is joined back to each receiver route.
- **Result** The 11,032 routes span **10,472 plays**. Timing is available for **10,985 routes** (99.57%). The 47 missing values remain identifiable for imputation. Of 1,171 OUT routes, 1,168 have valid timing.

<a name="cell-18"></a>

### Cell 18 · Compare separation across situations

- **Situation** A receiver facing a defender several yards off the line may start with more space than a receiver facing tight coverage.
- **Task** Determine which contextual variables deserve attention before comparing players.
- **Action** I summarize separation by route, coverage and throw-time group, inspect cushion and timing correlations, then count receivers available at different route thresholds.
- **Result** On OUT routes, mean space was **2.163 yards against man coverage** and **3.333 against zone**. These descriptive averages make a case for adjusting for situation. They do not isolate the causal effect of coverage.

<a name="cell-19"></a>

### Cell 19 · Reconstruct NFL OUT paths through pass release

- **Situation** A quarterback can release the ball before a receiver finishes breaking toward the sideline.
- **Task** Determine how much of the turn is actually observable at the measurement instant.
- **Action** I collect player frames between snap and release. I flip the field by play direction and starting side so positive movement means downfield and outward. I check endpoints and gaps, estimate heading over two frame intervals and mask speeds below 2 yd/s. I classify the movement phase.
- **Result** In total, **1,167 of 1,168** timed OUT routes have complete tracking, totaling 34,604 tracked rows. The release can occur before entry, during the turn, after exit or with an unclear approach. These labels describe the observed portion of the route.

<a name="cell-20"></a>

### Cell 20 · Stress-test the OUT phase labels

- **Situation** Small changes to an angle threshold might move an athlete from one phase to another.
- **Task** Find out how robust a completed-cut target would be.
- **Action** I reproduce the baseline 20° approach, 70° exit and two-frame rule. I vary approach and exit angles, require one or three frames, and separately mirror the heading to diagnose inward movement.
- **Result** Baseline reproduction reached 100%, but only **628 routes** retained the same phase across settings. Just **174 routes from 40 receivers** consistently reached the exit. Restricting the primary outcome to those exits would leave a small, selected sample.

## Estimating expected separation

[All sections](#cell-guide) · [21](#cell-21) · [22](#cell-22) · [23](#cell-23) · [24](#cell-24) · [25](#cell-25) · [26](#cell-26) · [27](#cell-27) · [28](#cell-28) · [29](#cell-29) · [30](#cell-30) · [31](#cell-31)

**One route is the unit of analysis in Cells 21–31.** A 1.3-yard error describes uncertainty about where a receiver is relative to a defender on a single play. Cell 55 evaluates season averages per receiver. Comparing those two MAEs directly would mix different problems.

<a name="cell-21"></a>

### Cell 21 · Establish a baseline and guard against leakage

- **Situation** The same receiver appears in many rows. Teammates can also appear on the same play. A random row split could let the model learn from the very player or play it is being tested on.
- **Task** Create a fair comparison for all route models.
- **Action** I build ten context variables, including a route-by-coverage interaction and two missingness flags. I create five `GroupKFold` splits by receiver, remove training rows on held-out plays and assert both separations. I compare a training-fold route mean, with overall mean fallback, against a ridge model with α = 10. For this route model, I median-impute the numeric inputs, expand them with cubic splines at five quantile knots and standardize them. The spline terms allow a curved response. I one-hot encode categories and pass the missingness flags through.
- **Result** The out-of-fold (OOF) MAE falls from **1.5754 to 1.3918 yards**. Each OOF estimate comes from a model that excluded the corresponding receiver and shared plays. I save `cv_folds` for later experiments.

<a name="cell-22"></a>

### Cell 22 · Test a random forest

- **Situation** Coverage, cushion and throw timing can interact. Separate spline curves can capture changes in shape while missing interactions among the variables.
- **Task** Measure how much a nonlinear tree model improves upon ridge.
- **Action** I define a tree preprocessor with numeric imputation and one-hot encoding, then fit 300 trees with maximum depth 12 and at least 15 observations per leaf. `run_model_cv()` clones the pipeline for each saved split and stores training and validation errors.
- **Result** Pooled OOF MAE reached **1.3375 yards**, about 3.9% lower than ridge. The mean train-to-validation MAE gap was 0.0713. The gap tells me how much accuracy the forest loses on held-out receivers.

<a name="cell-23"></a>

### Cell 23 · Compare shallow boosted trees

- **Situation** Random forests average many separately fitted trees. Boosting builds trees in sequence to correct previous errors.
- **Task** See whether the second approach generalizes better on the same receivers.
- **Action** I run XGBoost with 300 trees, depth 3 and learning rate 0.04. I inspect pooled MAE, OUT-only errors, coverage groups and how often it wins against the forest.
- **Result** XGBoost reached **1.3399 yards** overall and beat the forest in **two of five** folds. The small difference is a useful reminder to keep a strong benchmark.

<a name="cell-24"></a>

### Cell 24 · Benchmark LightGBM

- **Situation** The first boosted model did not improve overall error. Other tree structures and regularization choices could behave differently.
- **Task** Compare LightGBM on the same data and inspect errors at receiver level.
- **Action** I fit 300 trees with learning rate 0.035, 15 leaves, maximum depth 4 and at least 40 samples per child. I compare OOF scores and use 5,000 paired draws of the 51 receivers with OUT routes. The bootstrap in this particular cell uses **XGBoost** as the reference.
- **Result** LightGBM achieves **1.3332 yards** overall and **1.3664** on OUT routes. In this cell’s bootstrap, positive differences favor XGBoost. Cell 25 changes that reference, so reading the sign correctly matters.

<a name="cell-25"></a>

### Cell 25 · Check native categorical handling with CatBoost

- **Situation** One-hot encoding turns categories into separate indicators. A model that processes categories directly provides a useful comparison.
- **Task** Benchmark CatBoost fairly and consolidate all six approaches, including the route-mean baseline.
- **Action** I pass six categorical fields to CatBoost, use 400 iterations at depth 5 and verify exactly one held-out prediction per route. I compare folds, OUT residuals, ranking stability and paired receiver errors with LightGBM as the reference.
- **Result** CatBoost records **1.3435 yards** overall. LightGBM has the lowest pooled MAE and wins **four of five** folds. All 11,032 rows have OOF predictions. I continue feature tests with LightGBM.

<a name="cell-26"></a>

### Cell 26 · Add field position and game state

- **Situation** An identical route has different available space near the goal line and at midfield.
- **Task** Create additional context without multiplying rows in the join.
- **Action** I match the original receiver-play keys, add team information and derive eight candidates in four groups. They cover detailed coverage, down and distance, yards to goal and red zone, plus quarter, score difference and half-clock time.
- **Result** The candidate design grows from **10 to 18 columns** while retaining all 11,032 rows. All keys match. The 40 missing half-clock values correspond to overtime observations.

<a name="cell-27"></a>

### Cell 27 · Test feature groups one at a time

- **Situation** An expanded feature set can add complexity without improving predictions.
- **Task** Identify which groups improve performance when the estimator and evaluation splits stay fixed.
- **Action** I run eight configurations, E0 through E7, over five folds. I compare overall and OUT MAE, RMSE, R², receiver-averaged error, bias by coverage and paired uncertainty.
- **Result** Across **40 fits**, `E7_Coverage_Field` gives the lowest overall and OUT MAE of these eight configurations. It retains 13 inputs. The original E0 has lower absolute OUT bias, so the choice depends on the evaluation criterion.

<a name="cell-28"></a>

### Cell 28 · Validate E7 on the next class

- **Situation** A model selected on mixed-year folds may perform differently when deployed on a later class.
- **Task** Compare a short list under a 2023-to-2024 time split and test the red-zone flag.
- **Action** I compare E0, E1, E7 and E8. E8 drops the red-zone indicator from E7 while keeping yards to goal. I fit on 6,536 routes from 2023 and evaluate on 4,496 routes from 2024, including 498 OUT routes.
- **Result** E7 leads the shortlist on OUT MAE in both grouped and temporal checks. Its 2024 MAE is **1.27456 yards overall** and **1.29406 on OUT routes**. I retain its temporal predictions for Cell 36. The 2024 class is development validation.

<a name="cell-29"></a>

### Cell 29 · Reconstruct starting position at the snap

- **Situation** Two receivers with the same recorded alignment can start at different depths and distances from the sideline.
- **Task** Measure that geometry and assess whether E7 misses a systematic effect.
- **Action** I extract receiver frames at the snap, check direction and position conflicts, convert field coordinates to nearest-sideline distance and depth behind the line of scrimmage, and retain snap speed. I examine E7 residuals across position groups.
- **Result** I recover **10,997 snap observations**. Of 1,171 OUT routes, 1,169 have complete spatial features. The expanded 16-column table retains all 11,032 routes.

<a name="cell-30"></a>

### Cell 30 · Decide whether the extra tracking is worthwhile

- **Situation** A gain in one temporal split may disappear when the same features are tested across receiver folds.
- **Task** Compare E7 with five spatial variants and make the trade-off explicit.
- **Action** I add sideline distance, depth, their combination, snap speed or all three. I compare pooled and OUT errors, time-based scores, subgroup bias and paired receiver intervals.
- **Result** The full spatial model improves 2024 overall MAE from **1.27456 to 1.25220**. Grouped OUT MAE goes from **1.33223 to 1.34003**, and the paired OUT receiver gain intervals include zero. I retain E7 as the simpler reference. The stronger temporal result for the spatial model remains a useful alternative to test again.

<a name="cell-31"></a>

### Cell 31 · Explain the context estimate

- **Situation** A good average score does not tell a scout which game information the model relies on.
- **Task** Measure E7’s reliance on related inputs and construct exploratory residuals.
- **Action** I shuffle each feature group jointly 30 times inside held-out OUT data for each fold. I measure the increase in MAE and also average errors by receiver. Then I subtract OOF expectations from observed separation for the development routes.
- **Result** Shuffling cushion, coverage or throw timing raises OUT MAE by about **0.145, 0.117 and 0.082 yards**, respectively. Grouped permutation measures reliance under this test. It cannot prove that changing the feature causes the difference. The 11,032 residuals support target exploration.

<details>
<summary><strong>All 13 E7 fields and why they enter the route model</strong></summary>

| Group | Source columns and derived inputs | Interpretation |
| --- | --- | --- |
| Initial space | `cushion`, `cushion_missing` | Starting cushion with an indicator for an unavailable observation |
| Timing | `time_to_throw`, `ttt_missing` | Seconds from snap to pass and a missingness flag |
| Route and defense | `route_ran`, `team_coverage_man_zone`, `team_coverage_type`, `route_coverage` | Route family, broad and detailed defense, and an interaction such as `GO__ZONE_COVERAGE` |
| Offensive setup | `receiver_alignment`, `offense_formation`, `in_motion_at_ball_snap` | Where and how the offense begins the play |
| Field position | `yards_to_goal`, `red_zone` | Distance to the opponent’s goal line and an indicator for 20 yards or fewer |

This is the input count before one-hot encoding. If the ball is on the offense’s own 30, the opposing goal is 70 yards away. At the opponent’s 30, it is 30 yards away. Receiver identity is a grouping key. The route estimator does not use it as a predictor.

</details>

## Building a reliable target

[All sections](#cell-guide) · [32](#cell-32) · [33](#cell-33) · [34](#cell-34) · [35](#cell-35) · [36](#cell-36)

<a name="cell-32"></a>

### Cell 32 · Check whether OUT-only averages hold up

- **Situation** A player with very few OUT routes can rank highly on the strength of one unusual play.
- **Task** Test the stability of raw separation and residuals for the same receiver across different sets of games.
- **Action** I compare raw separation with E7, S1 and S5 residuals. I use 500 random game splits within class, compare early and late weeks and vary minimum routes per half. Keeping games intact avoids putting different routes from a single game on both sides.
- **Result** The median receiver has **16 OUT routes**. Only **19 of 51** have at least 20 over the whole season. With at least one per half the median random-split E7 correlation is **0.0112**. That weak agreement motivates a broader target.

<a name="cell-33"></a>

### Cell 33 · Compare four definitions of rookie separation

- **Situation** OUT routes match the original cutting question, but a narrow definition removes many observations.
- **Task** Assess four possible balances between route specificity and sample size.
- **Action** I use identical random game partitions and one early-versus-late partition for T0, T1, T2 and T3. I compare receiver coverage, rank agreement and average absolute differences at several thresholds.
- **Result** The route counts increase from **1,171 to 2,339 to 10,351 to 11,032**. T2 and T3 both cover 56 receivers. Better agreement on a broader target could reflect its larger sample. Cell 34 tests that possibility directly.

| Label | Definition | Development receivers | Role |
| --- | --- | ---: | --- |
| T0 | OUT only | 51 | Original narrow question |
| T1 | IN and OUT | 54 | Intermediate comparison |
| T2 | OUT, IN, GO, HITCH, CROSS, POST, CORNER and SLANT | 56 | Sensitivity target. In this dataset it excludes SCREEN, FLAT, WHEEL and ANGLE. |
| T3 | Every eligible route from Cell 16 | 56 | Primary target |

<a name="cell-34"></a>

### Cell 34 · Hold the players fixed and vary the route count

- **Situation** Raising a minimum-route threshold changes both the number of observations and which receivers qualify.
- **Task** Study the effect of route volume while keeping the receiver group constant.
- **Action** Experiment A matches each half’s OUT count across all four targets for 25 receivers. Experiment B uses the same 26 receivers with at least 50 T2 routes per half. I draw 5, 10, 20, 30, 40 or 50 routes without replacement within each half, 500 times per size. I compare Weeks 1–9 with 10–18.
- **Result** For T3, median rank agreement rises from **0.0451 to 0.3723**. The mean absolute early–late gap falls from **0.8920 to 0.2719 yards**, about 69.5%. More observations help, although sizeable variation remains even at 50 routes per half.

<a name="cell-35"></a>

### Cell 35 · Test empirical Bayes shrinkage

- **Situation** A noisy early-season average can look extreme. A larger sample usually warrants more confidence.
- **Task** Check whether pulling early estimates toward a population mean improves later-season forecasts.
- **Action** I use 2024 residuals from a context model trained on 2023. I estimate route, game and between-receiver variation from Weeks 1–9, shrink each early mean according to its precision, then compare it with Weeks 10–18 for 24 matched receivers.
- **Result** T3 MAE falls from **0.40028 for raw SOE to 0.28821 for shrinkage**. The gain interval [−0.06070, +0.27308] crosses zero. This experiment changes the estimate itself. Cell 45 instead keeps observed means as targets and changes how much influence they have during training.

<a name="cell-36"></a>

### Cell 36 · Construct the actual training labels

- **Situation** The earlier grouped OOF residuals mix development years. Using those residuals as 2023 labels could let a model trained with 2024 plays inform a 2023-to-2024 forecast.
- **Task** Build receiver labels in the same time order as the forecasting exercise.
- **Action** For 2023 alone I create five receiver folds and remove shared plays from each training set. For 2024 I reuse the E7 model predictions made from 2023 training data. I calculate `temporal_soe` per route and aggregate means, games and route counts by receiver and target.
- **Result** `receiver_route_data` contains 11,032 routes. `receiver_targets` contains **56 unique receivers**, including 29 in 2023 and 27 in 2024. The largest discrepancy when reproducing 2024 SOE is zero. These are the labels used to train the Combine models.

## Measuring Gauntlet movement

[All sections](#cell-guide) · [37](#cell-37) · [38](#cell-38) · [39](#cell-39) · [40](#cell-40) · [41](#cell-41) · [42](#cell-42)

<a name="cell-37"></a>

### Cell 37 · Align runs made in opposite directions

- **Situation** A receiver can cross the field in either direction and turn at the far end. Averaging raw coordinates could cancel the movement I care about.
- **Task** Locate the straight portion of the drill and check the tracking record before selecting boundaries.
- **Action** I filter `wr_motion` to development Gauntlet runs, sort timestamps within attempts, inspect coordinate ranges, identify the dominant axis and orient progress away from each starting point. I plot normalized paths and speed against distance, checking backward movement and end turns.
- **Result** The development data contain **11,644 frames, 127 attempts and 69 receivers**. Along-field progress for this drill follows the Y axis. The final feature calculation uses signed Y progress and lateral X movement.

<a name="cell-38"></a>

### Cell 38 · Engineer 26 candidate measurements

- **Situation** Sampling every tenth of a second means faster runners contribute fewer frames over the same distance.
- **Task** Compare equivalent spatial sections for every athlete.
- **Action** I linearly interpolate time, lateral position and speed at the first crossing of each whole yard from 5 through 40. The primary section is 15–40, with a 20–35 core. I flag a turn after two consecutive same-sign headings of at least 15° in magnitude, from yard 15 onward at ≥2 yd/s. I derive speed, acceleration, path and heading measures.
- **Result** `gauntlet_features` contains **127 valid runs × 26 candidate features** plus identifiers and diagnostics. No feature values are missing or infinite. The earliest detected turn is at **43.1667 yards**, beyond the chosen end. See the [feature dictionary](#feature-dictionary) for the calculations.

<a name="cell-39"></a>

### Cell 39 · Test the same receiver in both directions

- **Situation** A run-level difference might come from the receiver, the direction, order of attempts or ordinary measurement error.
- **Task** Quantify how well measurements agree when the same person runs the other way.
- **Action** I pair Y+ and Y− by year and receiver, calculate class-specific Spearman correlations and concordance, then average using class sizes. I estimate typical error and relative noise. I resample whole pairs within draft class 3,000 times and check sensitivity to the one unusual attempt sequence.
- **Result** There are **31 pairs in 2023 and 27 in 2024**. Of 26 candidates, 20 have positive bootstrap intervals and 17 reach ρ ≥ 0.50. Minimum speed ranks first at 0.7069, forward speed reaches 0.6519 and mean absolute heading reaches 0.6336. The design cannot completely separate order effects from direction.

<a name="cell-40"></a>

### Cell 40 · Move the measurement boundaries

- **Situation** A highly repeatable minimum speed might simply measure how fast the receiver enters the chosen window.
- **Task** Check whether rankings and repeatability survive a change in boundaries.
- **Action** I reproduce the baseline and calculate six measures over 15–40, 12–40, 18–40, 15–37, 15–42, 18–37 and 20–35 yards. I track where minimum speed occurs, check interpolation against native samples and compare other speed definitions using paired resamples.
- **Result** The 7 × 127 design yields **889 run-window records**. The minimum lies at yard 15 in 85 runs and yard 40 in 25. In **118 of 127** runs it is within two yards of either boundary. Forward-speed rankings stay highly consistent with baseline across alternative windows (lowest ρ = 0.9832). I use forward speed because it describes the entire section clearly.

<a name="cell-41"></a>

### Cell 41 · Remove redundant measurements

- **Situation** Mean speed, duration and several split speeds can describe much the same thing. Adding them all to a small regression wastes information.
- **Task** Select one interpretable speed measure and check whether directional movement still repeats after accounting for speed.
- **Action** I average available attempts per receiver, screen for ρ ≥ 0.50 with a bootstrap lower bound above zero, and flag pairs whose absolute within-class correlation reaches 0.85. For conditional repeatability I regress each direction’s ranks on the two speed ranks and correlate the residual ranks.
- **Result** A total of **62 pairs** among 17 reliable measures cross the redundancy threshold. Forward speed and mean absolute heading have within-class ρ = **−0.3224**. Four candidate measures retain positive adjusted intervals. Mean absolute heading has the strongest adjusted repeatability. I carry it forward with speed.

<a name="cell-42"></a>

### Cell 42 · Compare drill measurements with sprint testing

- **Situation** If the drill repeats what the 40-yard dash already captures, it may add little to a Combine evaluation.
- **Task** Compare the selected movements with traditional measures and check whether the same movement repeats after accounting for sprint times.
- **Action** I merge 12 traditional measurements and one composite benchmark with the 69 receivers. I use available pairs for each correlation. For the matched 55 receivers I adjust ranks for 40-yard time and 10-yard split, then additionally adjust heading for both Gauntlet speeds. I preserve class membership in 3,000 draws.
- **Result** Against the 40-yard dash, ρ is **+0.0332 for speed** and **+0.0788 for heading**. Sprint-adjusted repeatability is 0.6389 and 0.6675, respectively. After also controlling for drill speeds, heading reaches **0.6618**. These comparisons establish how consistently receivers perform the drill. NFL prediction is a separate question.

## Developing the forecast

[All sections](#cell-guide) · [43](#cell-43) · [44](#cell-44) · [45](#cell-45) · [46](#cell-46) · [47](#cell-47) · [48](#cell-48)

**Repeatability** compares two measurements of a player. Prediction compares a forecast with a later NFL outcome. The 2024 class helps develop the procedure, so the independent holdout comparison comes later.

<a name="cell-43"></a>

### Cell 43 · Run the first receiver forecast

- **Situation** I have two defensible movement measures and 56 receiver labels. Fitting and evaluating on the same players would overstate performance.
- **Task** Test whether the two measures add value beyond ordinary Combine tests on the next class.
- **Action** I join `receiver_targets` to `gauntlet_combine42` one-to-one. I fit the imputer, standardization and ridge with α = 10 on 29 receivers from 2023. I compare five feature sets and three constant forecasts on 27 receivers from 2024, then repeat scoring for the 21 with at least 20 T3 routes.
- **Result** The equal-weight combined model records **0.37212 MAE** versus 0.37640 for traditional tests and 0.33950 for zero. The gain over traditional tests is +0.00428, but the zero forecast is more accurate in this experiment.

| Receiver model | Predictors | Count |
| --- | --- | ---: |
| Traditional | `combine_height`, `combine_weight`, `forty`, `ten_yd_split`, `vertical`, `broad_jump` | 6 |
| Gauntlet only | `primary_forward_speed` and `mean_abs_heading` | 2 |
| Base + speed | Traditional plus forward speed | 7 |
| Base + heading | Traditional plus mean absolute heading | 7 |
| Base + both | Traditional plus both Gauntlet measures | 8 |

The constant development benchmarks are zero, the training mean and the training median. The final frozen comparison retains Traditional, Base + heading and Base + both, plus the zero benchmark.

<a name="cell-44"></a>

### Cell 44 · Find influential receivers

- **Situation** One 2023 receiver averaged +1.5599 yards of SOE over only two routes. That extreme estimate received the same training weight as a full season.
- **Task** Measure whether the apparent improvement survives the removal of individual receivers.
- **Action** I first reproduce Cell 43. I omit validation receivers one at a time and rescore fixed predictions. For training omissions I refit both models. I repeat the comparisons for the full and higher-volume samples.
- **Result** Across **106 omission evaluations**, the primary gain changes from +0.00428 to **−0.00821** when the two-route training receiver is omitted. This motivates a systematic way to handle label precision while retaining eligible receivers.

<a name="cell-45"></a>

### Cell 45 · Weight the fit by outcome precision

- **Situation** Two players with the same number of routes can have different information content if one played in only a few games.
- **Task** Reduce the impact of noisy training averages without giving prolific receivers unlimited influence.
- **Action** In `fit45()` I estimate route, game and between-receiver variances from the 2023 training data. I account for how concentrated a receiver’s routes are across games, form inverse-variance weights and normalize them to mean one. I pass these weights to ridge and keep 2024 scoring equal per receiver.
- **Result** The two-route receiver receives a relative weight of **0.03013**. The weight-based effective sample size is **25.38 of 29**. Weighted T3 MAE is 0.33926 for Traditional and 0.33899 for Base + both. The tiny +0.00027 gain illustrates the difference between improving the training method and finding extra Gauntlet value.

<a name="cell-46"></a>

### Cell 46 · Repeat with common routes only

- **Situation** Screens and short releases can produce separation for reasons related to the play design. A small modeling gain could depend on route selection.
- **Task** Check whether the conclusion changes when four families of routes are removed.
- **Action** I exclude SCREEN, FLAT, WHEEL and ANGLE, rebuild T2 means, and re-estimate weights for the T2 training sample. I compare equal and weighted models on the same validation receivers and resample T2 and T3 gains together.
- **Result** T2 removes **681 of 11,032** development routes. Weighted gain is **+0.00116** for T2 versus **+0.00027** for T3 across all 27 receivers. The paired difference interval includes zero. T3 remains primary and T2 remains a sensitivity check.

<a name="cell-47"></a>

### Cell 47 · Separate speed from heading

- **Situation** A nearly zero combined gain can hide two features pulling predictions in different directions.
- **Task** Measure the contribution of each feature alone and after including the other.
- **Action** I fit four weighted variants for each target. I compare five paired contrasts for MAE and ranking with 10,000 draws. I verify T2 labels against the saved target because Cell 46 temporarily uses the training helper’s `T3_soe` field for T2 values.
- **Result** In the 27-receiver T3 panel, adding only heading to the base improves MAE by **+0.00727**. Adding only speed changes it by **−0.00450**. The heading interval [−0.00626, +0.02109] includes zero. Heading earns a secondary holdout comparison.

<a name="cell-48"></a>

### Cell 48 · Ask what would change with a different training sample

- **Situation** Resampling only the validation class cannot tell me how much the training receivers influence a fitted coefficient.
- **Task** Estimate training uncertainty separately from evaluation uncertainty.
- **Action** I draw 2,000 bootstrap samples of the 29 training receivers. Each draw re-estimates weights and refits three ridge models. I score the original validation group and independently resampled validation groups. I convert the standardized heading coefficient back to yards per degree.
- **Result** Across **6,000 bootstrap fits**, the observed heading coefficient is +0.03232 yd/degree, with a 95% bootstrap range of **[−0.04588, +0.11847]**. Its sign is negative in 26.75% of refits. The two-sample heading MAE gain interval is [−0.01576, +0.04053]. I would avoid coaching a receiver to deviate more based on that coefficient.

## Freezing the forecasts

[All sections](#cell-guide) · [49](#cell-49) · [50](#cell-50) · [51](#cell-51)

<a name="cell-49"></a>

### Cell 49 · Fix the evaluation protocol and train the final receiver models

- **Situation** Seeing 2025 results before choosing the feature set, metric or minimum route count would make a favorable result easier to find by chance.
- **Task** Define the primary comparison in advance and make the exact forecasts reproducible.
- **Action** I record the training years, targets, features, α, eligibility, contrasts, draw count and seed in `plan49`. I reproduce all six development prediction sets. I then estimate separate T3 and T2 weights using both development years and fit three receiver pipelines for each target.
- **Result** All six reproduced development prediction sets show zero difference at the printed precision. Final fits use **56 receivers**, with weight-based effective sizes of **46.16 for T3** and **45.45 for T2**. The run writes `receiver_models.joblib` and `protocol.json` and checks the saved model.

<a name="cell-50"></a>

### Cell 50 · Save the 2025 predictions before constructing outcomes

- **Situation** Applying a subtly different measurement formula to a new class could create artificial change.
- **Task** Show that the prediction-time extractor matches development and lock forecasts for every available 2025 receiver.
- **Action** I verify the model hash, reproduce 127 development attempts and all eight receiver inputs, then use the same first-crossing algorithm on the 2025 Combine. I average each receiver’s available runs and call the six frozen pipelines. I save predictor values, forecasts and checksums.
- **Result** The largest heading difference in development was about **2.58 × 10⁻¹⁴ degrees**. The holdout has 34 receivers with two attempts and three with one. Four 40-yard times, four splits, five vertical jumps and six broad jumps are missing. The frozen imputer supplies training medians for those entries. Both Gauntlet fields are complete. Its **71 runs yield 37 receivers × 6 models = 222 predictions**, with no missing forecasts. The zero benchmark is an extra constant column.

<a name="cell-51"></a>

### Cell 51 · Train the final route context model

- **Situation** The receiver forecasts are fixed, but the NFL benchmark is still needed to construct 2025 SOE.
- **Task** Fit one E7 route model with all available development routes while protecting the saved forecasts.
- **Action** I verify the four locked files, recreate the feature schema and reproduce the 2023-to-2024 route predictions. I then train the selected LightGBM pipeline on all 11,032 development routes, save it as `e7_context_2023_2024.joblib` and check predictions after reloading.
- **Result** The temporal reproduction differs by at most **8.88 × 10⁻¹⁶ yards**. The final estimator has 13 input fields. Both targets use this same expectation model. The receiver forecasts stay unchanged.

## Constructing holdout outcomes

[All sections](#cell-guide) · [52](#cell-52) · [53](#cell-53) · [54](#cell-54)

<a name="cell-52"></a>

### Cell 52 · Prepare the NFL holdout

- **Situation** Prediction coverage and observable NFL outcomes need separate accounting. Some prospects have no qualifying routes.
- **Task** Recreate the development eligibility and timing rules before applying them to 2025.
- **Action** I verify the original forecast files, reconstruct the cohort with `eligible_routes16()` and compare development membership and time-to-throw values. I then process the 2025 game tracking, mark ambiguous or absent timing as missing and flag the common routes.
- **Result** Both development years have zero timing mismatches. In 2025, **3,701 T3 routes** span 185 games. T2 retains **3,510** after removing 191. There are 10 route rows with missing timing and 195 with missing cushion. The nine missing play times affect ten routes because a play may involve multiple receivers.

<a name="cell-53"></a>

### Cell 53 · Estimate expected separation on 2025 routes

- **Situation** Even a correctly saved model can produce incorrect outputs if category encodings or field coordinates change.
- **Task** Reproduce all 13 E7 fields in training order, then calculate one SOE value per holdout route.
- **Action** I join field position, reconstruct the categorical interaction and missingness flags, and compare every development column with the original input. I check unseen categories and pass the ordered columns through the frozen pipeline. A new alignment appears once, an unseen motion label five times and new route-coverage combinations three times. The encoder ignores unseen levels in their respective feature blocks. For each route I subtract expected separation from observed separation at pass release.
- **Result** All development columns match and the maximum development prediction difference is **0.0**. On 3,701 T3 routes, E7 has **MAE 1.32109**, **R² 0.29951** and mean route SOE **−0.00905**. All routes have outcomes. These scores describe the context model.

<a name="cell-54"></a>

### Cell 54 · Lock receiver outcomes

- **Situation** A receiver with no eligible route has an unknown average. Assigning zero would assert performance exactly at expectation.
- **Task** Build accurate T3 and T2 outcomes while preserving every ID in the frozen cohort.
- **Action** I verify that the aggregation reproduces the development counts and means, calculate receiver means and game counts separately for each target and join them to all 37 IDs. I retain missing SOE for unavailable receivers and flag those with at least 20 routes in both sets.
- **Result** `receiver_targets.csv` contains **37 entries, 23 scored receivers, 14 unavailable outcomes and 18 matched higher-volume receivers**. The receiver-weighted T3 mean is **+0.00713**, unlike the route-weighted −0.00905. Route counts and individual SOE averages vary together, so the weighting changes the answer. T2 and T3 receiver ranks correlate 0.96739.

## Evaluating the forecasts

[All sections](#cell-guide) · [55](#cell-55) · [56](#cell-56)

<a name="cell-55"></a>

### Cell 55 · Score the locked models

- **Situation** The forecast and outcome files are now locked separately. I can compare them for the first time.
- **Task** Test the agreed primary hypothesis first, then inspect the planned sensitivity panels.
- **Action** I verify checksums and identifier alignment. For each target and sample, `score55()` calculates equal-receiver MAE, RMSE, forecast bias, R² and Spearman correlation. I compare errors receiver by receiver and count improvements, ties and regressions.
- **Result** Four panels × four forecasts yield **16 model scores** and **eight comparisons** with Traditional. For the main test, **0.144307 − 0.154200 = −0.009893 yards**. Ten receivers improve, 13 worsen and none tie. No model is refitted.

<a name="cell-56"></a>

### Cell 56 · Put uncertainty around paired differences

- **Situation** A gain of a few thousandths of a yard can change if the holdout contains a different set of rookies.
- **Task** Estimate uncertainty while keeping each player’s observed value and competing predictions together.
- **Action** With seed 49 I sample receiver indices with replacement 10,000 times within each sample size. All models and both target definitions use matched indices within a panel size. I recalculate average ranks for ties in each draw, compute paired score differences and take the 2.5th and 97.5th percentiles. I keep model fits fixed.
- **Result** The primary MAE gain interval is **[−0.025039, +0.004943]** and the ranking gain interval is **[−0.143150, +0.227659]**. All eight MAE intervals and all eight rank intervals for the incremental comparisons include zero. The 12 MAE comparisons against a zero forecast have positive lower limits. These are individual intervals conditional on the saved fits.

## Figures and reproducibility

[All sections](#cell-guide) · [57](#cell-57) · [58](#cell-58) · [59](#cell-59) · [60](#cell-60) · [61](#cell-61) · [62](#cell-62) · [63](#cell-63)

The notebook produces the main result first. The six figures are numbered in reading order for the article, so **Cell 57 makes Figure 6** and **Cell 58 makes Figure 1**.

<a name="cell-57"></a>

### Cell 57 · Figure 6 on forecast improvement

- **Situation** A model can beat zero and still fall short of the best available baseline.
- **Task** Make the two benchmark comparisons easy to read without reversing the gain sign.
- **Action** I extract the 23-receiver T3 panel, check that differences of gains against zero reproduce the direct gains and plot points with paired 95% intervals. The first row is the main comparison.
- **Result** `Gauntlet_2025_holdout.png` shows two intervals crossing zero against Traditional and three intervals above zero against the zero benchmark. A point to the right means smaller absolute error than the named reference.

<a name="cell-58"></a>

### Cell 58 · Figure 1 on two runs at similar speeds

- **Situation** A mean heading of a few degrees is hard to picture from a coefficient alone.
- **Task** Illustrate directional movement at almost equal forward speeds without selecting examples by NFL performance.
- **Action** I reconstruct the development runs, then look for different receivers in the same class and direction, at most 0.05 yd/s apart and on opposite sides of the median heading. Among 80 candidates, I favor speeds near the median and angles near the first and third quartiles.
- **Result** `Gauntlet_movement.png` shows **8.4856 versus 8.5064 yd/s** and **1.0246° versus 2.3188°**. The lateral scale is enlarged to make the paths visible. This pair illustrates a measurement and cannot establish a performance effect.

<a name="cell-59"></a>

### Cell 59 · Figure 2 on opposite-direction rankings

- **Situation** A pooled scatterplot could reflect a difference between years instead of a repeatable ranking within each year.
- **Task** Show the paired comparison at the receiver level and restore the original units alongside the ranks.
- **Action** I convert each direction’s values to within-class percentiles, plot the two percentiles for each receiver and add an equal-rank diagonal. I reproduce class-weighted Spearman correlations using the original 3,000 stratified draws and report median absolute gaps.
- **Result** `Gauntlet_repeatability.png` shows **ρ = 0.652 for speed** and **0.634 for heading**. Median gaps are **0.22 yd/s and 0.47°**. Higher heading percentiles mean greater deviation. The direction of the scale carries no judgment about skill.

<a name="cell-60"></a>

### Cell 60 · Figure 3 on sprint testing

- **Situation** The 40-yard scatterplot and the conditional repeatability calculation use different eligibility rules.
- **Task** Show both results without mixing their denominators.
- **Action** I calculate class-specific correlations for 34 and 29 timed receivers and verify the weighted results against `Speed_Within_Year` and `Angle_Within_Year` in `corr42`. I then rebuild the adjustment on the 55 paired receivers with both sprint times, recomputing ranks and controls in each bootstrap draw.
- **Result** `Gauntlet_sprint_comparison.png` shows near-zero associations with the 40. In the matched sample, adjusting for sprint times changes speed repeatability from 0.6490 to 0.6389 and heading from 0.6715 to 0.6675. The separate 0.6618 figure also controls for Gauntlet speeds.

<a name="cell-61"></a>

### Cell 61 · Figure 4 on sample size

- **Situation** Reporting only a correlation can hide how far apart two estimates are in yards.
- **Task** Show rank stability and absolute disagreement for the same athletes side by side.
- **Action** I use Cell 34’s six route counts, verify that every point contains 26 receivers and 500 valid draws, then plot T2 and T3. The shaded T3 band spans the 10th to 90th percentiles across repeated samples.
- **Result** `NFL_separation_reliability.png` shows a **69.5%** drop in the all-route early–late gap. At 50 routes per half the middle 80% of correlations span 0.159 to 0.551. This band describes the sampling experiment. It is distinct from the final 95% bootstrap interval.

<a name="cell-62"></a>

### Cell 62 · Figure 5 on the holdout design

- **Situation** A reader needs to know when the outcome became available and why some forecasts could never be scored.
- **Task** Make the time order and receiver counts visible in one diagram.
- **Action** I put the 2023 receiver folds, 2024 forward validation, joint development fit and 2025 prediction lock in order. I use one block per forecasted receiver to show coverage and explain equal weighting in evaluation.
- **Result** `Gauntlet_temporal_validation.png` traces **56 training receivers → 37 forecasts → 23 observed outcomes**. The remaining 14 blocks have no qualifying route. The figure also distinguishes training precision from scoring weight.

<a name="cell-63"></a>

### Cell 63 · Verify the numbers and package the results

- **Situation** A figure, a CSV and a write-up can quietly drift apart after a rerun.
- **Task** Check agreement, preserve the run settings and export only the intended results.
- **Action** `publication63()` verifies unique score keys, receiver counts, all gain identities, PNG integrity and CSV round trips. It compares eight headline values with the original run at an absolute tolerance of 0.00000051. It hashes the exported content, creates a manifest, tests the ZIP and refuses to overwrite a different existing export.
- **Result** The saved run matched all eight reference values at reported precision. The analysis export held **six PNGs, four aggregate CSVs and one manifest**. The reference values are a final check and are never passed into training. An export can still be created when the reference comparison is false, so read the printed check.

### Where the outputs go

| Location inside the Cell 63 export | Contents |
| --- | --- |
| `figures/` | The six publication PNGs described above |
| `results/scores_2025.csv` | Sixteen model scores |
| `results/gains_2025.csv` | Eight incremental comparisons, including better, tied and worse counts |
| `results/bootstrap_gauntlet_2025.csv` | Eight paired comparisons with intervals for changes in MAE and rank correlation |
| `results/bootstrap_vs_zero_2025.csv` | Twelve paired comparisons against zero SOE |
| `manifest.json` | Run versions, protocol, numeric-match flag and file hashes |

The export name starts with `Gauntlet_figures_and_results_` and includes the run directory name. Individual forecasts, player outcomes, fitted estimators and raw tracking stay outside this results archive. The analysis notebook can still display player-level rows during execution. Review notebook outputs before sharing them.

## Feature dictionary

### Reading a Gauntlet run

I use positive distance in the direction of travel. If the player starts at `y₀` and finishes at `y_end`, progress is `sign(y_end − y₀) × (y − y₀)`. I search a running maximum to locate the first crossing of each yard. Then I interpolate using the actual two frames that bracket the crossing. A brief backward step cannot create a second time for the same yard.

For the next table, `t15` is the interpolated time at 15 yards, `s15` is the interpolated tracking speed there, and `x15` is the lateral coordinate. The 15–40 segment contains **26 sampled positions and 25 steps**. The 20–35 core has 16 positions and 15 steps.

| # | Feature from Cell 38 | Calculation or meaning |
| ---: | --- | --- |
| 1 | `primary_duration` | `t40 − t15` in seconds |
| 2 | `core_duration` | `t35 − t20` in seconds |
| 3 | `speed_5_10` | `5 / (t10 − t5)` in yd/s |
| 4 | `speed_10_15` | `5 / (t15 − t10)` |
| 5 | `speed_15_20` | `5 / (t20 − t15)` |
| 6 | `speed_25_35` | `10 / (t35 − t25)` |
| 7 | `speed_35_40` | `5 / (t40 − t35)` |
| 8 | `acceleration_speed_gain` | Speed over 10–15 minus speed over 5–10, in yd/s |
| 9 | `acceleration_rate` | `(s15 − s5) / (t15 − t5)` in yd/s² |
| 10 | **`primary_forward_speed`** | **Selected** · `25 / (t40 − t15)`. Forward progress per second across the full window |
| 11 | `core_forward_speed` | `15 / (t35 − t20)` |
| 12 | `primary_mean_speed` | Arithmetic mean of the interpolated tracking speeds at yards 15–40 |
| 13 | `core_mean_speed` | Same mean for 20–35 |
| 14 | `primary_peak_speed` | Largest interpolated speed in the primary section |
| 15 | `primary_min_speed` | Smallest interpolated speed in that section |
| 16 | `core_speed_std` | Standard deviation of interpolated speed on the core grid |
| 17 | `core_speed_cv` | `100 × core_speed_std / core_mean_speed` |
| 18 | `late_speed_change` | Speed over 35–40 minus speed over 25–35 |
| 19 | `late_speed_retention` | `100 × speed_35_40 / speed_25_35` |
| 20 | `lateral_rms` | Root mean square of lateral residuals from a straight line fitted to the primary path |
| 21 | `lateral_max_deviation` | Largest absolute residual from that fitted line |
| 22 | `lateral_drift` | Absolute lateral difference between the two endpoints |
| 23 | `lateral_range` | Largest lateral coordinate minus the smallest |
| 24 | `path_efficiency` | Straight distance between endpoints divided by the sum of step lengths |
| 25 | `heading_std` | Standard deviation of signed step headings in degrees |
| 26 | **`mean_abs_heading`** | **Selected** · Mean of the absolute values of all 25 step headings in degrees |

**Worked example** · If the receiver crosses yard 15 at 2.00 s and yard 40 at 4.95 s, forward speed is 25 / 2.95 = **8.47 yd/s**. A single one-yard step with 0.04 yards of side movement has a heading of about **2.29°**. An equal step in the opposite direction has heading −2.29°. The signed mean is zero, whereas mean absolute heading is 2.29°. The second measure captures both corrections.

**A perfectly straight diagonal run** can have nearly zero fitted-line residual, path efficiency near 1 and a nonzero mean absolute heading. These variables answer different geometry questions even when they correlate in the data.

## Formula sheet

### Measurement reliability

| Quantity | Calculation | How I interpret it |
| --- | --- | --- |
| Spearman ρ | Pearson correlation of average ranks, with ties sharing ranks | Do the same players tend to rank high in both runs? |
| Within-class ρ | `(31 × ρ2023 + 27 × ρ2024) / 58` for Cell 39 | Compare players within class before averaging. Other subsets use their own class sizes. |
| Concordance correlation coefficient (CCC) | `2 × cov(X,Y) / [var(X) + var(Y) + (mean(X) − mean(Y))²]` | Measures closeness to equal numerical readings. A systematic offset can lower CCC while preserving ranks. |
| Typical error | `SD(Y− run − Y+ run) / √2` | Estimates the scale of repeat measurement error if direction-specific errors have similar independent variance. |
| Relative noise | `typical error / SD of paired player means` | Compares within-player disagreement with the observed spread between player averages. Values below one help screen measures. |
| Partial rank correlation | Rank the measurements, remove the linear contribution of ranked controls from both runs, correlate the residuals | Does repeatability survive adjustment for other measured variables? |

### Why the receiver weights change

For receiver `i`, let `nᵢ` be total routes and `nᵢg` the number in game `g`. The notebook estimates within-game route variance, variation across games for the same receiver and between-receiver variance separately for each training target.

1. **Game concentration** is `cᵢ = Σg (nᵢg / nᵢ)²`. If 100 routes all come from one game, the concentration is 1. If they are split evenly across ten games, it is 0.1.
2. **Measurement variance** is `vᵢ = route variance / nᵢ + game variance × cᵢ`. Repeated routes in one game share some conditions. Spreading them over games reduces the second term.
3. **The Cell 35 shrinkage factor** is `τ² / (τ² + vᵢ)`, where `τ²` estimates between-receiver variance. The adjusted estimate is the population mean plus that fraction of the player’s deviation from it.
4. **The Cells 45 and 49 training weight** starts at `1 / (τ² + vᵢ)`. I divide every raw weight by their mean. The between-receiver term keeps an extremely precise player from dominating the fit. The observed receiver means remain the labels. For example, the 2023 T3 estimates of route, game and between-receiver variance were 3.14278, 0.050334 and 0.024897. For the player with two routes in one game, the estimated measurement variance is 3.14278 / 2 + 0.050334 = 1.621724. This large uncertainty explains the small training weight.
5. **Effective sample size** is `(Σwᵢ)² / Σ(wᵢ²)`. The final T3 estimate is 46.16 even with 56 actual rows. This summarizes weight concentration. It does not change the number of people observed.

The ridge objective is the sum of weighted squared residuals plus `10 × Σβⱼ²` for the feature coefficients. The penalty limits coefficient size. Median imputation and standardization are fitted using the training rows. The sample weights go to the ridge step. A squared-error training objective and an MAE evaluation metric can coexist because the fitting rule and the decision criterion serve different purposes.

### Reading the scorecard

| Metric | Calculation | Common mistake |
| --- | --- | --- |
| MAE | Mean absolute prediction error | Confusing a yard error per receiver with the route model’s yard error per play |
| RMSE | Square root of mean squared prediction error | Expecting it to move in the same direction as MAE. It gives larger misses more influence. |
| Bias | Mean of predicted minus observed SOE | Reversing the sign used to define the route residual |
| R² | `1 − squared error sum / squared deviation sum around the observed mean` | Assuming it must be positive. A test forecast can do worse than the test sample mean. |
| MAE gain | Reference MAE minus candidate MAE | A negative gain means **larger** errors for the candidate |
| Rank gain | Candidate ρ minus reference ρ | Higher rank agreement can coexist with worse absolute predictions |
| Zero SOE | Predict the route model’s expectation exactly, on average | Zero SOE still allows positive separation. A constant forecast has no ranking variance. |

### Which experiment used which resampling scheme?

| Cell | What changes | Count | Question |
| --- | --- | ---: | --- |
| 21–31 | Held-out receivers, with shared plays purged | 5 folds | Does the route benchmark transfer to unseen players? |
| 24–25 | The same receivers’ OUT errors across competing models | 5,000 draws | How uncertain are comparisons between route estimators? |
| 32–33 | Games assigned to random halves within class | 500 splits | Does a receiver’s average repeat across games? |
| 34 | Routes sampled without replacement within each season half | 500 draws per size | How does volume affect agreement? |
| 39–42, 59–60 | Paired receivers with replacement within class | 3,000 draws | Does a movement measurement repeat across directions? |
| 48 | Resampled training receivers, with a second analysis resampling validation receivers as well | 2,000 draws | How much do weights, coefficients and predictions vary across refits? |
| 56 | Paired holdout receivers, fixed predictions, seed 49 | 10,000 draws | How precise is the difference between these saved forecasts? |

## Interview practice

### A one-minute answer

> I wanted to see whether a receiver’s movement while catching passes tells us something we miss in a straight sprint. I reconstructed 127 Gauntlet runs and tested 26 measurements. Forward speed and average deviation from straight ahead repeated across opposite runs, even after adjusting for sprint times.
>
> The harder problem was defining what getting open means. I trained a route model to estimate expected separation, then trained a second model to predict each rookie’s average difference from that expectation. One receiver had only two routes, and leaving him out reversed an early result. That led me to weight training labels by precision.
>
> I saved forecasts for the next class before building its outcomes. Among 23 eligible receivers, adding both drill measures increased average error by about 0.01 yards. Rankings improved slightly, with wide uncertainty. I’d use the drill to direct film review and test the forecast again on a new class before changing scouting grades.

### Questions to rehearse without looking

<details>
<summary><strong>1. Why use a 15–40 yard window and the first crossing?</strong></summary>

The starting section contains substantial acceleration, and the far end contains the turn. The chosen section finishes before the earliest detected development turn at 43.17 yards. A first crossing gives each distance a single timestamp even when a player takes a backward step. Seven windows tested whether rankings depended on that choice. See Cells 37–40.

</details>

<details>
<summary><strong>2. Why leave out the most repeatable feature?</strong></summary>

Minimum speed had ρ = 0.7069, yet 92.9% of minima appeared within two yards of a boundary. It also correlated 0.9306 with forward speed within class. Forward speed had more stable receiver ranks across windows and has a direct interpretation. The exercise does not prove minimum speed would predict NFL outcomes less accurately. See Cells 39–41.

</details>

<details>
<summary><strong>3. Why use LightGBM and ridge in the same project?</strong></summary>

The route task has 11,032 rows and context interactions that boosted trees can learn. The receiver task has only 56 labeled development players and correlated predictors. A regularized linear model keeps that second fit manageable. The 11,032 route rows do not turn into 11,032 independent prospects. See Cells 21–31 and 43–49.

</details>

<details>
<summary><strong>4. Where could leakage have occurred?</strong></summary>

A receiver could appear in both route-model splits, teammates could share the same play across splits, imputation could use a later class, or 2025 results could influence predictor choices. The safeguards are grouped folds, shared-play removal, training-only preprocessing, forward labels and a saved evaluation protocol. Early Combine exploration includes later-class drill data. This is a retrospective temporal holdout. The forecast lock is an internal reproducibility check. See Cells 16, 21, 36 and 49–55.

</details>

<details>
<summary><strong>5. Why do the 58-pair and 55-pair correlations differ?</strong></summary>

The two-run reliability calculation uses everyone with a pair. Adjusting for both sprint times requires three additional exclusions. Compare adjusted and unadjusted values on the same 55 receivers. For heading the matched comparison is 0.6715 to 0.6675. Using 0.6336 as the starting point would mix a sample change with the effect of adjustment. See Cells 39, 42, 59 and 60.

</details>

<details>
<summary><strong>6. Why were 14 forecasted receivers excluded from the score?</strong></summary>

They had no eligible NFL routes. The study estimates mean separation conditional on having qualifying routes. Assigning zero would create invented observations. This selection limits generalization. Predicting who earns opportunities would require a separate outcome. See Cells 52–55.

</details>

<details>
<summary><strong>7. How can MAE get worse while rank correlation and RMSE improve?</strong></summary>

Rank correlation cares about order. Multiplying a set of predictions by a positive constant can leave the order unchanged while changing MAE. RMSE gives heavy weight to large misses. Correcting a few large misses while adding many smaller errors can improve RMSE but worsen MAE. This is a possible explanation for the pattern. The aggregate scores alone do not identify which receivers caused it. See Cell 55.

</details>

<details>
<summary><strong>8. Why not bootstrap 3,701 individual routes?</strong></summary>

The forecast produces one value per receiver, and the primary comparison weights each receiver equally. Resampling whole receivers preserves that structure and pairs all competing errors for the same person. A route-level bootstrap would give high-volume players disproportionate influence. A follow-up experiment could also resample games and then routes within games to quantify uncertainty in the labels themselves. See Cell 56.

</details>

<details>
<summary><strong>9. Is this a negative result or evidence of no effect?</strong></summary>

The observed primary change was unfavorable. The 95% gain interval includes zero and ranges from a 0.025039-yard worsening to a 0.004943-yard improvement. This fails to establish an incremental improvement. It also leaves room for a small benefit or a larger cost. An equivalence claim needs a justified practical margin and an appropriate test. See Cells 55–56.

</details>

<details>
<summary><strong>10. What would I do with one more draft class?</strong></summary>

I would define a useful minimum change in error or ranking before looking at results. I would keep the current 2025 score as the historical test, compare the frozen approach on the next class and report coverage alongside accuracy. I would separately examine throw placement, receiver opportunity and whether explicit ranking objectives can improve decisions. Any changes inspired by 2025 would need new validation.

</details>

### Limitations I would volunteer

- The holdout contains **one class and 23 scored receivers**. Shared teams, games and opponents can make some outcomes related. Receiver resampling does not capture all those dependencies.
- We observe separation at **pass release**, including untargeted routes. SOE can reflect scheme, throw timing, coverage or omitted context. It is a model-dependent outcome and says little by itself about catches, yards after catch or career value.
- The two directions often occur in a fixed attempt order. Throw placement, practice and fatigue can influence paths. A repeatable measurement may combine several effects.
- Preliminary results influenced the choice of approach. The 2024 validation estimates are exploratory. The 2025 intervals condition on fixed models, and the overlapping secondary comparisons do not provide eight independent replications.

## Troubleshooting

| Symptom | What I check first |
| --- | --- |
| `Found 0/8` or a competition access error | Read Cell 01’s mounted folders and error message. Confirm the active account has accepted the competition rules and that its data is attached. For a local run, confirm `NFL_DATA_DIR` points to one complete copy. |
| Several copies of an input | Set `DATA_DIR` to the specific folder. Mixing versions can change the cohort. |
| A cell prints only a checkmark | The default `diagnostics()` context captures long exploration logs. Set `SHOW_DIAGNOSTICS = True` and rerun the setup and relevant cells. |
| A variable such as `cv_folds`, `ref40` or `plan55` is undefined | The kernel lost state or a preceding cell did not run. Restart and run the notebook in order. The numeric suffix usually points to the defining cell. |
| LightGBM warns about unnamed features | Check the fitted preprocessor, expected column order and development reproduction in Cells 51 and 53. The saved run matched all 13 inputs and reproduced predictions. Investigate a mismatch before trusting new scores. |
| Cell 60 cannot find abbreviated correlation columns | Use the current Cell 42 fields `Speed_Within_Year` and `Angle_Within_Year`. The older `Speed_W` and `Angle_W` labels cause a key error. |
| Spearman is missing for Zero | Every prediction is identical, so the rank correlation denominator is zero. This is expected. |
| Hash mismatch during a run | Check that the forecast, protocol and outcome files come from one run directory. Preserve the original files and rerun the complete sequence in a fresh directory if necessary. |
| Cell 63 reports a numerical difference | Compare data counts, package versions, preprocessing, fixed seeds and the eight printed reference values. A valid ZIP only verifies that the files were packaged successfully. |

[Back to the project story](#project-story) · [Jump to the cell guide](#cell-guide) · [Review the formula sheet](#formula-sheet)

file:///C:/Users/Bits%20solution/Desktop/nfl/Gauntlet_study.html
<<<<<<< HEAD
#   N F L - R o o k i e - P e r f o r m a n c e - P r e d i c t i o n - N F L - B i g - D a t a - B o w l - 2 0 2 7 
 
 #   N F L - R o o k i e - P e r f o r m a n c e - P r e d i c t i o n - N F L - B i g - D a t a - B o w l - 2 0 2 7 
 
 
=======
>>>>>>> 24ab234bf7708e361cc9558146647d18a3401a67
