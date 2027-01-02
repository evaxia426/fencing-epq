# Can computer vision be used to analyse fencing matches?

This project takes a video of an épée match and measures how each fencer moved in the two seconds before every touch. It finds the touches from the scoring lights or the sound of the scoring machine, tracks the fencers' hands, front feet and torsos, removes the movement of the camera, and works out speed, acceleration, the distance between the fencers and who moved first.

I'm a fencer, and this project grew out of my Extended Project Qualification (EPQ). The notebook I submitted is in [`original/`](original/).

![Hand speed, foot speed and distance before one touch](docs/touch_05.png)

*Touch 5: both fencers' speeds and the distance between them. A gap in a line means the body part wasn't measured there.*

## Use it on your own video

You need Python 3.10 or newer. Set it up once:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### On the website

```bash
python -m fencing_analysis web
```

This opens the website in your browser. Add a video, wait for the analysis, and go through the touches one by one. Each touch has a half-speed clip that moves together with the graphs.

![The website showing a World Cup semi-final](docs/website.png)

- **Correct touches** lets you remove, add or retime touches and say who scored. Only new touches are tracked again, so updating the results is quick.
- If the program can't find any touches, the website asks you to mark them while you watch.
- **Download results** gives you every table, graph and clip in one zip file.
- The Bern match below is included as an example.

The website runs on your own computer and can't be opened from any other. Videos and results are kept in `web_data/` until you delete them on the website. The first analysis downloads a small pose model.

### In the terminal

```bash
python -m fencing_analysis analyse my_match.mp4
```

The results go in `results/my_match/`: a list of the touches, tables of measurements, a graph for every touch, and up to three graphs of the whole match. Add `--clips` to also save a half-speed video of each touch with the tracked body parts drawn on it.

**Check the list of touches.** It's saved as `touches.csv`. If something is missing or wrong, or the scorer is unknown, correct the file and run it again:

```bash
python -m fencing_analysis analyse my_match.mp4 --touches results/my_match/touches.csv
```

### In VS Code

Open this folder in VS Code and install the Python extension it recommends. Press **Cmd + Shift + P** (**Ctrl + Shift + P** on Windows), choose **Python: Select Interpreter**, and pick the one in `.venv`. Then open **Run and Debug** on the left, choose one of these at the top, and press the green arrow:

- **Open the website** starts the website.
- **Analyse a video** asks you to choose a video, then runs the whole analysis and saves clips.
- **Analyse again with corrected touches** does the same, but uses the `touches.csv` you corrected.

In a terminal, leaving out the video path also opens the window. If a run changes `touches.csv`, the earlier list is kept as `touches_previous.csv`.

### Controlling the touches

| Option | When to use it |
|---|---|
| `--at "0:36 left, 1:02 right, 1:40"` | The program can't find the touches, so you type them in |
| `--ignore 14:15` | A light came on but the referee didn't award a touch |
| `--light-delay 0.2` | The on-screen lights come on later than the lamp by the piste. Pause the video to compare them. |
| `--tone 4500` | The program listened to the scoring machine of another piste |

### What you get

| File | What it shows |
|---|---|
| `touch_01.png`, `touch_02.png`, ... | Both fencers' hand and foot speed, the distance between them, and when each main action started |
| `match_speeds.png` | Both fencers' mean speeds in every touch, and who scored |
| `match_comparison.png` | How often the fencer who was ahead on each measure scored, with the range that chance allows |
| `match_average.png` | The usual speed of the scorer and the opponent over the two seconds before a touch |
| `summary.csv` | One row per touch with every measure below |
| `measurements.csv` | Position and speed in every frame |

The last two graphs need to know who scored. If the scorer is `unknown`, write `left`, `right` or `both` in `touches.csv` and run it again with `--touches`.

| Measure | Meaning |
|---|---|
| Speed | In body heights per second. For someone who is 1.80 m tall, 1 is about 1.8 m/s. |
| `distance_1s_before`, `distance_at_touch`, `distance_closed` | Distance between the torsos, in body heights |
| `peak_closing_speed` | The fastest the distance shrank in the last second |
| `moved_first` | Whose main action began first. That's the fastest forward burst of the hand or front foot in the last second, if it gets above 1.5 body heights per second. A fencer who attacked alone counts as first. Differences under 0.08 s count as together. |
| `head_start` | Seconds between the two starts, if both fencers made one |

### Which videos work

| Video | Finding touches | Tracking fencers |
|---|---|---|
| Broadcast with lights in the on-screen graphics | Automatic, with the scorer | Works |
| Filmed from the side, buzzer can be heard | Automatic, but some may be missed. The scorer is only known if a large lamp or scoreboard is in view. | Works |
| No lights in the graphics and no buzzer | Type in the times | Works |
| Filmed from the end of the piste, or with fencers often out of view | As above | Not suitable, because the measurements assume a side view |

I tested it on these videos:

| Video | How it found touches | Touches | Whole analysis |
|---|---|---|---|
| World Cup semi-final (17 min, 1080p) | On-screen lights | All 23, with the right scorers, plus one light that wasn't awarded | 6 min |
| British Youth final (13 min, 720p), several pistes in use | Buzzer and scoreboard lamps | 14 of about 19, one of them with the wrong scorer, plus 1 false one | 3 min |
| [Foil final](https://archive.org/details/PATV_Sports_-_Autumn_Unclassified_Fencing_Tournament) filmed for local TV (17 min, 720p), with changing camera angles | Buzzer | 26 of the 28 points, scorers unknown, plus 30 other times the box buzzed | 4.5 min |
| Three club videos filmed on a phone | Buzzer | 30 found, scorers unknown. I checked some of them against the video, not all. | 1 to 2.5 min each |

The times are from a 4-core computer without a graphics card.

## Results on one match

I looked at the first video in detail. It's a men's épée semi-final from the 2024 World Cup in Bern, which finished 14–15.

- **Touches:** it found 23 scoring touches: 8 for the left fencer, 9 for the right and 6 doubles. That adds up to the real 14–15 score. One more light, which the referee didn't award, was left out with `--ignore 14:15`.
- **Timing:** the on-screen lights in this broadcast come on about 0.2 s after the lamp by the piste, so I used `--light-delay 0.2`. In the 10 touches I checked after that, the lamp came on within about 0.1 s of where the analysis puts the touch.
- **Tracking:** hand and foot speed were measured in about 95% of frames. In 27 random frames checked by eye, body parts were clearly marked in the wrong place in 3, all while a fencer was running past or falling.
- **Body height:** it came out between 376 and 425 pixels for both fencers in every touch, so the scale is steady.
- **Who moved first:** I compared this with still frames for 20 touches, and disagreed with it on 2. The exact start time is rougher, and can be a few tenths of a second out.

I then asked whether the fencer who was ahead on each measure was the one who scored. Doubles are left out, and so are touches where either fencer was measured in less than half of the frames.

![How often the fencer who was ahead on each measure scored](docs/match_comparison.png)

**There's no clear evidence here that the faster fencer, or the one who moves first, scores more.** One match is too small a sample to say much about fencing in general. With eight comparisons, one of them could also look important just by luck.

The fencers were usually about 1.7 body heights apart one second before the touch, and about 1.1 apart when the light came on. In the last 0.3 seconds, the opponent's front foot was usually faster than the scorer's. That could be because the scorer often hit an attacking opponent, but it needs more matches to test.

## How it works

1. **Find touches.** The program looks for a red and a green patch that switch on and off cleanly in a fixed place, which is how lights in broadcast graphics behave. A light only counts if the match clock was running. If there are no such lights, it listens for the steady note of the scoring machine, and checks whether a scoring lamp lit up at the same moment.
2. **Find the fencers.** A general pose model finds the joints of everyone in the picture in the two seconds before each touch. The two fencers are chosen by their size and white clothing. Each fencer's weapon hand and front foot are the ones nearer to the opponent.
3. **Follow the camera.** Background points are matched between frames, ignoring the fencers and any fixed graphics, to estimate how the camera moved. That movement is then removed.
4. **Track each body part.** The program picks the smoothest path through the detections and skips unlikely ones.
5. **Set the scale.** Each fencer's height in the picture is worked out from the lengths of the torso and the longer leg, which don't change when they crouch. All speeds and distances are divided by it, so a fencer who is closer to the camera doesn't look faster.
6. **Measure.** Speed is the slope of a line fitted to about 0.18 s of movement. If fewer than two thirds of those frames have a detection, the speed is left blank.

### The model I trained

For the EPQ, I trained a YOLOv8 model to find hands, legs and torsos. It scored 0.98 mAP50 and 0.69 mAP50-95 on its validation images, but it misses many hands and torsos in footage that looks different, such as club videos. That's why the pose model is the default. To use my model, add `--detector trained`.

On the Bern match, both models lead to the same conclusion. The pose model measures hands in about 95% of frames, and mine in about 86%.

### Speed

The program reads forwards through the video on all processor cores, and keeps the frames in memory instead of saving them as images. On a 4-core computer without a graphics card, the 17-minute Bern match in 1080p takes about 6 minutes: 1 min 41 s to find the touches, and 4 minutes to track the fencers and make every measurement. A computer with a graphics chip should be faster.

## Work on the code

```bash
pytest
python -m fencing_analysis measure results/bern_2024
```

The second command redoes the measurements and graphs for the Bern match from the saved detections. The video itself isn't included because it's broadcast footage.

## Limitations

- The body-height scale uses average human proportions, and it doesn't know a fencer's real height. Two fencers of different heights moving equally fast get slightly different speeds.
- The side view flattens movement towards or away from the camera.
- In a noisy hall with several pistes, the buzzer method can miss touches or pick up another piste. Its touch times can also be a few hundredths of a second out.
- It's mostly been tested on épée. In foil and sabre, a light doesn't always mean a point, so remove the touches that weren't awarded before comparing the fencers. I haven't tested sabre.
- If the video switches to another camera angle just before a touch, only the part after the switch is measured.
- Tracking is least reliable when the fencers are very close together or leave the picture.
- "Moving forward" describes the shift of the midpoint between the fencers. It isn't a referee's judgement of who attacked.

## Credits and licence

- The original speed analysis was adapted from Ben Kohn's [Fencing_Tracking_Example](https://github.com/BenKohn2004/Fencing_Tracking_Example) (GPL-3.0), changed from sabre to épée.
- Detection uses [Ultralytics](https://docs.ultralytics.com/) and its YOLO11 pose model (AGPL-3.0). My model file was trained with it and carries the same licence.
- My model was trained on a public fencing dataset from [Roboflow Universe](https://universe.roboflow.com/).
- The match footage came from the [Fencing Vision](https://www.youtube.com/c/FencingVision) YouTube channel and isn't redistributed here.

The code is released under the [GNU General Public License v3.0](LICENSE).
