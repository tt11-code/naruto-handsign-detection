# Naruto hand sign detector

Recognises the 12 Naruto hand signs from a webcam and names them on screen. Make a jutsu's signs in order and its effect plays over the video.

| Jutsu | Signs | Effect |
|---|---|---|
| Great Fireball | Snake, Ram, Monkey, Boar, Horse, Tiger | Fire from your mouth |
| Chidori | Ox, Hare, Monkey | Lightning around your hand |
| Summoning | Boar, Dog, Bird, Monkey, Ram | Smoke burst |

## Run

Setup, once (Python 3.12):

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt

Then:

    .venv\Scripts\python main.py

If the wrong camera opens (OBS adds a virtual one), try `main.py 1` or `main.py 2`. A video file path works too.

Keys: `H` shows the jutsu list, `Q` quits.

## Making signs

Hold each sign for about 0.3 seconds, and start the next within 3 seconds. A wrong sign resets the sequence. Sit back so your hands don't fill the picture, and face a window or bright light: Ox and Tiger fail in dim rooms. The timings are at the top of `jutsu.py`.

## Adding a jutsu

Add an entry to `jutsu.json`. The effect can be `fire`, `lightning` or `smoke`.

## Tests

    .venv\Scripts\python -m unittest

## Credits

- Sign model: [NARUTO-HandSignDetection](https://github.com/Kazuhito00/NARUTO-HandSignDetection) by KazuhitoTakahashi, MIT license (in `models/`)
- Face and hand tracking models: Google MediaPipe
