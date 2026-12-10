# MKWorld Tracker

For continuing development on another computer or in a new coding session,
see [AGENTS.md](AGENTS.md) for current scope, code locations, portable setup,
test commands, external assets and recording spot checks.

A desktop app that watches your Switch capture card and automatically logs Mario Kart World matches (settings, tracks, players, race placements, and final standings) using a mix of computer vision, OCR, and the Gemini API.

This is intended to be used to track war and mogi data over a long period of time.

## Demo

**Match start detection**

https://github.com/user-attachments/assets/1bab91df-a4b8-4238-9d11-cdeda0bbe834

**Track selection**

https://github.com/user-attachments/assets/89d95382-ad98-4ff3-8d38-a708a3c63ebd

**Race results**

https://github.com/user-attachments/assets/c462f28f-29c9-477e-9c7b-23d69a2da6dd

**Team match scoring**

Per-race team scores and race winner are calculated automatically from the detected placements.

![Team match result example](assets/images/warresultexample.png)

**Match end**

https://github.com/user-attachments/assets/d7ac429f-694b-42a3-90be-5c84c20f4a71

**Results table**

When a match ends, a result table is generated automatically from the final standings. The table is viewable in the Match History tab and can be copied to the clipboard or edited in place.

![Generated results table example](assets/images/resultstable.png)

**Editing the results table**

If any names or scores were misread, the table can be edited directly from the Match History tab via the **Edit Table** button. The dialog a similar format to Lorenzi's table editor (team tag followed by `<name> <score>` rows, blank lines between teams); saving re-derives placements, regenerates the PNG, and updates the stored match record.

![Editing the results table](assets/images/edittable.png)

**Menu navigation**

https://github.com/user-attachments/assets/44d16668-a95c-4bb5-8190-1f4e8add526e

**Discord webhook notifications**

Live match updates can be sent to a Discord channel automatically via a Discord webhook. Once a webhook URL is configured, the app posts an embed at each key moment of a match — no manual interaction required.

Match start — posts the detected match settings along with a snapshot of the rules screen:

![Match start webhook embed](assets/images/webhook_matchstart.png)

Race results — Team matches post the cumulative scores, the match leader or tie, and the number of races scored. Each update includes that race's result and placements below the match standings. Pending or unverified races are called out in the update.

In two-team matches with recognized team colors, the embed also shows the
cumulative point difference and a chronological race history. The history
uses the Red team's display tag as its reference throughout the match and
shows the point swing, Red's finishing positions, and course for each race.

In Live View’s **Player Placements**, **Edit Team Tags** lets you set a
display tag for each game color. Saved tags and player name edits appear in
future race updates and on the final results table when the team or player
can be identified.

Match end — posts the final standings with the generated results table attached as an image:

![Match end webhook embed](assets/images/webhook_table.png)

Each notification is individually configurable from the **Settings** tab. Paste your webhook URL, hit **Send Test** to confirm it's reachable, then toggle the checkboxes under **Webhook Events** to pick which moments get posted (match start, per-race results, match end).

![Discord webhook settings](assets/images/webhook_settings.png)

## Features

- **Live game state detection**: This program will automatically detect when a match starts and track all information about the race, track selection, placements, etc. No manual interaction from you is needed.
- **Match settings recognition**: Auto-reads and adapts to the number of teams and race count and gives specialized info based on that.
- **Track detection**: Automatically recognizes each of the tracks being played.

The course catalog includes all 48 courses through game version 1.9.0: the
original 30, ten SNES courses from 1.8.0, and eight numbered variants from
1.9.0. Live detection, video analysis, and the match-history course picker share
this catalog. Course numbers are preserved during OCR matching. Added courses
display their names without artwork until dedicated icons are available.
- **Per-race placements**: Records the full finishing order after every race. This accounts for different team modes.
- **Final match standings**: Captures the final scores and standings at the end of every match automatically.
- **Persistent match history**: Every match you play is saved automatically and viewable later in a Match History tab, with a per-race breakdown.
- **Live match view**: Watch your in-progress match update live in the history tab as each race finishes.
- **Gemini integration (optional)**: A free Gemini API key can be used to drastically improve the detected names throughout the program.
- **Platform support**: Windows has been tested. Launch instructions are included for macOS and Linux; capture and OCR setup still need verification on those platforms.

Live View captures race results automatically. For a scrolling 24-player board,
it keeps the early frames and waits through brief gaps in the display before
finalizing the race. On colored team boards, the model can start reading while
capture continues and during the wait for the board to close. The race webhook
still uses the same frame selection and corroboration. A later incomplete read
keeps the saved placements.

In Match History, **Recorded team points** adds the points from races with
corroborated finishing positions and team colors. Earlier points stay with the
same team when a bot fills in or a player rejoins. The race count beside the
total shows how much of the match is covered. **Score review needed** flags
incomplete reads or uncertain roster changes. In the race detail, hover over a
placement to see the original OCR reading and the number of supporting frames.
The captured final standings remain available as shown by the game.
After a complete 12-player two-team match, repeated name reads can correct an
uncertain spelling in the saved race results when the team colors and all
final player scores agree. The original OCR reading stays in the race detail.

When a complete 12-player set contains one verified 11-player race, the
results table uses the normal 12-player awards for the 11 finishers and gives
the identified missing player 1 point. Live View posts this adjustment as
soon as it verifies the 11-player award pattern and identifies the missing
player from the prior team roster. The final table checks this against the
game’s final player scores and retains points the returning player earned
before disconnecting.

## Prerequisites

### Capture card

The app reads frames from a USB capture card via the platform's native video backend (DirectShow on Windows, AVFoundation on macOS, V4L2 on Linux) and lets you pick the device from the source dropdown in the toolbar. Any card that can deliver a **1920x1080** feed from your Switch will work — the detection ROIs and OCR thresholds are tuned against that resolution.

Startup and **Refresh** list device names without starting video streams.
Choose a source explicitly to start capture; the first camera is not opened
automatically. Refresh keeps an already selected device when it is still listed.

### Local OCR checkpoints

On first launch, the app downloads both [trained local OCR checkpoints](#trained-local-ocr)
from GitHub in the background. The status bar briefly shows **Downloading local
OCR checkpoints…**. Open **Settings → Local OCR** to see whether the download
is in progress, the checkpoints are installed, or the runtime needs setup.

You can play, pause, and seek in recordings while the download runs. Video
Review's built-in HUD readings are available during the download. If the
PaddleOCR runtime is configured, Video Review waits for the download before
starting automatic analysis.

If the download fails, choose **Retry OCR Download** under **Settings → Local OCR**.
Later launches reuse the installed bundle offline and download it again if a
model file is missing. Set up the [separate PaddleOCR runtime](#trained-local-ocr)
to read room rules, course names, player names, placements, and scores.

### Gemini API key (optional but strongly recommended)

The app uses local OCR and, when configured, Gemini to detect game state.
The trained checkpoints read game text locally. Live race rank uses
the dark checkpoint with local HUD-shape corroboration; Gemini handles frames
without a reliable local rank when an API key is configured. Race results use trained
readers first for 12-player two-team and 24-player team or no-team rooms with a full
roster; complete, roster-checked final cards do likewise. The 24-player
final-card model runs in the background for no-team and two-, three-, or
four-team rooms. Incomplete or unsupported reads use Gemini.

The Gemini models we use are **free** on Google AI Studio's free tier. Grab a key from [Google AI Studio](https://aistudio.google.com/app/apikey) and paste it into the **Settings** tab in the app; it'll be persisted to a local `.env` file. With the local checkpoints configured, tracking can run without an API key.

Suggested models (configurable from the Settings tab):

- `gemma-4-31b-it` _(default)_ — newer, larger Gemma; better at recovering noisy or partially obscured frames at the cost of a bit more latency.
- `gemma-3-27b-it` — open-weights Gemma 3; a solid lighter-weight baseline that's accurate enough across all three tasks.
- `gemini-3.1-flash-lite-preview` — the best of the three when you can get it, but free-tier capacity is often exhausted during peak hours and requests will fail with a quota error until demand dies down. Worth trying first; fall back to one of the Gemma models if you start seeing rate-limit errors.

## Running

Live View and Video Review each have their own **Worldwides**, **Time Trial**,
and **Custom Room** mode selector. Both default to **Custom Room**, which uses the
existing match tracker. **Worldwides and Time Trial are planned features and
are not implemented.** Their selector options are placeholders; video can be
viewed, but neither mode has a tracking or analysis pipeline. The mode is
locked during an active custom-room match; use Reset State to end that session
before switching modes.

This modified version has been tested on Windows. macOS and Linux capture-card
access and OCR setup still need platform verification.

Dependencies are managed with [uv](https://docs.astral.sh/uv/). Install Python
3.10 or newer and uv as described above. From the repository root,
install the application environment once on each computer:

```sh
uv sync --locked
```

### Launching on Windows

Double-click **Start-Tracker.cmd** to open the app. The launcher uses
`.venv-app` when its Python is installed, otherwise `.venv`, and sets the
working directory to the project folder. The app opens without a persistent
console window. If neither environment exists, the launcher displays the setup
command above. `.venv-app` is optional; `uv sync --locked` creates `.venv`.

You can also run the launcher from PowerShell, with an optional recording:

```powershell
.\Start-Tracker.cmd
.\Start-Tracker.cmd "C:\Videos\gameplay.mp4"
```

For terminal output when troubleshooting, run `uv run mktracker` from the
repository root.

### Launching on macOS and Linux

Open a terminal in the repository root and run:

```sh
uv run mktracker
```

To open a recording directly, pass its absolute path, for example:

```sh
uv run mktracker "/path/to/gameplay.mp4"
```

### Recorded-video review

All screen readers share game-image alignment for dark capture borders and
offsets, including live tracking, video analysis and saved screenshot rereads.
Position, coin/lap and item readers also locate their visible HUD shapes rather
than requiring a crop offset for each recording. Hidden or ambiguous displays
remain unknown. Older video-analysis caches are regenerated on next open;
their existing files and saved match history are preserved.

In **Custom Room**, **Race position** above the video reads the current frame's
HUD locally during playback and after seeking, including while paused. A dash
means the HUD is hidden or the shape is uncertain; the previous position is
not carried into menus or other frames. Faded indicators are checked with
additional low-saturation and brightness masks, with stricter shape agreement
to distinguish the numeral from its translucent outline and background. This
also works when seeking directly into a fade, without an earlier solid reading.
Fully invisible, heavily obscured or ambiguous indicators can still show a dash.
The reader searches a broad lower-right area for aligned numeral/suffix shapes;
it does not require the baseline or right edge from the recording with black
bars. Limited aspect tolerance handles padding followed by capture resizing.
Regression tests include original capture-card frames, side/top/bottom and
asymmetric padding at several resolutions. Some gradient fills remain uncertain.
No API key or full-video rescan is
needed. This reader supports **1st–24th in the single-player, full-screen
layout**. Templates for 13th–24th come from the 24-player neutral HUD in
`GxDrSh-Ee20`; tests include held-out frames from that recording. Some
gradient-filled and heavily faded indicators still show a dash. Split-screen
and other HUD layouts need additional reference footage.
It is connected only to Video Review, not live tracking, and does not yet save
a position history to the timeline.
Video Review previews 60 fps sources at up to 30 displayed frames per second
while following the source clock, so HUD matching does not slow playback.
Playback reads HUDs in bounded background jobs and displays each frame with
its own readings. Late results cannot overwrite a newer frame, a seek or a
mode change. Paused seeks read the selected frame directly.
The review timeline and names sit beside the video to preserve preview height;
**Hide details** expands the video area when reviewing a frame closely.

**Coins** reads the current frame's two-digit counter locally in Custom Room
Video Review. It finds the coin icon in the lower-left region and uses its
location and size to crop the digits, accommodating capture padding instead
of assuming the recording's black bars. Tests cover direct capture-card frames,
colored/neutral panels, yellow digits at 20, and added side/top/bottom padding.
It reads 0–20, including zero and pickup digit animations. A dash
means the icon is missing or the digits are uncertain. It updates on
playback and direct paused seeks without keeping a previous count. Templates
are bundled; no API key, game font, OCR process or rescan is needed. Other HUD
layouts, extreme padding/cropping and heavily faded counters may remain unknown. The current
count is not saved as a time series or connected to Live View.

**Lap / checkpoint** reads the flag-panel fraction beside the coin counter in
Custom Room Video Review. Held-out frames cover 1/3–3/3 laps and 4-, 5-,
and 6-section checkpoint courses, including blue, red, and neutral HUD panels.
The current frame is read during playback and direct paused seeks; a hidden or
uncertain panel shows a dash. The reader uses the coin icon to anchor the
neighboring flag panel, so it supports the same capture padding and resizing
without a recording-specific crop. The current-frame label remains independent
of playback history; video analysis saves repeated lap readings as timeline
markers. This does not affect Live View. Other HUD layouts and frames without
the coin anchor can remain unknown.

**Items** reads the large current-item slot and smaller reserve slot in
single-player Custom Room Video Review. The label updates from the displayed
frame during playback and direct seeks. A dash means the icon is hidden or
uncertain; **Empty** means a vacant slot is visible. **Spinning** marks an
unresolved item roulette, so passing icons are not reported as the item
received. Video analysis saves roulette intervals and intervals where an item
is repeatedly visible in the main or reserve slot. Item entries are currently
hidden from the review timeline to keep it focused on races, laps, hits and
finishes. The timeline does not infer whether an item was used. The reader
covers the 31 numbered item-icon appearances and Dash Food illustrations in
the current HUD artwork, including two-item states.
It uses local image comparison and motion changes, without a model or API.
Hidden, heavily obscured, or unfamiliar HUD layouts may show a dash. See the
[item icon inventory](docs/item-asset-inventory.md) and
[retained-footage audit](docs/item-loss-validation.md).

**Hit events** are found during Custom Room video analysis using confirmed
two- or three-coin drops (or a drop to zero from one coin). A nearly pure-black
full frame anchors a **Fall off track** when stable coin counts show a loss
across the rescue. A separate confirmed loss before that screen remains an
**Player hit**, including a lava contact or shell hit followed by a fall.
The review timeline groups confirmed HUD laps and hits under each race, without
coin counts in its rows. Entries can be clicked to seek; Fall off track opens
half a second before the marker for context. Hits briefly appear above the
video during playback. Completed older timelines get a cue-only scan when reopened;
their race results are preserved. This rule uses no visual reaction model or
API. Coin loss alone does not prove which item caused it. Zero-coin hits and
events with unreadable counters can be missed. The four-recording cue audit
and its limits are documented in [coin-loss and fall validation](docs/hit-coin-fall-validation.md).

Open the **Video Review** tab, choose **Custom Room**, then **Open Video…** and select an MP4 (or another
OpenCV-supported video). Analysis starts locally in the background. The video
opens paused; use **Play/Pause**, the 3-second back/forward buttons, and the
seek bar to review it while analysis continues. Playback currently shows video
only, without audio. No Gemini key is
required, and video analysis does not send webhooks.

Open **Recording Library…** in **Video Review** and choose **Add Folder…**
to save one or more recording locations. The library remembers those folders
between app launches and looks through their subfolders. Use **Refresh** to
find newly added files, or double-click a recording to open it.
Select recordings and choose **Analyze Selected** to process them one at a
time. The batch reuses saved analysis and shows each recording's race-results
coverage. The **Share status** column checks whether result boards, team
assignments, and player identities have enough evidence to share the table.
Select a recording for its race-by-race checks and double-click a race to
open its footage. The library checks detected race counts and point totals
against the rules and game score panels when visible. When the room size
and race count can be established, **View Table** keeps all race points,
including points earned by players absent from the game's final card.
**Show score differences** compares the recorded race boards
with verified game scores. Analysis retries flagged result windows
automatically and checks suspiciously long intervals when the rules or game
scores imply missing races.
**Retry Gaps** revisits unresolved windows, including ones already tried.
Saved corrections and corroborated result rows are preserved. **Stop Batch**
cancels the remaining work. **Remove Folder** removes the location from the library.

**Live View** contains capture-device controls, live match settings, and live
tracking. **Video Review** contains the file player, analysis controls, and saved
race timeline. Opening a recording never resets live match tracking, and changing
capture devices never clears the video timeline. Switching away from Video Review
pauses recorded playback; return and press Play to continue. A video passed on
the command line opens directly in Video Review.

Open **Player Placements** from either view to see each player’s results across
the races tracked so far. Select a player and choose **Edit Name** to correct the
displayed name. Later results with the same observed name or corrected spelling
join that player’s row. A close spelling can also join an established row when
the course preview or repeated scoreboard reads support the match. **≈** marks
these inferred matches. Hover over the placement to see the original reading.
If two separate rows represent the same player, edit one
to the other’s name and confirm the combination. Players seen together stay on
separate rows. Corrections are saved with the live match or recording and survive
refreshing the OCR results. **DC?** indicates a possible disconnect or departure
inferred from a full results board. A dash indicates an unavailable placement.
**Total points** adds the player's points from verified results. In Live View
the open window updates as results are saved, using the same points as the
Discord race updates. If an 11-player board confirms a disconnect in a
12-player match, **12 (DC)** marks the one-point award. The game’s final team
score appears separately from the recorded race totals.

Corrected names also appear in the live match's results table in **Match History**.
In **Video Review**, select **View Table** for standings sorted by **Total
Points**. Video Review checks the recorded results for two-, three-, or
four-team rules and uses the game’s team colours to group the players and
add up each team’s points. Teams show a clan tag when the player names
support one and use the team colour as the label otherwise. Supported tags
appear beside the team total and are omitted from the matching player rows.
The shareable table accounts for 984 points in a standard 12-player, 12-race
set or 1,728 points in a 24-player, 12-race set. When the recording confirms
a different race count, the budget follows that count. The game’s final
score appears separately. When repeated cumulative scores and the recorded
race awards agree, the table can recover missing points while showing how
many complete race boards were actually available. Copied tables show the
race count, the date when present in the recording's filename, and a
MKWorld Tracker credit. Unresolved gaps are marked **Provisional**.
If no team format can be confirmed, it shows individual
standings. Use **Copy Table** to copy the image.

The timeline groups confirmed laps, hits, the finish, and roster changes beneath
each detected race. Click a roster change to jump to its scoreboard and see
the evidence for a CPU takeover, substitute, or rejoin. A likely event uses
corroborated names, team color, and cumulative points. Changes with weaker
evidence are marked possible. Open **Player Placements** to see original
race results and any saved name corrections.
Click an entry once to pause and jump to that moment; fall markers open
half a second early. Course preview timestamps
mark the map/player-list screen, not the starting gun. Boundaries are sampled
every half second. Player-name OCR is a draft and may be incomplete or wrong;
selecting a race shows its detected results beside the timeline.
During playback, the selected timeline entry and race results follow the video.
Clicking or scrolling either list temporarily suspends automatic following.
Short clips containing only a race result screen appear as **Result clip** entries
even when the finish banner and course preview are outside the file. **Refresh
Names** works on these clips too.
Name OCR is tuned for a 1920×1080 source. Video Review shows a resolution
notice for smaller recordings because upscaling a 720p copy cannot restore
the fine lettering lost during capture or compression.

Selecting a timeline entry also shows that race's detected names in the results
panel. **Refresh Names** re-reads just the saved race result windows and updates
that panel, with progress counted by race. It keeps your race timestamps and
playback position. The local team-results reader isolates name and placement
columns, samples the scrolling table up to four times per second, and combines
repeated readings. The trained model reads each located row. Decorative clan symbols
and occasional similar letters can still be misread; names remain OCR drafts.
After a complete scan or **Refresh Names**, names repeated across several
course previews can resolve clear spelling errors in result rows. The original
OCR reading remains available in the result tooltip, and uncertain matches
stay marked for review.

Result comparison samples roughly four frames per second while the table is
visible. It gives clearer reads more weight, compares close spelling variants,
and counts an identical image only once. Several standings frames must agree
before result collection ends. Readings with insufficient or conflicting
evidence show **[review]**; hover over a name for its frame count and agreement.
Agreement describes consistency between OCR readings, not a probability that
the spelling is correct. Similar names actually seen together remain separate.

The reader also samples the course-preview player list across multiple frames.
That roster supports close spelling decisions and highlights result names that
do not clearly match a preview player. Preview OCR is checked rather than
treated as ground truth: ambiguous or missing matches stay marked for review,
and a roster name is never invented in a finishing row. Hover over the results
panel title to inspect the preview roster, or over a result name to see its
preview match.

### Game-font names and symbols

In **Settings → Game font**, select your local game TTF/OTF file. The optional
font recognizer builds templates from every visible character in its Unicode
map, including accented letters, Greek, Cyrillic, kana and private-use icons.
It compares multiple render sizes and component groups to recover unfamiliar
tags in course previews and team results. Strong shape matches can correct
OCR; ambiguous differences retain the original spelling and request review.
Visually equivalent characters (such as Latin/Greek capital A) share an
identity while retaining the OCR spelling. Distinct accents and symbols stay
separate. The results panel uses the supplied font to display custom icons.
Use **Refresh Names** to update previously saved readings.

Run `python scripts/audit_font_coverage.py --output analysis/font-audit --sizes 64,44,32`
to test every visible glyph in an unfamiliar tag. The supplied font has 748
visible glyphs: the current synthetic audit matches all at 64px and 44px, and
746 at 32px; the two small-size errors are rejected as ambiguous. This checks
rendered glyphs, not every possible compression, camera angle or background.

The font stays at the selected local path; its path is stored in the ignored
`.env` file as `GAME_FONT_PATH`. **Clear** disables font verification. Font
integration tests use that setting (or the environment variable of the same
name) and skip when no local reference font is available.

### Trained local OCR

The trained PaddleOCR recognizer reads names and ranks on dark race-result
screens during initial video analysis and **Refresh Names**. A separate colored
checkpoint handles colored result screens and preview rosters. The colored model's
reads are checked against visible tag symbols and word spacing across the
board; ambiguous raised symbols remain marked for review. Result sampling
continues through the overall-standings transition: twelve visible rows can
also be the top page of a 24-player room.
Video Review also stops reading a 12-player course-preview roster once two
frames establish all 12 names, reducing repeated model work during full scans.
The configured checkpoints also read course selections, room settings, live
player lists, and final-standings names and scores. Yellow and green match
standings use the colored checkpoint when available.
Room rules detection locates the white settings card before cropping its values
and confirmation banner. When bright scenery merges with the card rim, the
detector aligns to the white panel containing the settings rows. Tests cover
four confirmed 12-race cards, a card after the banner disappears, and variants
with resizing, padding, and compression.
Video Review can also start a race from the trained model's read of the
countdown course card when the recording cuts away before the map preview.
The card must match a known course; its timestamp is treated as a sampled
race boundary. A real three-team
24-player race screen uses dark result bars, which the dark-model path detects
with its wider score column and row spacing. A separate four-team per-race
screen uses all four colored bars; its shifted grid now reaches the optional
colored model. The configured game font can check a few ambiguous `0/O` and
`1/I` result glyphs; short-name and dotted-initial corrections are marked
for review. Names remain drafts across recording conditions.
The app installs both checkpoints, their YAML configs, and the character
dictionary from the latest compatible stable OCR release. The first bundle is
about 41 MiB. On Windows it is stored under
`%LOCALAPPDATA%\MKWorld Tracker\ocr`. The same files are available from the
[public OCR release](https://github.com/n4t3m/mkworld-tracker/releases/tag/ocr-v1.0.0).

Install PaddlePaddle in a separate Python environment and install the
requirements for the [PaddleOCR source checkout](https://github.com/PaddlePaddle/PaddleOCR/tree/dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf)
in that environment. Python 3.12 and PaddlePaddle 3.3.1 are a tested reference.
In the ignored `.env` or your environment, set `NAME_OCR_PYTHON` to that Python
executable and `NAME_OCR_PADDLEOCR` to the PaddleOCR source directory. Restart
the tracker after changing the runtime paths.

For a manual install, set the config and checkpoint overrides for each model
as shown in `.env.example`. A complete pair of overrides takes precedence for
that model. Keep the public bundle's YAMLs and dictionary in the same directory.
The app keeps one worker loaded per configured checkpoint while reading result
frames.
On supported SVTR_LCNet checkpoints, the worker caches an optimized CPU
inference graph using the same weights and input preprocessing. The cache is
rebuilt when the checkpoint, model source, runtime version or configuration
changes; unsupported graphs and inference failures use the dynamic reader.
The first read still includes model startup. Live capture and tracking run on
background workers so OCR does not block the interface. While tracking is busy,
new frames replace old capture frames rather than building a delayed queue.
If a checkpoint is unavailable, the fields that need it can remain unread.
Live rank checks the trained dark model
against the visible HUD shape, using the local shape read when the model misses
and Gemini when no reliable local HUD rank is present. Across the two local
VODs, the local route read all 24 finish frames at the capture timing; the 11
24-player ranks with independent result-screen labels agreed. 12-player two-team and 24-player
team or no-team race boards can use the local model first with complete roster
evidence. Dark 24-player team boards use the dark checkpoint for the visible
text. Complete 12-player two-team final cards also use
the local model. Live View can retry distinct final-card frames in the
background for up to ten seconds after the first snapshot. The final card
must contain every player row and agree with the displayed team totals.
For a 12-player two-team card with a missing or inconsistent name, Live View
can use the race results, team colors, and saved player names to verify who
earned each score. If more than one assignment fits, it withholds the final post.
No-team final cards use the dark model when every name agrees with a complete
prior race roster. The
Match History table-regeneration action also tries a roster-checked local model
read from its saved screenshot before using Gemini when configured. The
race-placement regeneration action does the same for verified 12-player
two-team, 24-player colored-team, and 24-player no-team saved result frames; incomplete reads retain
the Gemini fallback when an API key is configured. The
local model path handles the other live text and the no-key race and match
results. On complete colored team boards, the local path also
preserves team membership and calculates race and final team totals; partial
boards keep the existing flat result fallback.

### OCR tests

The default tests use tracked gameplay screenshots and fixed OCR replies. Crop
checks verify which pixels reach the reader, in what order, and at which input
width. They cover course banners and countdown cards, room rules, rosters,
finish ranks, race boards, and final standings, including asymmetric capture
padding. The default suite uses the same OCR inputs and replies regardless of
which checkpoints or game font are installed locally.

```bash
uv run --locked --group test python -m pytest -q
```

The default suite uses temporary desktop settings, runs Qt offscreen, and
blocks external HTTP requests. GitHub Actions is configured to run it on
Windows, macOS, and Linux.

To check recognition accuracy, configure both checkpoints and the PaddleOCR
runtime, then run the separate inference tests. Font tests also require the
optional local game font.

```bash
uv run --locked --group test python -m pytest --run-ocr-inference -m ocr_inference -q -rs
uv run --locked --group test python -m pytest --run-ocr-inference -m ocr_font -q -rs
```

### Full-workflow recording tests

The default suite generates a 12-race MP4 in a temporary directory. It replays
the recording through the Live View tracking runner and checks the saved match,
then analyzes it in Video Review and checks the cached race timeline and direct
seeks. Fixed detection replies keep the test independent of OCR hardware and
installed checkpoints.

To check automatic Live View startup with the local OCR checkpoint, run the
rules probe against the sample recordings `2026-09-07 13-13-34.mp4` and
`2026-09-21 18-09-47.mp4`. The Sep. 7 recording opens on the rules card, and the
Sep. 21 confirmation appears around 0:20. Both have the same six settings.
Run the command once per recording, using a separate output directory each time.

```bash
uv run --locked python scripts/simulate_live_view.py "/local/2026-09-21 18-09-47.mp4" --expect-rules tests/fixtures/match_settings/two-team-12-races.json --output analysis/sep21-rules
```

The probe uses Live View's 0.5-second sampling cadence and fails on a missing
confirmation or any incorrect field. It never advances with manual defaults.
For an interval with no confirmation, use a JSON file containing `null`.
Use `--start-seconds` and `--probe-seconds` to select the interval when the
card appears later. Discord and Gemini delivery are disabled.

For real footage, keep the recording outside the repository and label a
known match yourself. Use a recording that shows the room rules, course
previews, finish banners, and result boards. Save the expectations as JSON.
The example below describes one race. Add an entry for each race in order.

```json
{
  "races": [
    {
      "course": "Acorn Heights",
      "min_placements": 12,
      "placements": {"1": "Example player"},
      "finish_seconds": [48.0, 49.5],
      "results_seconds": [51.0, 53.0]
    }
  ],
  "live_final_standings": true
}
```

Only `course` is required for each race. Placement expectations apply to both
workflows. Timestamp ranges apply to Video Review. Set `live_final_standings`
when the recording includes a final card that Live View should save.

```bash
uv run --locked python scripts/check_recording_regression.py "/local/match.mp4" "/local/match-labels.json" --output analysis/match-check --check-ui
```

Use a new output directory for each run. The checker replays Live View with the
configured local OCR models, then builds a fresh Video Review cache. It saves
details in `regression.json` alongside the logs. Player-name differences in
capitalization, whitespace, and punctuation or symbols appear as warnings.
Spelling changes, missing placements, and other mismatches with the labels fail
the check. When two players on a labeled board share the same normalized
spelling, the checker requires their full names to tell them apart.
`--check-ui` also exercises playback and timeline clicks offscreen. Discord and
Gemini delivery are disabled during the check. Capture-card behavior and
real-time throughput need a separate live capture check.

### OCR development probes

Run these from the repository root after installing the dependencies. They are
developer scripts, excluded from the installed application. Inputs and output
directories are explicit; generated files under `analysis/` are ignored by Git.

The labeled name-crop corpus, training scripts, and held-out evaluation log live
in the separate private [mkworld-tracker-ocr](https://github.com/n4t3m/mkworld-tracker-ocr)
repository. This tracker contains
the runtime readers and screen-level regression fixtures. The public bundle
provides both selected checkpoints.

Inspect result names at selected recording timestamps (in seconds):

```bash
uv run python scripts/probe_names.py "gameplay.mp4" --times 243 244.5 --output analysis/names
```

This writes normalized screenshots, deskewed name-row sheets and `readings.json`
using the current custom-room team-result reader. The game font is optional.

Inspect every visible result row in a screenshot with the full-font recognizer:

```bash
uv run python scripts/probe_font_symbols.py "results.jpg" --font "game-font.ttf" --output analysis/glyphs
```

Omit `--font` to use the configured game font. Add `--rows 1 2 9` to inspect
specific one-based visible rows (not racer ranks). Output includes row images
and `glyphs.json` with shape scores, margins, visual alternatives and verification
flags. Unverified glyph predictions are diagnostic candidates, not accepted OCR
corrections. Both probes expect custom-room team result screens; other game
screens may contain no detectable rows.

Timelines are saved in `video_timelines/` and reload when the same file is opened
again. Changing the source file invalidates its cached timeline. **Analyze Video**
runs a fresh scan. Seeking never mutates the saved timeline. Videos that begin
mid-race may have an unknown course and a start marked as needing review.
Unknown course labels are left unresolved unless they match the course list or
a confidently read console-prefixed preset label.

For opening a recording from the command line or Windows launcher, see
[Running](#running).
