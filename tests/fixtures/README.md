# Rules-screen fixtures

`match_settings/12p-first-frame.jpg` is the earlier recording's rules card;
`match_settings/12p-capture-leading-digit.png` is the saved settings frame from
local match `20261130_191357`. Both visibly show 150cc, Two Teams, Normal,
No COM, 12 Races, and 10 seconds. The earlier card is approximately 46 pixels
farther right. The second frame exposed a fixed crop cutting off the leading
`1` and reading `2 Races` with high model confidence.

`match_settings/12p-capture-bright-sky.jpg` is the Dec. 8, 2026 capture at
19:11:55. It shows the same settings while the bright sky connects to the
white rim in the detector's mask. `12p-capture-without-confirmation.jpg` is the
19:11:58 capture from the same room, after the confirmation banner disappears.
`match_settings/12p-vod-sep21-bright-sky.jpg` is frame 584 (0:19.467 at 30 fps)
from `2026-09-21 18-09-47.mp4`. It has the same six values and confirmation,
with bright sky touching the rim in a different lobby scene.

`test_match_settings_model.py` verifies the captures plus generated 720p,
asymmetric horizontal/vertical padding, and JPEG quality-60 versions. These
transformations test capture geometry and compression; they are not additional
independent recordings. Missing-banner variants must not start a match.

Run `uv run python scripts/audit_rules_fixtures.py` from the repository root
with the dark checkpoint configured to audit every image fixture as a rules
positive/negative. It also checks resizing, asymmetric padding, and JPEG
compression for full screenshots and writes per-image results to
`analysis/rules-fixture-audit.json`. The confirmed rules fixtures are the
positive labels; unexpected matches elsewhere require visual review. Small
HUD crops are checked as negatives, not treated as full screenshots.

Run `uv run python scripts/audit_hud_geometry.py` to compare position, coin,
lap, main-item and reserve-item readings before and after resizing/asymmetric
padding. It includes full screenshots and reconstructs the documented HUD
crops at their test coordinates. The per-image output is
`analysis/hud-geometry-audit.json`. This measures output stability, not accuracy:
lost readings, newly available readings and changed values are separate, and
new readings need visual review. Rules-card alignment is specific to rules
screens; it must not be applied to unrelated HUDs or result tables.

# Result-screen fixtures

These images cover two different screens. **Race results** appear after each
race and show placement changes with `+points`. **Match standings** appear at
the end of a match under a `CONGRATULATIONS!`, `NICE TRY!`, or similar banner.
Do not use a match-standings image to evaluate the race-result reader.

| Fixture location | Screen | Room size | What it covers |
| --- | --- | --- | --- |
| `race_results/`, `race_results_dandelion/`, `race_results_ktb/`, `race_results_ddj/` | Race results and overall standings | 12 players | Four older no-teams race sequences, including scrolling and noisy names. Each sequence labels its frames in `tests/test_race_results.py`. |
| `team_results/` | Colored race results and overall standings | 12 players | Red/blue row detection, scrolling, background noise, and OCR. |
| `video_analysis/race-results-colored-4team-scroll-rank21.jpg` | Colored race results | 24 players | Rayzopp four-team clip at 1:11; the scrolling row gap makes geometry suggest rank 22 while adjacent model digits read ranks 20 and 21. |
| `video_analysis/race-results-dark-24p*` | Dark race results | 24 players | Upper and lower halves, scrolling tail, highlighted row, overlapping icons, and short names. |
| `video_analysis/dandelion-24p-scroll-{tail,middle}.jpg` | Dark race results | 24 players | Local full VOD at 9:20.75 and 9:21; ranks 23–24 appear in the quarter-second tail frame between regular half-second samples. |
| `video_analysis/overall-standings-colored-12p.jpg` | Overall standings | 12 players | Colored table without `+points`; used for table presence, not race placements. |
| `video_analysis/race-start-course-card-24p.jpg`, `race-start-course-card-koopa-24p.jpg` | Race countdown | 24 players | Local full VOD at 9:40 and 19:27; map previews are absent after broadcast cuts, but white top-left cards name SNES Ghost Valley 2 and SNES Koopa Beach 1. |
| `match_results/match-standings-no-teams-8p-*`, `match_results/20260404_151819.png` | Final match standings | 8 players | Silver-cup and `NICE TRY!` variants. |
| `match_results/twoteams_result.png`, `match_results/20260329_163426.png`, `match_results/20260329_174714.png`, `match_results/20260329_174922.png` | Final match standings | 12 players | Two-team banner and scores. |
| `match_results/20260329_162559.png`, `match_results/20260329_162602.png`, `match_results/20260330_190417.png` | Final match standings | 24 players | Two-column no-teams standings. These are **not** per-race results. |
| `match_results/20260403_172613.png`, `match_results/20260403_175939.png` | Final match standings | 23 and 22 players | `NICE TRY!` layouts with a score-only right column. |
| `match_results/threeteams_banner_yellow_win.png`, `match_results/fourteams_banner_green_win.png` | Final match standings | 24 players | Three-team yellow and four-team green winning banners, team scores, and player rows. The match reader OCRs these rows. |
| `match_results/fourteams_banner_green_win_loading.png` | Final match standings loading frame | 24-player layout | Banner visible before player rows; full match OCR should return no result yet. |
| `match_results/24p-vod-final.jpg`, `match_results/12p-vod-final.jpg` | Final standings from the local full 24-player and 12-player recordings | 24 and 12 players | Held-out model crops for score reading and horizontal capture padding; the 24-player frame includes a stream chat overlay over two names. |

The remaining `match_results/` images test gameplay, player-list, and banner
false positives. `race_results_negative/` and
`video_analysis/ghost-valley-false-results.jpg` are gameplay negatives.

The `24p` suffix records the player count **in the captured fixture**. Reader
routing is based on the screen's appearance and row geometry, not player count.

## Placement HUD fixtures

`hud_position/labels.json` and `hud_position/fades.json` hold blue/red 12-player
HUD crops. `hud_position/labels_24p.json` holds separately sampled 24-player
neutral HUD crops from YouTube `GxDrSh-Ee20`, with visible pastel 2nd/3rd and
every rank from 13th through 24th, plus hidden or obscured HUD negatives. These are
in-race placements, not result-table ranks.
