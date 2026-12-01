# Coin-loss and fall cue validation

On November 30, 2026, the deterministic Video Review scanner was run across
the four retained full recordings under `analysis/hit-vod-development/videos/`.
Together they contain 10,974.2 seconds (about 3 hours 3 minutes) of decoded
1080p30 footage. These are four of the videos discussed in the earlier hit
detector work; the full set of roughly seven hours is not present as four full
files in this checkout.

| Recording | Duration | Coin-loss hits | Falls |
| --- | ---: | ---: | ---: |
| `7k6QDmnN4dM` | 46:19 | 18 | 5 |
| `LqlieVEXISo` | 47:44 | 15 | 5 |
| `jYHt5wIuQGM` | 43:25 | 27 | 5 |
| `mrhbu53lr4Y` | 45:26 | 22 | 1 |
| **Total** | **3:02:54** | **82** | **16** |

The scanner read the actual HUD every half second and checked for nearly
black frames roughly eight times per second. All 82 hit cues align within
half a second of the earlier full-video coin index, with no unmatched new hit
cue. One cue at `7k6` 1293 seconds shows a net 8→6 loss because the current
reader could not read the first 8→5 frame; the earlier index reads 8→5 and
then a one-coin pickup. Both identify the same reviewed local hit.

The earlier work reviewed those coin cues at native frame intervals. Its
source-bound reviews are in the ignored `analysis/hit-vod-development/` folder.
Those reviews called the `7k6` lava rescue a non-item event and the `jYHt`
lava contact an environmental fall. The current product rule follows the
user's later direction: a coin loss at lava contact is a hit, and a later
coin loss across the black rescue screen is a separate fall. The `7k6`
shell hit at 1267.5 seconds likewise remains separate from the 1269.5-second
fall.

The 16 new fall cues were inspected in full-frame contact sheets around each
blackout. Each shows an off-track or rescue transition with the corresponding
coin loss. The source-bound half-second traces and manually reviewed labels
are tracked in `tests/fixtures/hit_events/fall_trace_labels.json`; their
regression test checks that each remains one fall cue with no duplicate hit
for that same loss. The full scan reports and contact sheets are ignored
local analysis artifacts under `analysis/hit-vod-development/simple-hit-audit/`.

No false positive was found among these 98 cues under the current labeling
rule. This is a review of proposed cues in four recordings, not a measurement
of missed hits. Hits at zero coins or behind an unreadable HUD can still be
missed. The pure-black check may also miss short rescues that occur entirely
between its sampled frames.
