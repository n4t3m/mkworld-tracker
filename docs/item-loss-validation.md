# Item-loss validation in retained footage

On November 30, 2026, the deterministic HUD scan was run across the four
retained 1080p30 recordings under `analysis/hit-vod-development/videos/`.
Together they contain 10,974.2 seconds (3:02:54) of footage. Item matching
uses bundled image crops and local frame changes; no model or API was used.

| Recording | Hit/fall cues | Item-use cues | Roulette intervals |
| --- | ---: | ---: | ---: |
| `7k6QDmnN4dM` | 23 | 45 | 100 |
| `LqlieVEXISo` | 20 | 38 | 130 |
| `jYHt5wIuQGM` | 32 | 33 | 46 |
| `mrhbu53lr4Y` | 23 | 29 | 114 |
| **Total** | **98** | **145** | **390** |

The 98 hit/fall cues comprise 82 coin-loss hits and 16 black-screen falls.
The 145 use cues comprise 103 stack decreases, 41 reserve promotions, and
one possible use when an item leaves a visible vacant slot. No use cue falls
within 1.5 seconds of a saved hit or fall; the closest is 1.73 seconds away.
At that closest case, the triple mushrooms remain unchanged through the
impact, then decrease to two later in the footage.

Six manually identified item-loss contexts from the recordings are tracked as
half-second coin and quarter-second item traces in
`tests/fixtures/hud_items/loss_traces.json`: four lightning cases (including
the triple red shells lost at `mrhbu53lr4Y` 2328.5 seconds) and two
hit-then-fall sequences. All six retain the expected hit/fall cues and produce
no item-use cue. Two other labeled lightning windows without a clearly held
item were also checked directly and produced no use cue.

One false **possible use** appeared in `LqlieVEXISo` at 2442.9 seconds: the
item HUD faded out, and a dark scene area looked like a vacant slot. The
reader now requires the actual right and bottom slot outlines before
returning `empty`. Held-out frames at 2443 seconds and a truly vacant slot
at `7k6QDmnN4dM` 2035 seconds are regression fixtures. The corrected full
scan removes that false cue.

The 45 use cues in `7k6QDmnN4dM` and the nine reserve-promotion cues in
`LqlieVEXISo` were checked against before/after HUD frames. They show the
expected count decrease or reserve item moving forward; this is a HUD
transition review, not proof of a button press. A confirmed case of an
opponent's Boo stealing the local player's held item was not found in the
existing labeled footage. Such a loss without a detected coin-loss hit can
still be mistaken for a use, and needs separate source evidence before that
case can be claimed as covered.
