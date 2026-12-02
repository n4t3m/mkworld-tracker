# Item-slot outline anchors

These Canny edge maps describe the reserve slot's outside frame at
`x=90:215, y=35:165` in the existing canonical item-HUD layout. They are derived
from `tests/fixtures/hud_items/{7k6Q_2035,Lqli_64,7k6Q_1500}.png` using grayscale
Canny thresholds 40/100. The locator masks out the item-bearing interior and
compares only the four outside edges. It uses the detected position and scale
to align both slots; it does not infer the item from these assets.

The `*-main.png` maps use `x=215:430, y=40:250` from the same source frames.
Only their right/bottom outlines corroborate the reserve-derived scale and
translation, excluding the icon-bearing interior.

The source images are anchor references, not independent locator validation.
Other labeled item crops and negative/flash cases remain the validation set.
