# An Idea asset sources

The three unmodified variable fonts and their complete SIL Open Font License 1.1
notices come from the official Google Fonts repository at commit
`29b4ec6df2522a8aee279414b78a07910b065874`. All assets load locally.
License trailing whitespace is normalized without changing wording.

| Bundled file | Pinned source | Bundled SHA-256 |
| --- | --- | --- |
| `fonts/Outfit.ttf` | [Google Fonts](https://raw.githubusercontent.com/google/fonts/29b4ec6df2522a8aee279414b78a07910b065874/ofl/outfit/Outfit%5Bwght%5D.ttf) | `fc7287273e66929776e2ba54f144fe699080bec29f61bf649d70d871468aeade` |
| `fonts/OFL-outfit.txt` | [Google Fonts](https://raw.githubusercontent.com/google/fonts/29b4ec6df2522a8aee279414b78a07910b065874/ofl/outfit/OFL.txt) | `e2a6bbb2589b85bac1690ec8f220b22a9c3af9bfda56df6391f7ab491c7a039f` |
| `fonts/Newsreader.ttf` | [Google Fonts](https://raw.githubusercontent.com/google/fonts/29b4ec6df2522a8aee279414b78a07910b065874/ofl/newsreader/Newsreader%5Bopsz%2Cwght%5D.ttf) | `8a08d13f8a6c0d51be379a60af84f945f65369a67e509ee3c3bdcc421254d7c1` |
| `fonts/OFL-newsreader.txt` | [Google Fonts](https://raw.githubusercontent.com/google/fonts/29b4ec6df2522a8aee279414b78a07910b065874/ofl/newsreader/OFL.txt) | `865f0949b59fab5925506f80102dff3d12e8666412daf52d212db969d40adc25` |
| `fonts/RedHatMono.ttf` | [Google Fonts](https://raw.githubusercontent.com/google/fonts/29b4ec6df2522a8aee279414b78a07910b065874/ofl/redhatmono/RedHatMono%5Bwght%5D.ttf) | `253377ac29ccce89cb1b5fb297c69812ffe993b0c436322b3656323ff30fd14f` |
| `fonts/OFL-redhatmono.txt` | [Google Fonts](https://raw.githubusercontent.com/google/fonts/29b4ec6df2522a8aee279414b78a07910b065874/ofl/redhatmono/OFL.txt) | `3218991713634d206bd0ad084af34dfbef40e7bb16f04c614ff64eef41179086` |

Copyright: Outfit Project Authors (2021); Newsreader Project Authors (2020);
Red Hat Project Authors (2024). Preserve the adjacent `OFL-*.txt` files.

The gold Send icon and graphite control checkmark are original O.R.S.I. artwork.
The latter is public application control artwork used by the scoped Qt stylesheet.
Other action icons inherit and recolor the existing application assets.

## Archive paper assets

The two PNG layers are original procedural O.R.S.I. artwork, generated locally.
They are bundled with the theme and decoded on selection.

- `paper-atmosphere.png` is a 512 × 320, 16-bit RGB vignette in sRGB. Its
  center is RGB (199, 192, 178) and the shade color is RGB (176, 168, 152).
  Each pixel blends from shade toward the center color by
  `exp(-0.95 * ((2*x/511 - 1)**2 + (2*(y/319 - 0.46))**2))`.
  Each blended channel is multiplied by 257 and rounded to a 16-bit sample.
  Qt scales the source into the display-resolution background cache.
- `composer-shadow.png`: 176 × 176 RGBA. An 80-pixel rounded mask, radius 27,
  graphite alpha 48, offset 10 pixels down, Gaussian radius 14 and 48-pixel outer
  padding. A nine-slice draw preserves the corners as the composer changes size;
  no live blur or widget graphics effect is introduced.

The layers use the existing theme asset validation, export and import path.
Older custom paper themes can still provide a separate texture that enables the
grid and grain.

| Paper asset | SHA-256 |
| --- | --- |
| `paper-atmosphere.png` | `34d31d16d9502cb7d174f4d0ea276bc7897da8d29a8d8fe5d8cf48aef0b9d1e8` |
| `composer-shadow.png` | `27581e42dc350383879af70cca96335cd47a18e4512f2a3062cb0c3c824f206c` |
