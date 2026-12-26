# Shell 64
Model file and calculator. Live at https://shell64.dartmeadow.com

## The stage
The calculator runs over a video. Its results, and the live LEATR session, are drawn as particles inside the glass screen behind her.

- `stage/stage-hd.mp4` one picture in three strips: the footage (1920x1088, with the old writing wiped off the glass and the header redrawn), her matte at half size (960x544), and the frame number as ten blocks (16 rows). The shaders read the frame number from the picture, so nothing can slip out of sync.
- `stage/track.bin` 20 floats per frame (722 frames): a 3x4 camera matrix solved from the glass (focal length 1510 px), where the words stand (x, y, scale, side), and where the cube stands (x, y, z, scale).
- `stage/example-session.json` the Session Cube's example session, shown when no live session is being published.
- `js/stage.js` the particles, the camera and the picture. Listens for `s64:view` (results from `js/app.js`), `s64:session` and `s64:others`.
- `js/session-feed.js` reads the same live table as cube.leatr.xyz every 30 s, and turns each event into a Shell 64 state with `js/ash-radian.js`.

A new video needs a new matte, track and packed file: the numbers at the top of `js/stage.js` belong to this footage.

Matte made with Robust Video Matting (Lin, Yang, Saleemi, Sengupta). Typeface: Instrument Sans, SIL Open Font License (`fonts/InstrumentSans-OFL.txt`).

## The calculator
Compares the weight file you download with its exact condensed conversion (.s64c). The shares are in `FILES` in `js/app.js` and come from converting Ergo (`tools/transmute/SPEC.md` sections 7, 10 and 12, `group_report.json`): BF16 0.666, MXFP4 0.82 (first expert layer 0.70), FP32 1.03, whole Ergo model about 0.815 (projected). Update them there when new models are measured.

## Model tools
`tools/transmute/` converts model weights to and from Shell 64. See its README and SPEC.

## The dartmeadow.com home page
`home/home-stage.js` lays live particle panels over that page's own background video (`static/shell64.mp4` in radicaldeepscale/dartmeadow), one per scene. The page needs only `<script src="https://shell64.dartmeadow.com/home/home-stage.js" defer></script>`. `home/track.bin` and `home/matte.bin` (her outline) were made from that exact video: a new video needs new ones. The newer cut, `static/home-bg.mp4` (24 fps, writing wiped off the glass), uses `home/track2.bin`, `matte2.bin` and `matte2.json`; the script picks the right set from the video's file name. The Ergo figures are in `ERGO` near the middle of the script; keep them the same as `FILES.ergo` in `js/app.js`.
