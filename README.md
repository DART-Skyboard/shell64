# Shell 64
Model file and calculator. Live at https://shell64.dartmeadow.com

## The stage
The calculator runs over a video. Its results, and the live LEATR session, are drawn as particles inside the glass screen behind her.

- `stage/stage.mp4` one picture in three strips: the footage (1280x704), her matte (704 rows), and the frame number as ten blocks (16 rows). The shaders read the frame number from the picture, so the matte and the camera can't slip out of sync.
- `stage/track.bin` one 3x4 camera matrix per frame (722, float32), solved from the glass frame. Focal length 999.92 px.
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
`home/home-stage.js` lays live particle panels over that page's own background video (`static/shell64.mp4` in radicaldeepscale/dartmeadow), one per scene. The page needs only `<script src="https://shell64.dartmeadow.com/home/home-stage.js" defer></script>`. `home/track.bin` and `home/matte.bin` (her outline) were made from that exact video: a new video needs new ones. The Ergo figures are in `ERGO` near the middle of the script; keep them the same as `FILES.ergo` in `js/app.js`.
