# Street Guide (prototype)

A walking aid for blind and low-vision people that runs in the phone's web browser. The rear camera
recognises what is ahead and the app speaks short cues and plays beeps that come from the side of the obstacle.

**It supports a cane or guide dog and does not replace them.** It cannot see holes or drops, it makes
mistakes, and it must never be the only thing used to decide when to cross a road.

Works on **iPhone (Safari)** and **Android (Chrome)** from the same link. On Android the cues also vibrate.

## What it does

| Mode / feature | What you hear |
|---|---|
| **Walk** | One short instruction at a time, only when it changes: **"Go straight."** · **"Wall ahead. Bear left."** / **"Person ahead. Go right."** · **"Way open to your left. Turn left slowly."** · **"Wall in 3 metres. Slow down."** · **"Stop. Door ahead. Then go left."** · **"Stop. Wall ahead. Sweep the phone slowly left and right to find a way."** It keeps you on the pavement ("Kerb ahead. Bear left."), follows paths through parks and grass ("Path bends right. Bear right.", "End of the path ahead."), warns at once when a person or vehicle steps in front of you, and warns about cars and bikes close beside you. |
| **Crossing** | "Signal red. Wait." / "Signal green. Listen for traffic before crossing." and "Crossing stripes to your left. Turn slightly left." (experimental) |
| **Bus** | Type your bus number. "Bus ahead. Checking the number." then "Your bus, 42, is here." (with a chime) or "Bus 17. Not yours." |
| **What's ahead?** | One summary of everything it sees right now. |
| **Read text** | Reads signs, timetables and so on aloud. |
| **Walk to a place** | Search a destination, then spoken turn-by-turn walking directions, "Which way?" using the compass, and re-routing if you go off course. |

## Sounds and vibration (Walk mode)

Use headphones so you can tell left from right (bone-conduction headphones keep your ears open to traffic).

| You hear | Meaning |
|---|---|
| A soft tick every second or so | All good, keep going straight |
| Beeps in your **left** (or right) ear | Bear or turn that way. Faster beeps = bigger correction |
| Double beeps on one side | Turn that way: the way on is to that side |
| Steady medium beeps | Something ahead, slow down |
| Fast high beeps | Stop |

On Android, cues also vibrate: one buzz = left, three = right, long = stop.

**If it says "Sweep the phone":** stand still and slowly turn the phone left and right, like a cane.
It remembers openings it sees for a few seconds (using the compass), then tells you which way to turn.
When you face the opening it says "Go straight".

## How to try it (no App Store, no Mac, no Xcode)

The camera only works on pages served over **https**, so the folder needs to be hosted.
The simplest free option is GitHub Pages:

1. Put these files in a public GitHub repository.
2. On GitHub, open the repository's **Settings → Pages**, choose **Deploy from a branch**, branch `main`, folder `/ (root)`, and save.
3. After a minute the site is at `https://<your-username>.github.io/<repository-name>/`.
4. Open that link in **Safari** on an iPhone or **Chrome** on Android, tap **Start**, and allow the camera
   (on iPhone also allow "motion and orientation": it keeps distances right when the phone tilts).
5. Optional: **Share → Add to Home Screen** (iPhone) or **⋮ → Add to Home screen** (Android) so it opens full screen like an app.

Tips for testing:
- Hold the phone at chest height, camera facing forward and **tilted slightly down** (about 15–20°), so it can see the floor near your feet. It will remind you if it's held perfectly upright.
- Use headphones (bone-conduction ones keep your ears open to traffic) so the beeps come from left or right.
- Keep the screen on: iPhone stops the camera when the phone locks.
- Turn off the silent switch if you hear nothing.
- "Walk to a place" asks for location and, on iPhone, motion/compass access. Allow both.
- If VoiceOver is on, it may talk over the app's voice. Try lowering the VoiceOver volume, or turn VoiceOver off for testing.
- Set your height in Settings: distances are worked out from how high the phone is.
- First start downloads about 11 MB of models, and the first text reading about 5 MB more.

## Recording a test walk (to help improve it)

1. Open **Settings** and tick **Record this walk**.
2. Tap **Start guide** and walk as usual. Whenever it says something wrong or misses something,
   tap the big **Mark a mistake** button.
3. Tap **Save recording**. You get one `.html` file you can open in any browser to look through.
4. Send that file to whoever is improving the app. It contains small pictures from your camera, so only share it
   with people you trust, and don't upload it to a public repository.

## How it works

Everything runs on the phone; video frames are not sent anywhere.

- **Where walkable ground ends (main obstacle detection):** a scene-segmentation model (SegFormer-B0 trained on
  ADE20K, run with ONNX Runtime Web in a background worker) labels every part of the picture: floor,
  sidewalk, road, grass, wall, door, glass, pole, fence, railing, steps, car, person, tree, water and ~140 more.
  The app then walks up an 80 cm-wide corridor from your feet, drawn with the correct perspective, until the
  ground stops being walkable. That gives "what is blocking me and how far", works for things the object
  detector has never heard of, and gives kerb and "on the road" warnings. Side corridors give "more space on
  your left/right". "Path clear" is only said when walkable ground is positively seen at least 5 m ahead.
- **Object recognition:** TensorFlow.js running COCO-SSD (MobileNet v2) for people, vehicles, bikes, dogs,
  traffic lights and buses, so they get proper names, side warnings, light colours and bus numbers.
- **Guidance:** a fan of 15 walking lines, each as wide as your body (checked every 12 cm across),
  is traced over the ground to see how far each stays walkable. Straight clear for 2.5 m indoors (4 m outdoors) = "Go straight";
  otherwise the clear line closest to straight ahead gives "Bear/Go left/right"; otherwise an opening
  remembered from the last 6 seconds of compass directions gives "Way open to your left". Blocked
  within 1.4 m indoors (2 m outdoors) = "Stop". Indoors or outdoors is decided from what you are standing on (floor or rug vs pavement, road, grass). Instructions change only after being seen in 2–3 analyses in a row, so they
  don't flicker; obstacles count immediately, "clear" only once it persists.
- **Speed:** the ground analysis runs back to back at 192×256 pixels (the time per analysis is shown in the
  top-left corner of the camera view). More caution acts after one analysis when close, two otherwise; less
  caution waits for three. The faster people-and-vehicle detector gives an immediate "Person ahead" warning.
- **Path following:** on a paved path with grass or earth around it, each line also measures how far it stays
  on the path; if another direction stays on it 2 m longer than straight ahead, you hear "Path bends left/right".
  With grass on both sides and no cars seen for 10 s, asphalt the model calls "road" is treated as a path.
- **Distance:** from where things meet the ground, using the camera's field of view, your height and the
  phone's tilt sensor; for people, also from their height in the picture. Expect about ±30%. The phone can't
  see the ground closer than about 2 m when held upright, so anything closer is reported as "very close".
- **Crossing light:** colour of the lit pixels inside a detected traffic light. It cannot tell a pedestrian signal from a car signal, and does not yet recognise the white "walking person" used in some countries.
- **Crossing stripes:** a brightness-stripe pattern in the lower half of the picture. Experimental, so expect false alarms from stairs, railings and shadows.
- **Bus number and text reading:** Tesseract.js text recognition, done on the phone.
- **Walking routes:** OpenStreetMap: place search from Nominatim, walking routes from the FOSSGIS OSRM server (`routing.openstreetmap.de`). These free public services are fine for a prototype but not for a real launch.

## Walking with a buggy, wheelchair, walker or guide dog

If something you push or walk with is in the camera's view, tick **I push or walk with something the camera
sees** in Settings. After about two seconds the app learns that there is always something at the same edge
of the bottom of the picture, and ignores it. Anything new, much bigger, or on another side (someone
stepping in front of you) still gives a warning, and so do walls, poles and steps.

## Graphics chip (WebGPU)

The ground analysis runs on the phone's graphics chip through WebGPU when the browser offers it (Safari on
iOS 26 or later, Chrome on Android). Otherwise it runs on the processor. Before using the chip, the app does a
test run, and it switches back to the processor by itself if the chip fails. The top-left corner of the camera
view shows where it runs and how long each picture takes, for example `GPU 60 ms` or `CPU 300 ms`. To compare,
untick **Use the graphics chip** in Settings. The first start with the chip downloads 8 to 15 MB once.

## Known limits (and what the native app would fix)

| Limit in this web prototype | Fix in a native iPhone app |
|---|---|
| No holes or drops; kerbs and steps only when they look different from the ground | LiDAR depth sensor (iPhone Pro) measures the ground's shape directly |
| Glass doors and shiny floors confuse the ground analysis | LiDAR, plus a model trained on street footage |
| Distance is a rough estimate | LiDAR gives real distance to within a few centimetres |
| No vibration on iPhone (Safari doesn't allow it) | Core Haptics |
| GPS only accurate to 5–15 m | Camera-based positioning (Apple location anchors / Google Geospatial API), about 1 m |
| Bus number read only from the camera | Live transit feeds (GTFS-Realtime) to know which bus is arriving before it appears |
| Stops when the screen locks | Can keep running with the screen dimmed |
| General-purpose models | Models trained on footage from a chest-height phone on real pavements |

## Files

- `index.html`: page and controls
- `style.css`: high-contrast, large-target styling
- `app.js`: camera, recognition, ground corridor, cues, crossing, bus, text reading, navigation
- `seg-worker.js`: runs the ground-segmentation model in the background
- `models/segformer/`: the segmentation model in three versions: `model_fp16.onnx` (8 MB, graphics chip with
  half precision), `model.onnx` (15 MB, graphics chip without it) and `model_quantized.onnx` (4 MB, processor) ([Xenova/segformer-b0-finetuned-ade-512-512](https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512), from NVIDIA's SegFormer; check its licence before any commercial use)
- `manifest.json`, `icon-*.png`: "Add to Home Screen" support
