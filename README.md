# Street Guide (prototype)

A walking aid for blind and low-vision people that runs in the phone's web browser. The rear camera
recognises what is ahead and the app speaks short cues and plays beeps that come from the side of the obstacle.

**It supports a cane or guide dog and does not replace them.** It cannot reliably see holes, kerbs,
steps or poles, and it must never be the only thing used to decide when to cross a road.

## What it does

| Mode / feature | What you hear |
|---|---|
| **Walk** | "Person ahead, about 3 metres", "Stop. Car right in front", "Bike on your left", "Path clear". Beeps speed up as the nearest obstacle in your path gets closer. |
| **Crossing** | "Signal red. Wait." / "Signal green. Listen for traffic before crossing." and "Crossing stripes to your left. Turn slightly left." (experimental) |
| **Bus** | Type your bus number. "Bus ahead. Checking the number." then "Your bus, 42, is here." (with a chime) or "Bus 17. Not yours." |
| **What's ahead?** | One summary of everything it sees right now. |
| **Read text** | Reads signs, timetables and so on aloud. |
| **Walk to a place** | Search a destination, then spoken turn-by-turn walking directions, "Which way?" using the compass, and re-routing if you go off course. |

## How to try it on an iPhone (no App Store, no Mac, no Xcode)

The camera only works on pages served over **https**, so the folder needs to be hosted.
The simplest free option is GitHub Pages:

1. Put these files in a public GitHub repository.
2. On GitHub, open the repository's **Settings → Pages**, choose **Deploy from a branch**, branch `main`, folder `/ (root)`, and save.
3. After a minute the site is at `https://<your-username>.github.io/<repository-name>/`.
4. Open that link in **Safari** on the iPhone, tap **Start**, and allow the camera.
5. Optional: tap **Share → Add to Home Screen** so it opens full screen like an app.

Tips for testing:
- Hold the phone **upright** at chest height, camera facing forward. Distances assume this.
- Use headphones (bone-conduction ones keep your ears open to traffic) so the beeps come from left or right.
- Keep the screen on: iPhone stops the camera when the phone locks.
- Turn off the silent switch if you hear nothing.
- "Walk to a place" asks for location and, on iPhone, motion/compass access. Allow both.
- If VoiceOver is on, it may talk over the app's voice. Try lowering the VoiceOver volume, or turn VoiceOver off for testing.
- First start downloads about 6 MB of recognition model, and the first text reading about 5 MB more.

## How it works

- **Object recognition:** TensorFlow.js running the COCO-SSD (MobileNet v2) model on the phone. Video frames are not sent anywhere.
- **Distance:** for people, from their height in the picture; for other things, from where they touch the ground in the picture. This is a rough estimate (about ±30%).
- **Crossing light:** colour of the lit pixels inside a detected traffic light. It cannot tell a pedestrian signal from a car signal, and does not yet recognise the white "walking person" used in some countries.
- **Crossing stripes:** a brightness-stripe pattern in the lower half of the picture. Experimental, so expect false alarms from stairs, railings and shadows.
- **Bus number and text reading:** Tesseract.js text recognition, done on the phone.
- **Walking routes:** OpenStreetMap: place search from Nominatim, walking routes from the FOSSGIS OSRM server (`routing.openstreetmap.de`). These free public services are fine for a prototype but not for a real launch.

## Known limits (and what the native app would fix)

| Limit in this web prototype | Fix in a native iPhone app |
|---|---|
| No reliable holes, kerbs, steps or poles | LiDAR depth sensor (iPhone Pro) measures the ground directly |
| Distance is a rough estimate | LiDAR gives real distance to within a few centimetres |
| No vibration on iPhone (Safari doesn't allow it) | Core Haptics |
| GPS only accurate to 5–15 m | Camera-based positioning (Apple location anchors / Google Geospatial API), about 1 m |
| Bus number read only from the camera | Live transit feeds (GTFS-Realtime) to know which bus is arriving before it appears |
| Stops when the screen locks | Can keep running with the screen dimmed |
| 80 everyday object types | A model trained for street hazards: poles, bollards, bins, scaffolding, open drains |

## Files

- `index.html`: page and controls
- `style.css`: high-contrast, large-target styling
- `app.js`: camera, recognition, cues, crossing, bus, text reading, navigation
- `manifest.json`, `icon-*.png`: "Add to Home Screen" support
