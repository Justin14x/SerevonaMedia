# Window Editor

This is a small Python tool that uses Gemini image editing to mark the exterior building window panes, then converts only those panes into true transparency while keeping the window frames.

It is designed to run with the packages already available in this workspace:

- `python3`
- `numpy`
- `Pillow`

## CLI Run

```bash
python3 window_detector.py path/to/image.jpg
```

That will create an output file next to the input image named like `image_windows_green.png`.

You can also choose the output path:

```bash
python3 window_detector.py path/to/image.jpg -o output.png
```

## Useful Tuning Flags

If the detector misses small windows:

```bash
python3 window_detector.py image.jpg --min-area-fraction 0.00005
```

If it is turning large non-window regions green:

```bash
python3 window_detector.py image.jpg --max-area-fraction 0.05
```

If you want a stronger or lighter green overlay:

```bash
python3 window_detector.py image.jpg --alpha 200
```

If you want only green fills and no outlines:

```bash
python3 window_detector.py image.jpg --no-outlines
```

## Local Website

Start the local web app:

```bash
python3 app.py
```

Then open:

```text
http://127.0.0.1:8000
```

The page lets you upload an image and then it shows:

- the original image
- a transparent PNG preview
- the Gemini green-pane guide image used to build the transparency mask
- the method used
- a download link for the transparent PNG

## Notes

The current pipeline works like this:

1. Gemini paints only the exterior glass panes a bright green while leaving the dark frames intact.
2. The app extracts just the changed green pane pixels into a mask.
3. That mask is applied as alpha to the original image.
4. The result is exported as a transparent PNG.
