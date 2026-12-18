# Redaction Studio

Redaction Studio is a Windows desktop app for redacting photos and videos locally. Choose which visual details to mask, add manual masks, and export a separate copy of each file.

| Original | Redacted |
| --- | --- |
| [Play the original clip with sound](demo/before.mp4) | [Play the redacted clip with synthetic speech](demo/after.mp4) |

![Side-by-side video preview showing the original clip on the left and the face and visible text masks on the right](demo/comparison.gif)

In the example, Redaction Studio masks the speaker’s face and detected on-screen text. The English replacement voice reads the edited transcript, which removes the speaker’s name. The GIF shows the visual changes. Use the MP4 links to hear the difference. [Original NASA Johnson footage and attribution](https://commons.wikimedia.org/wiki/File:Ask_an_Astronaut-_Post_a_Video_Response!.webm)

## What you can redact

Each visual detector has its own checkbox. The app applies solid black masks to the regions it detects in a photo or video frame.

| Option | What it covers |
| --- | --- |
| **Faces** | Detected faces in photos or video. |
| **License plates** | Detected vehicle plates. The detector was trained on Chinese plates, so detection may vary with other plate formats. |
| **Visible text** | Detected text in the image itself, such as signs, labels, and captions burned into a video. |
| **Fingertips** | Finger ends on detected hands. Use a manual mask for a scanned fingerprint. |
| **Manual masks** | Rectangles you draw over any area, such as a logo, tattoo, or detail missed by a detector. In videos, a manual mask stays in the same position throughout the clip. |

## How audio redaction works

| Video audio mode | What you hear in the export |
| --- | --- |
| **Replace speech** | A synthetic voice reads a transcript of the first audio track in English or Persian. The output contains generated speech and silence. |
| **Mute all audio** | Silence throughout the video. |
| **Keep original audio** | The source audio tracks. |

With **Review & redact spoken details** enabled, the app suggests masking email addresses and long numbers found in the transcript. You can edit names, addresses, or any other wording before the synthetic voice reads it. Clear a segment to silence it.

## How to use it

1. Click **Add files** to queue one or more photos or videos.
2. Select the visual checks and the video audio mode. Use **Manual masks** on individual files when you need extra coverage.
3. Choose an output folder and click **Redact files**. If transcript review is enabled, approve or edit the transcript when prompted.
4. Select a processed file and click **Open output**. Review the picture and sound before sharing. Photos export as PNG and videos as MP4, in separate files from the originals.

## Run on Windows

1. Download `Redaction-Studio-Windows-v2.zip` from the [latest release](https://github.com/sadraberangi/redaction-studio/releases/latest) and extract it.
2. Install 64-bit Python 3.10–3.12. Add FFmpeg to `PATH` for speech replacement or original audio export.
3. Run `Start-Windows.cmd`. First launch installs Python dependencies. The release includes the model files, and media processing runs locally.

## Run from source

Run the model setup once to download and verify the models from their publishers, or copy the `models/` folder from the Windows package into the repository root.

```powershell
python setup-models.py
python -m pip install -r requirements.txt
python app.py
```

See the [Persian user guide and model credits](docs/README.fa.md) for supported formats and detector limitations.
