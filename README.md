# Redaction Studio

Redaction Studio is a Windows desktop app for redacting photos and videos locally. Choose which visual details to mask, add manual masks, and export a separate copy of each file.

| Original | Redacted |
| --- | --- |
| [Play the original clip with sound](demo/before.mp4) | [Play the redacted clip with synthetic speech](demo/after.mp4) |

![Side-by-side video preview showing the original clip on the left and the face and visible text masks on the right](demo/comparison.gif)

The example shows the face and text detectors and English speech replacement. The preview is silent. The MP4 links let you compare the original and synthesized speech. Source footage is an excerpt from *Ask an Astronaut: Post a Video Response!* by NASA Johnson, marked public domain in the United States on Wikimedia Commons. [Original footage and attribution](https://commons.wikimedia.org/wiki/File:Ask_an_Astronaut-_Post_a_Video_Response!.webm)

## Run on Windows

1. Get the Windows package from the [latest release](https://github.com/sadraberangi/redaction-studio/releases/latest). For a split download, save all four `.zip.00*` parts and `Join-Windows-Package.cmd` in the same folder, then run the script to assemble and verify the ZIP. Extract the ZIP.
2. Install 64-bit Python 3.10–3.12. Add FFmpeg to `PATH` for speech replacement or original audio export.
3. Run `Start-Windows.cmd`. First launch installs Python dependencies. The release includes the model files, and media processing runs locally.

Add photos or videos, select **Faces**, **License plates**, **Visible text**, or **Fingertips**, and click **Redact files**. Use **Manual masks** for details that need a fixed mask, such as a scanned fingerprint. Photos export as PNG and videos as MP4.

Under **Video audio**, choose **Replace speech**, **Mute all audio**, or **Keep original audio**. Speech replacement transcribes the first audio track in English or Persian and creates a synthetic track. The transcript review lets you edit or silence individual segments before export.

## Run from source

Run the model setup once to download and verify the models from their publishers, or copy the `models/` folder from the Windows package into the repository root.

```powershell
python setup-models.py
python -m pip install -r requirements.txt
python app.py
```

Review exported files before sharing. Automatic detections depend on input quality, and the plate detector has limited validation outside its training data. See the [Persian user guide and model credits](docs/README.fa.md) for details.
