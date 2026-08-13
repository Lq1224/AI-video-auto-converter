# AI Video Auto Converter

API-first CLI for consented Chinese video localization into a user-selected language,
with transcription, translation, target voice generation, and target-face
avatar/lip-sync rendering. American English remains the default.

> **Never used Git, Python, PowerShell, Terminal, or API keys before?** Start with
> the [Beginner's Step-by-Step Guide](BEGINNER_GUIDE.md). It explains the unfamiliar
> words, every setup step, what success looks like, and common fixes for Windows,
> Mac, iPhone, and iPad.

## What this product does

AI Video Auto Converter turns a Chinese-speaking source video into a localized video
in the language selected by the user. After the one-time setup, you do not need to type a localization command for
every video. The automatic watcher monitors the `input` folder and starts when it sees
a new supported video whose file copy has finished.

```text
New video in input → automatic localization and self-checks → finished video in output
```

> **Simple daily use:** put a new video in `input`, keep the computer awake and online,
> watch the status, and collect the generated localized video from `output`. No processing
> command is needed after the watcher has been installed correctly.

For each new video, the product can automatically:

1. verify that the source contains readable video and audio;
2. transcribe clear Chinese speech while ignoring speech that is too unclear to use
   safely;
3. translate the spoken content into the selected language without intentionally
   dropping important information (the default is natural American English);
4. create the translated narration with the configured, consented ElevenLabs Professional
   Voice Clone and fit it to a natural speaking pace;
5. separate the original speech from the background and preserve music and ambience;
6. create translated subtitles that use the same text and timing as the narration;
7. attempt the configured face rendering and lip synchronization when a provider can
   detect and accept the face;
8. check progress and quality during the run; and
9. publish the checked result in `output`. Default-English output uses
   `ORIGINAL_NAME.localized.mp4`; other languages include their code, such as
   `ORIGINAL_NAME.localized.es.mp4` for Spanish.

On Windows, the watcher can start silently when the user signs in. Copying a new
`.avi`, `.m4v`, `.mkv`, `.mov`, `.mp4`, or `.webm` file into `input` is normally all
that is needed.
The **AI Video Localizer Status** desktop window shows whether the product is waiting,
processing, completed with warnings, or failed. Multiple new videos are handled one at
a time so their provider work does not overlap.

The default best-effort behavior keeps a run useful when an optional face-render or
lip-sync provider rejects a particular scene or video: it records the warning, skips
the blocked optional stage, and publishes the closest result that still passes the
required media, content, voice, subtitle, and consent checks. It does not hide required
failures or publish an invalid final file.

### What is not automatic or guaranteed

- The one-time installation, API-key setup, consent profiles, and provider credit must
  be completed before automatic generation can work.
- The computer must remain awake, online, and running the watcher. Processing is not
  instant; long videos and online provider queues can take considerable time.
- Face rendering and lip sync depend on whether an external provider can see and accept
  the face. A small, hidden, turned-away, or absent face may cause those optional stages
  to be skipped.
- An iPhone or iPad can send and receive videos, but a Windows computer or Mac must run
  the actual converter.
- Voice and face generation may be used only with the owner's explicit permission.

### Choose the output language

The default is American English (`en`). A user can instead enter a common language
name or an ISO language code. Examples:

| Language | Value to use |
| --- | --- |
| American English | `en` |
| Spanish | `es` or `Spanish` |
| German | `de` or `German` |
| French | `fr` or `French` |
| Italian | `it` or `Italian` |
| Portuguese | `pt` or `Portuguese` |
| Japanese | `ja` or `Japanese` |
| Korean | `ko` or `Korean` |

For automatic watcher runs, open `.env` and set one value:

```text
TARGET_LANGUAGE=es
```

Then add the same normalized code to `allowed_languages` under both selected consent
profiles in `profiles.yaml`. For example, a person who approved English, Spanish, and
German may have:

```yaml
allowed_languages: ["en", "es", "de"]
```

Do not add a language unless the voice/face owner approved that use. After changing
`TARGET_LANGUAGE`, restart the watcher so it loads the new setting. On Windows:

```powershell
Stop-ScheduledTask -TaskName "AI Video Localizer Watcher"
Start-ScheduledTask -TaskName "AI Video Localizer Watcher"
```

For cost safety, changing the language does not automatically reprocess unchanged videos
that the watcher already completed or recorded. Only videos added or modified afterward
use the new language. To translate an older video intentionally, use a manual command or
copy it into `input` with a new filename.

For a manual run, select the language directly:

```powershell
localize-video `
  --input ".\input\source.mp4" `
  --target-lang Spanish `
  --voice-profile target_voice `
  --face-profile target_face `
  --subtitle-mode burn `
  --out ".\output\source.localized.es.mp4"
```

The chosen language must be supported by the configured translation, subtitle, and
voice providers. ElevenLabs' Multilingual v2 model supports a defined multilingual
set, and a cloned voice can retain an accent from its training recordings when speaking
another language. See ElevenLabs'
[current language list](https://elevenlabs.io/docs/help-center/other/what-languages-do-you-support)
before spending credits on a full video. Start with a short test clip because naturalness
and voice similarity can differ by language.

The MVP is deliberately strict about consent metadata. A run fails before touching
provider APIs unless both the selected voice and face profiles allow the requested
language and usage.

## Windows: download, locate, and use the project

You need Windows 10 or 11, Git, Python 3.11 or newer, and `ffmpeg`/`ffprobe`.
Open a **new PowerShell window** after installing them, then confirm they are available:

```powershell
git --version
py --version
ffmpeg -version
```

This repository is private. The GitHub account cloning it must be the owner or an
invited collaborator. Download it into your Windows user folder:

```powershell
Set-Location $HOME
git clone https://github.com/Lq1224/AI-video-auto-converter.git
Set-Location AI-video-auto-converter
```

With those commands, the project is normally located here:

```text
C:\Users\YOUR_WINDOWS_NAME\AI-video-auto-converter
```

To display its exact location and open it in File Explorer:

```powershell
Get-Location
explorer .
```

If you downloaded it earlier and cannot find it, search for
`AI-video-auto-converter` in File Explorer. If you followed the commands above, you
can return to it at any time with:

```powershell
Set-Location "$HOME\AI-video-auto-converter"
```

Create the Python environment and install the program:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
if (-not (Test-Path profiles.yaml)) { Copy-Item profiles.example.yaml profiles.yaml }
notepad .env
```

Add only your own provider API keys to `.env`. Configure `profiles.yaml` with
consented voice and face assets. Never put API keys, private recordings, or generated
videos into GitHub; `.env`, `input/`, `output/`, `runs/`, and local PVC recordings are
ignored by Git.

### Put authorized voice recordings in the private local folder

Only use recordings from a person who explicitly authorized voice cloning and the
intended languages. Never commit or upload those recordings to this GitHub repository.
From the project folder on Windows, create and open the private recording folder:

```powershell
New-Item -ItemType Directory -Force .\assets\voices\pvc\target_voice | Out-Null
explorer .\assets\voices\pvc\target_voice
```

Copy the authorized `.wav`, `.mp3`, `.m4a`, or `.mp4` recordings into that folder. For
example:

```text
C:\Users\YOUR_WINDOWS_NAME\AI-video-auto-converter\assets\voices\pvc\target_voice\sample-1.wav
```

The `assets/voices` folder and `profiles.yaml` are ignored by Git, so each user supplies
their own private recordings and consent settings locally. The Professional Voice
Cloning section below explains how to upload those local recordings to ElevenLabs and
activate the resulting voice ID.

### Put the authorized face image in the correct folder

Face swap needs one clear photo of the face that should appear in the generated video.
Use a face only when its owner has explicitly permitted this use. From the project
folder on Windows, create and open the face folder:

```powershell
New-Item -ItemType Directory -Force .\assets\faces | Out-Null
explorer .\assets\faces
```

Copy the authorized photo into the folder that opens and give it a simple name such as
`target_face.jpg`. The final location should be:

```text
C:\Users\YOUR_WINDOWS_NAME\AI-video-auto-converter\assets\faces\target_face.jpg
```

Do **not** put the face photo in `input`; that folder is only for source videos. Choose
a clear, well-lit, front-facing photo containing one unobstructed face. Then open
`profiles.yaml` and set both face-file paths under `face_profiles` to the relative path:

```yaml
face_profiles:
  target_face:
    provider: wavespeed
    provider_asset_id: "assets/faces/target_face.jpg"
    sample_path: "assets/faces/target_face.jpg"
    consent:
      source_sample_path: "assets/faces/target_face.jpg"
      provider_asset_id: "assets/faces/target_face.jpg"
```

Keep the other consent fields from `profiles.example.yaml`, fill them in truthfully,
and keep the indentation unchanged. The automatic watcher uses the `target_face`
profile by default.

### Automatically process a video

Install the silent folder watcher once:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install-watcher.ps1
```

Then use these folders:

```powershell
explorer .\input
explorer .\output
```

Copy a new video into `input`. Keep the computer awake and connected to the internet.
The watcher waits until the copy finishes, processes the video, and places
`VIDEO_NAME.localized.mp4` in `output` for English, or a language-coded name such as
`VIDEO_NAME.localized.es.mp4` for Spanish. Open **AI Video Localizer Status** from the
Windows desktop to see the current stage, a warning, or a failure. Under the default
best-effort policy, an unavailable optional face-render or lip-sync stage is recorded
and skipped so the closest valid result can still be published.

### Run one video manually

From the project folder, with `(.venv)` visible at the beginning of PowerShell:

```powershell
localize-video `
  --input ".\input\source.mp4" `
  --target-lang en `
  --voice-profile target_voice `
  --face-profile target_face `
  --subtitle-mode burn `
  --out ".\output\source.localized.mp4"
```

## iPhone or iPad (iOS/iPadOS)

The converter cannot run directly on an iPhone or iPad. It requires desktop Python,
`ffmpeg`, Demucs, local storage, and a continuously running watcher. Keep the Windows
computer above powered on, awake, connected to the internet, and running the watcher;
use iOS to send source videos to that computer and retrieve the results.

### Option 1: use the iOS Files app on the same private network

On Windows, share only the project's `input` and `output` folders with your password-
protected Windows account. Do not share the whole project because it contains private
configuration. Use this method only on a trusted home or work network—never enable
guest access or expose the Windows file-sharing ports directly to the internet.

On the iPhone or iPad:

1. Connect to the same private Wi-Fi network as the Windows computer.
2. Open **Files**, tap **Browse**, tap the **More (…)** button, and select
   **Connect to Server**.
3. Enter `smb://WINDOWS-COMPUTER-NAME` (or the computer's private IP address).
4. Choose **Registered User** and sign in with the Windows user name and password.
5. Open the shared `input` folder and copy the source video into it.
6. Wait for processing to finish, then open the shared `output` folder and save the
   generated localized MP4 back to the iPhone or iPad.

Apple documents the same **Files → Connect to Server** workflow in
[Transfer files from iPhone to a server or the cloud](https://support.apple.com/guide/iphone/iphe9aff429a/ios).

### Option 2: control the Windows computer from iOS

For live status and full control, enable Remote Desktop on a compatible Windows host,
install **Windows App** from the App Store on the iPhone or iPad, and then:

1. Open Windows App and allow local-network access when prompted.
2. Tap **+**, select **PC**, and enter the Windows computer name or private IP address.
3. Save the connection and sign in with the Windows account.
4. On the remote Windows desktop, use **AI Video Localizer Status** and its input/output
   folder buttons exactly as you would while sitting at the computer.

Microsoft's current instructions are in
[Connect to a remote PC with Windows App](https://learn.microsoft.com/windows-app/get-started-connect-devices-desktops-apps).
For access from outside the local network, use a properly configured VPN or Remote
Desktop gateway; do not forward the Remote Desktop port directly to the public internet.

## macOS: download, locate, and use the project

You need Git, Python 3.11 or newer, and `ffmpeg`/`ffprobe`. Open Terminal and
confirm that they are available:

```bash
git --version
python3 --version
ffmpeg -version
```

The repository is private, so the GitHub account cloning it must be the owner or an
invited collaborator. Download it into your Mac user folder:

```bash
cd ~
git clone https://github.com/Lq1224/AI-video-auto-converter.git
cd AI-video-auto-converter
```

With those commands, the project is normally located here:

```text
/Users/YOUR_MAC_NAME/AI-video-auto-converter
```

Display the exact location and open it in Finder:

```bash
pwd
open .
```

Return to the folder later with:

```bash
cd "$HOME/AI-video-auto-converter"
```

Create the Python environment and install the program:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[dev]"
test -f .env || cp .env.example .env
test -f profiles.yaml || cp profiles.example.yaml profiles.yaml
open -e .env
```

Add your provider API keys to `.env`. In `profiles.yaml`, replace any Windows-only
`C:\Users\...` sample paths with consented local Mac paths such as
`/Users/YOUR_MAC_NAME/path/to/asset`. Do not commit `.env`, private recordings, or
generated videos.

Open the video folders in Finder:

```bash
open input
open output
```

Process one video manually:

```bash
localize-video \
  --input "input/source.mp4" \
  --target-lang en \
  --voice-profile target_voice \
  --face-profile target_face \
  --subtitle-mode burn \
  --out "output/source.localized.mp4"
```

Process every new top-level video in `input` sequentially:

```bash
localize-video \
  --input input \
  --target-lang en \
  --voice-profile target_voice \
  --face-profile target_face \
  --subtitle-mode burn \
  --out output
```

For automatic processing while Terminal remains open, start the watcher **before**
copying a new video into `input`:

```bash
watch-video-folder \
  --project-root "$HOME/AI-video-auto-converter" \
  --input-dir input \
  --output-dir output \
  --runs-dir runs \
  --profiles profiles.yaml \
  --voice-profile target_voice \
  --face-profile target_face \
  --provider-mode real \
  --subtitle-mode burn
```

Keep that Terminal window open and keep the Mac awake and online. Press `Control-C`
to stop the watcher. The Windows desktop status shortcut is not installed on macOS;
open another Terminal window and follow the watcher log instead:

```bash
cd "$HOME/AI-video-auto-converter"
tail -f .video-localizer-watcher/watcher.log
```

## Linux installation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[dev]"
test -f .env || cp .env.example .env
test -f profiles.yaml || cp profiles.example.yaml profiles.yaml
```

You also need `ffmpeg` and `ffprobe` on `PATH`.

## Run

```bash
localize-video \
  --input source.mp4 \
  --target-lang en \
  --voice-profile target_voice \
  --face-profile target_face \
  --out output.mp4
```

By default, the output MP4 includes an English subtitle track and the run folder
also contains `subtitles.en.srt` and `subtitles.en.vtt`. Another target uses its code,
such as `subtitles.es.srt` and `subtitles.es.vtt`. Use
`--subtitle-mode none` to skip embedding subtitles, or `--subtitle-mode burn` to
render subtitles visibly into the video.

For the default `en` target, the real-provider workflow follows the exact
`output/newest.mp4` reference. Other selected languages retain the same consented voice,
background, subtitle-alignment, face/lip-sync, media-validation, and best-effort workflow,
while replacing the English-specific wording/accent requirement with the selected
language.
Its immutable fingerprint and recipe are recorded in `standards/newest.json`:

- the selected authorized Professional Voice Clone uses `eleven_multilingual_v2`, the saved
  seed/settings, and the reference's `mp3_44100_192` provider output quality;
- WaveSpeed Sync 3 uses that dry narration for lip synchronization;
- Demucs removes the original speech while retaining music and ambience;
- the retained background is mixed under the narration at `-3.5 dB`;
- the final stereo mix is normalized to `-19 LUFS` with a `-1.5 dB` true-peak limit;
- long Sync 3 jobs use safer 40-second sections and are smoothed at generated
  chunk seams before publication.

The `target_voice` profile also enables a pre-publish `newest` quality gate. A real
video is copied into `output/` only when all of these checks pass:

- the configured ElevenLabs Professional Voice Clone and consent asset IDs match;
- the exact `newest` model, output format, seed, voice settings, American English
  wording, and the selected voice's learned accent are used;
- every narration line stays inside its matching visual window at no more than `1.12x` tempo;
- the translation uses at least 82% of its natural timing budget, preventing excessive shortening;
- burned subtitle text and timestamps exactly match the generated narration;
- background music is preserved, and the configured face-render and Sync 3 tasks completed;
- Sync 3 uses `cut_off`, and any generated chunk seams were smoothed;
- the final file retains the source duration and resolution and contains valid video and audio.

Every run writes `quality-gate.json`. If a critical provider or identity/media check
fails, the run remains under `runs/{job_id}/` for diagnosis and is not published.
Best-effort checks can publish with clearly recorded warnings as described below.

Every run also creates `self-check.json` immediately and updates it after each
generation stage. It records the current stage, passed checks, best-effort warnings,
fatal failures, timestamps, and the published output. This provides an in-process
health check rather than waiting until the final quality gate.

If measured ElevenLabs audio is too long for a scene at the approved natural tempo,
the pipeline automatically rewrites only that overflowing English segment, preserves
its key facts, regenerates it with the selected cloned voice, and measures it again. It
makes at most three bounded repairs, records each `cloned_voice_repair_*` checkpoint, and reuses cached voice
segments that did not change.

These defaults are controlled by `LIP_SYNC_PROVIDER=wavespeed_sync3` and the
`PRESERVE_BACKGROUND_AUDIO`, `BACKGROUND_*`, and `FINAL_MIX_*` values in `.env`.
WaveSpeed uploads and task IDs are saved beside the render, so an interrupted
Sync 3 run resumes polling instead of submitting the same paid task again.

`LIP_SYNC_FAILURE_POLICY=skip` keeps automatic generation reliable when Sync 3
rejects otherwise valid edited footage. Sync 3 is still attempted once; after a
provider failure, the pipeline publishes the face-rendered video with the selected voice,
preserved background audio, and subtitles, records `lip-sync-fallback.json`, and
marks the missing generated lip-sync as a non-blocking quality warning. Other
`newest` quality checks remain blocking.

`GENERATION_FAILURE_POLICY=best_effort` extends that behavior to other optional
stages. The automatic watcher keeps every successful `newest` stage and can fall
back from background separation, face rendering, final mux input, or subtitle
embedding instead of discarding the whole localization. Every fallback is recorded
in the run report and its own `*-fallback.json` artifact. Authorized voice generation and
a valid final video/audio file remain mandatory; reference or consent mismatches are
never bypassed.

Subtitle generation defaults to `SUBTITLE_PROVIDER=elevenlabs`, which creates an
ElevenLabs dubbing job and downloads translated `SRT`/`WebVTT` transcripts from
ElevenLabs. By default, the final voice uses the selected ElevenLabs voice profile
as one generated narration track and fits it to the source duration, which avoids
overlapping dubbed segments when English takes longer to say than Chinese.
You can also pass `--subtitle-provider openai` to reuse the existing OpenAI
translation segments, or `--subtitle-provider speechmatics` for a dedicated
subtitle/translation API.

To ignore only very unclear speech, enable Whisper's timestamped confidence output:

```env
OPENAI_TRANSCRIBE_MODEL=whisper-1
OPENAI_TRANSCRIBE_RESPONSE_FORMAT=verbose_json
SKIP_UNCLEAR_SPEECH=true
```

Unclear intervals are omitted from English subtitles and muted in downloaded
ElevenLabs dubbing audio. The conservative thresholds can be adjusted with the
`UNCLEAR_SPEECH_*` values documented in `.env.example`.

Set `ELEVENLABS_DUBBING_TARGET_ACCENT=american` to request American English
pronunciation while keeping ElevenLabs voice cloning enabled for the source speaker.

## ElevenLabs Professional Voice Cloning

The project includes a resumable Professional Voice Clone (PVC) workflow. PVC requires
an ElevenLabs Creator plan or higher, explicit permission from the voice owner, and a
fresh spoken CAPTCHA recording made by that owner. Do not use a voice taken from a
video unless that person authorized professional cloning and localization.

For the best match, prepare roughly 30 minutes of clean recordings of one person with
consistent recording quality. Avoid background music, overlapping speakers, heavy
noise reduction, and clips where the voice is faint. The `--sample-language` value is
the language spoken in the training recordings, not the English output language.

Keep those files outside Git. A convenient private local location is
`assets/voices/pvc/target_voice/`. On Windows:

```powershell
New-Item -ItemType Directory -Force .\assets\voices\pvc\target_voice | Out-Null
explorer .\assets\voices\pvc\target_voice
```

On Mac:

```bash
mkdir -p assets/voices/pvc/target_voice
open assets/voices/pvc/target_voice
```

Create the remote PVC and its resumable local state:

```powershell
professional-voice-clone create `
  --profile target_voice `
  --name "My Professional Voice" `
  --sample-language zh `
  --owner-name "Voice Owner Name" `
  --owner-id "voice-owner-001" `
  --confirm-consent
```

Upload one or more authorized audio or video recordings:

```powershell
professional-voice-clone upload `
  --profile target_voice `
  --sample ".\assets\voices\pvc\target_voice\sample-1.wav" `
  --sample ".\assets\voices\pvc\target_voice\sample-2.mp3"
```

If recordings may contain other people, separate the speakers, export previews, listen
to every preview, and select only the authorized owner. The commands print the sample
and speaker IDs needed by the next command.

```powershell
professional-voice-clone separate --profile target_voice
professional-voice-clone export-speakers --profile target_voice
professional-voice-clone select `
  --profile target_voice `
  --speaker SAMPLE_ID=SPEAKER_ID
```

Download the verification image. The authorized owner must read every displayed line
and make a fresh recording; an extracted clip from an existing video is not valid.

```powershell
professional-voice-clone captcha --profile target_voice --out captcha.png
start captcha.png
professional-voice-clone verify `
  --profile target_voice `
  --recording "C:\path\to\fresh-captcha-recording.mp3" `
  --confirm-owner-recording
```

Start training and check it later. State is stored under `.voice-clones/`, so closing
the terminal does not lose the voice ID or workflow progress.

```powershell
professional-voice-clone train --profile target_voice --no-wait
professional-voice-clone status --profile target_voice
```

After status reports `fine_tuned`, activate the voice in `profiles.yaml`:

```powershell
professional-voice-clone activate --profile target_voice --profiles profiles.yaml
```

Activation makes future manual and automatic localization jobs synthesize English with
the trained PVC voice. It also prevents `ELEVENLABS_USE_DUBBING_AUDIO=true` from silently
replacing the selected PVC with an automatically chosen dubbing voice. The selected PVC
model defaults to `eleven_multilingual_v2` and is recorded in the profile for repeatable
runs.

`ELEVENLABS_DUBBING_TARGET_ACCENT=american` affects ElevenLabs automatic dubbing, but it
does not transform a PVC's learned accent. An `--accent-label american` value is only
catalog metadata. A Professional Voice Clone can improve speaker identity substantially,
but no cloning system can guarantee an exact match or a native American accent from
Chinese-only training recordings.

For an American-accent variant that preserves the original PVC, create a separate
[ElevenLabs Voice Remix](https://elevenlabs.io/docs/overview/capabilities/voice-remixing)
and place its voice ID in the profile. Profile metadata can set `target_accent`,
`language_code`, and `voice_settings`; the direct TTS adapter passes the configured
stability, similarity, style, speaker-boost, and speed values to ElevenLabs. Keeping
`localization_mode: profile_tts` ensures automatic jobs use the selected variant rather
than substituting automatic dubbing audio.

American English wording and a speaker's accent are separate controls. To keep the
voice owner's learned accent while using American English, keep the original PVC as
`provider_asset_id`, set `language_code: en` and `locale: en-US`, and have the translator
use US spelling, vocabulary, and phrasing. Do not use an American guide voice for this
variant because Voice Changer preserves the guide's accent and cadence.

For a native-American-accent variant instead, set the remixed voice as
`guide_voice_asset_id` and add a `voice_changer` block to the PVC profile. The pipeline
first creates the American guide performance, then converts it into the original
Professional Voice Clone with `eleven_multilingual_sts_v2`.

Manual verification is available only when ElevenLabs Support instructs you which
evidence files to provide:

```powershell
professional-voice-clone request-manual-verification `
  --profile target_voice `
  --evidence "C:\path\specified-by-support\evidence-file" `
  --confirm-support-instructions
```

For local development without provider keys:

```bash
localize-video \
  --input source.mp4 \
  --target-lang en \
  --voice-profile target_voice \
  --face-profile target_face \
  --profiles profiles.example.yaml \
  --provider-mode mock \
  --out output.mp4
```

Every run writes artifacts under `runs/{job_id}/`, including the extracted audio,
transcript JSON, translation JSON, generated voice, rendered video, final video,
`quality-gate.json`, and `report.json`.

## Batch Processing

Pass a directory to `--input` and a directory to `--out` to process every supported
video in that folder:

```bash
localize-video \
  --input input \
  --target-lang en \
  --voice-profile target_voice \
  --face-profile target_face \
  --subtitle-mode burn \
  --out output
```

Batch mode scans the top level of the input directory for `.avi`, `.m4v`, `.mkv`,
`.mov`, `.mp4`, and `.webm` files. Videos are processed sequentially to avoid API
rate spikes. An input named `example.mp4` is written as
`output/example.localized.mp4`.

Existing batch outputs are skipped by default, which avoids repeating paid API work.
Pass `--overwrite` to regenerate them. A failure in one video does not stop the
remaining videos; the command prints a completed/skipped/failed summary and exits
with a nonzero status if any video failed. Each processed video creates its own run
directory and incurs its own provider usage and costs.

Add `--dry-run` to the batch command first to preview every input/output mapping
without calling any providers. Remove `--dry-run` when the list looks correct.

## Automatic Windows Folder Watching

Windows can run a silent background watcher at sign-in. After it is installed, copy
a new video into `input/` and leave the original file there. The watcher waits for
the copy to finish, runs the real providers sequentially with burned subtitles, and
writes `<source-name>.localized.mp4` into `output/`.

For the configured `target_voice`, the watcher attempts the complete `newest` quality
standard above. A critical identity or invalid-media failure is shown as `failed`.
Under `GENERATION_FAILURE_POLICY=best_effort`, optional provider and quality problems
are shown as warnings and the closest valid video is still written to `output/`.

Install and start the watcher:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install-watcher.ps1
```

The installer also adds an **AI Video Localizer Status** launcher to the Windows
desktop. Open it at any time to see whether the watcher is running and whether the
latest video is waiting, processing, completed, or failed. The window refreshes
automatically, shows the live `self-check.json` stage while processing, and includes
buttons for the input folder, output folder, and log.
Closing the status window does not stop the background watcher.

The installer records videos already present in `input/` as a baseline, so enabling
the watcher does not repeat paid work for old files. Persistent status and logs are
stored under `.video-localizer-watcher/`. A completed or failed file is not retried
unless its contents change; this prevents a provider error from repeatedly consuming
credits. Processing is sequential, and the computer must remain awake and online.

Stop and remove the watcher with:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/uninstall-watcher.ps1
```

## Real Provider Notes

- OpenAI adapter uses audio transcription plus text translation.
- ElevenLabs adapter calls `POST /v1/text-to-speech/:voice_id`.
- HeyGen adapter uploads the generated audio to `POST /v3/assets`, creates an
  avatar video through `POST /v3/videos`, polls `GET /v3/videos/{video_id}`, then
  downloads the rendered MP4.

The HeyGen face profile `provider_asset_id` should be a previously consented
HeyGen avatar/photo-avatar/digital-twin ID. The ElevenLabs voice profile
`provider_asset_id` should be a consented voice ID.

For preserving the original video scene while changing only the face, set
`FACE_RENDER_PROVIDER=piapi`, add `PIAPI_API_KEY`, and point the face profile
`sample_path` at a consented target face image such as
`assets/faces/target_face.jpg`.

If your PiAPI plan cannot use their upload API, run `prepare-piapi-video`, upload
the generated MP4 and face image to public HTTPS URLs yourself, then set
`PIAPI_TARGET_VIDEO_URL` and `PIAPI_SWAP_IMAGE_URL` in `.env`.

For whole-video face swap without PiAPI's 600-frame chunk limit, set
`FACE_RENDER_PROVIDER=wavespeed`, add `WAVESPEED_API_KEY`, and run with
`--face-render-provider wavespeed`. The WaveSpeed adapter uploads the full source
video and target face image, creates one `video-face-swap` task, downloads the
single rendered MP4, then the existing pipeline muxes in the English audio and
subtitles.

For English mouth movement, add `SYNC_LABS_API_KEY`, set
`LIP_SYNC_PROVIDER=synclabs`, or pass `--lip-sync-provider synclabs`. The Sync
Labs stage runs after face swap and video stretching, then the pipeline burns
subtitles into the lip-synced output.
