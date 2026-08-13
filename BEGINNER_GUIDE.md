# AI Video Auto Converter: Beginner's Step-by-Step Guide

This guide is for people who have never used programming tools before. You do not
need to understand the code. Follow the section for your device, copy one command at
a time, and press **Enter** after each command.

Use these links to jump to the part you need:

- [Windows one-time setup](#4-windows-setup-for-a-complete-beginner)
- [Mac one-time setup](#5-mac-setup-for-a-complete-beginner)
- [iPhone and iPad use](#6-iphone-and-ipad-what-is-and-is-not-possible)
- [How to know it is working](#8-how-to-know-whether-a-video-is-working)
- [Common problems and fixes](#10-common-problems-and-simple-fixes)
- [Quick daily-use checklist](#12-quick-daily-use-checklist)

## 1. What this project does

AI Video Auto Converter changes a Chinese-speaking video into a localized video in the
language selected by the user. American English is the default, but the user can choose
another provider-supported language. After the one-time setup and watcher installation,
the normal workflow is:

```text
You copy a new video into input
              ↓
The watcher notices it and waits for the copy to finish
              ↓
The product automatically creates and checks the translated version
              ↓
The finished .localized.mp4 video appears in output
```

You do not need to type a processing command for every new video. On Windows, the
watcher can run silently in the background after sign-in. On Mac, it runs for as long
as its watcher Terminal window remains open.

> **The short version:** put a new video in `input`, leave the computer awake and
> online, wait for the status to finish, and take the translated video from `output`.

For each new Chinese-language video, the project can:

1. wait until the whole source video has finished copying;
2. listen to clear Chinese speech and turn it into written text;
3. translate that text into the language selected by the user;
4. create translated speech using the configured authorized cloned voice;
5. adjust narration timing toward a natural pace that fits the video;
6. remove the original speech while keeping background music and ambience;
7. add visible translated subtitles matching the translated narration;
8. try face rendering and lip synchronization when the providers accept the face;
9. check every major stage while it works;
10. skip a blocked optional face/lip stage when necessary instead of losing all other
    successful work; and
11. place the checked video in the `output` folder with `.localized.mp4` in its name.

For example, when automatic processing is correctly installed:

```text
input\my-video.mp4
```

automatically becomes:

```text
output\my-video.localized.mp4
```

That filename is used for the default English setting. Other languages include a code
so different versions do not overwrite each other. For example, Spanish becomes:

```text
output\my-video.localized.es.mp4
```

The Windows desktop status window shows whether the product is waiting, processing,
completed, completed with a warning, or failed. If you add several videos, the watcher
processes them one at a time.

Important: the watcher records videos already present when it is first installed as
old files, so it will not unexpectedly charge you for processing them. Install/start
the watcher first, then add a new video to `input`.

The project uses online services such as OpenAI, ElevenLabs, and WaveSpeed. These
services require accounts, secret API keys, internet access, and usually paid credit.
A long video can take a long time and can cost more than a short video.

Automatic does not mean offline, instant, or free. The computer must stay awake and
online. Voice, face, and lip-sync quality also depends on the source recording and
whether external providers accept the video.

Only clone or modify a person's voice or face when that person has clearly given you
permission. The project's consent checks do not replace your legal responsibility.

### Choosing the language you want

The project starts with American English. You can choose another language by changing
one setting. You may type either the short code or the normal language name:

| What you want | What you can enter |
| --- | --- |
| American English | `en` or `American English` |
| Spanish | `es` or `Spanish` |
| German | `de` or `German` |
| French | `fr` or `French` |
| Italian | `it` or `Italian` |
| Portuguese | `pt` or `Portuguese` |
| Japanese | `ja` or `Japanese` |
| Korean | `ko` or `Korean` |

For automatic generation, the choice is saved in `.env`. For example:

```text
TARGET_LANGUAGE=Spanish
```

The project changes that name to the standard code `es`. The selected voice and face
profiles must also say that the owner permitted Spanish. In `profiles.yaml`, the
`allowed_languages` line could look like this when the owner approved all three:

```yaml
allowed_languages: ["en", "es", "de"]
```

Both the selected voice profile and selected face profile need the chosen code. Do not
add a language without the owner's permission. The online translation, subtitle, and
voice services must also support it. Check ElevenLabs'
[current language list](https://elevenlabs.io/docs/help-center/other/what-languages-do-you-support)
and try a short video before paying to process a long one. A cloned voice may keep some
of the accent learned from its original recordings when it speaks another language.

After changing `TARGET_LANGUAGE`, restart the watcher. For safety, the watcher does not
automatically charge you again for unchanged videos it already knows. New or modified
videos use the new language. Use a manual command or a new filename when you intentionally
want another language version of an older video.

## 2. Unfamiliar words explained

You will see these words throughout the instructions:

- **GitHub:** a website that stores the project's code.
- **Repository (or repo):** the complete project stored on GitHub.
- **Clone:** download a working copy of the repository to your computer.
- **Project folder:** the downloaded `AI-video-auto-converter` folder.
- **File Explorer:** the Windows app used to browse files and folders.
- **Finder:** the Mac app used to browse files and folders.
- **PowerShell:** a Windows window where you type instructions called commands.
- **Terminal:** the equivalent command window on a Mac.
- **Command:** one line of text that tells the computer to do something. Do not type
  the surrounding ``` marks shown in this guide.
- **Python:** the programming system that runs this project.
- **Virtual environment (`.venv`):** a private Python installation used only by this
  project. It prevents the project's packages from interfering with other programs.
- **Package:** an extra piece of Python software used by the project.
- **FFmpeg:** software that reads, converts, combines, and checks audio/video files.
- **Demucs:** software that separates original speech from music and background sound.
- **API:** a way for this project to ask an online service to do work.
- **Provider:** an online service used by the project, such as ElevenLabs.
- **API key:** a secret password that lets the project use your provider account and
  its paid credit. Never send it to another person or publish it on GitHub.
- **`.env` file:** the private file where your API keys and provider settings live.
- **Profile:** the entry in `profiles.yaml` that identifies an approved voice or face
  and records the owner's consent.
- **Provider asset ID:** the ID of a voice or avatar inside a provider account. It is
  not the same as an API key.
- **Transcription:** turning spoken words into written text.
- **Translation:** changing the written Chinese meaning into the language chosen by the
  user.
- **Language code:** a short international label such as `en` for English, `es` for
  Spanish, `de` for German, or `fr` for French.
- **Voice clone:** a computer-generated voice based on recordings from a person who
  gave permission.
- **Face render:** a provider-generated version of the video's face.
- **Lip sync:** adjusting mouth movement so it better matches the new speech.
- **Burned subtitles:** subtitles permanently drawn onto the picture. Viewers do not
  need to turn them on.
- **Watcher:** the background helper that notices new videos in `input` and starts the
  project automatically.
- **Run (or job):** one attempt to process one video.
- **Best effort:** if an optional face or lip-sync service rejects a video, the project
  can skip that stage and still produce the closest valid result.
- **Warning:** a non-essential stage had a problem, but an output may still be made.
- **Failure:** a required stage could not finish, so the project cannot safely publish
  the final video.

## 3. Before you begin

Make sure you have all of the following:

- A Windows 10/11 computer or a supported Mac. An iPhone or iPad cannot run the
  converter by itself.
- A stable internet connection.
- Enough free storage for the source video, temporary files, and finished video. Keep
  several times the source video's file size free when possible.
- Permission to access this private GitHub repository. The owner must invite your
  GitHub account as a collaborator.
- Your own OpenAI, ElevenLabs, and WaveSpeed API keys and enough provider credit.
- A professional voice clone and face asset belonging to a person who gave explicit
  permission for this use.
- The computer connected to power and set to remain awake during processing.

Never use the project owner's private keys, recordings, voice ID, or face files. Each
user must configure their own authorized provider assets.

## 4. Windows setup for a complete beginner

### Step 1: install the three required tools

Install these programs from their official websites:

1. [Git for Windows](https://git-scm.com/install/windows) downloads the project.
2. [Python](https://www.python.org/downloads/windows/) runs the project. This project
   needs Python 3.11 or newer.
3. [FFmpeg](https://ffmpeg.org/download.html) processes the audio and video. On the
   FFmpeg page, use one of the linked ready-made Windows builds rather than downloading
   only the source code.

Use the normal/default installer choices. After installing all three, close any open
PowerShell windows so Windows can refresh its list of programs.

### Step 2: open PowerShell and check the tools

1. Click the Windows **Start** button.
2. Type `PowerShell`.
3. Open **Windows PowerShell** or **PowerShell**.
4. Paste these commands one at a time:

```powershell
git --version
py --version
ffmpeg -version
```

Success means each command prints a version number. For example, Python may print
`Python 3.13.14`. FFmpeg prints many lines; that is normal. If Windows says a command
"is not recognized," go to [Common problems](#10-common-problems-and-simple-fixes).

### Step 3: download the project

Paste these commands one at a time:

```powershell
Set-Location $HOME
git clone https://github.com/Lq1224/AI-video-auto-converter.git
Set-Location AI-video-auto-converter
```

If GitHub asks you to sign in, use the GitHub account that has access to the private
repository. A successful download ends without a red error and leaves PowerShell at a
location similar to:

```text
PS C:\Users\YOUR_WINDOWS_NAME\AI-video-auto-converter>
```

To see the exact project location and open it in File Explorer, run:

```powershell
Get-Location
explorer .
```

Do not move or rename files inside the project unless the instructions tell you to.

### Step 4: create the private Python environment

Run these commands one at a time from the project folder:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[dev]"
```

The installation can take several minutes. Lots of text is normal. It succeeds when
PowerShell returns to the prompt without a red error. After activation, the beginning
of the prompt should look similar to:

```text
(.venv) PS C:\Users\YOUR_WINDOWS_NAME\AI-video-auto-converter>
```

The `(.venv)` text means this project's private Python environment is active.

### Step 5: make your private settings files

Run:

```powershell
Copy-Item .env.example .env
if (-not (Test-Path profiles.yaml)) { Copy-Item profiles.example.yaml profiles.yaml }
notepad .env
```

Notepad opens the `.env` file. Find the empty lines for your services and paste your
own keys after the equals sign. Do not add spaces or quotation marks:

```text
OPENAI_API_KEY=your_own_openai_key
ELEVENLABS_API_KEY=your_own_elevenlabs_key
WAVESPEED_API_KEY=your_own_wavespeed_key
TARGET_LANGUAGE=en
```

The words above are examples, not working keys. Keep `TARGET_LANGUAGE=en` for American
English, or change it to a code/name such as `es` or `Spanish`. Save the file with
**File → Save**, and close Notepad. The `.env` file is deliberately excluded from
GitHub.

Other provider keys in `.env` are optional unless you change the project to use those
providers. The standard used by this repository expects OpenAI for speech/text,
ElevenLabs for the authorized voice, and WaveSpeed for face/lip processing.

### Step 6: configure the authorized voice and face

Open the profiles file:

```powershell
notepad profiles.yaml
```

First, put the authorized voice recordings in their private local folder. Run:

```powershell
New-Item -ItemType Directory -Force .\assets\voices\pvc\target_voice | Out-Null
explorer .\assets\voices\pvc\target_voice
```

Copy the authorized person's `.wav`, `.mp3`, `.m4a`, or `.mp4` recordings into the
folder that opens. Use recordings from one speaker, preferably about 30 minutes total,
with clear speech and little background noise. Only use them when the speaker explicitly
approved voice cloning and the intended languages. These recordings stay on the user's
computer: `assets\voices`, `profiles.yaml`, and `.env` are ignored by Git.

For example, the first recording may be located at:

```text
C:\Users\YOUR_WINDOWS_NAME\AI-video-auto-converter\assets\voices\pvc\target_voice\sample-1.wav
```

First, put the authorized face photo in the correct folder. Run:

```powershell
New-Item -ItemType Directory -Force .\assets\faces | Out-Null
explorer .\assets\faces
```

Windows opens the `assets\faces` folder inside the project. Copy the face photo into
that folder and rename it to something simple, for example `target_face.jpg`. Its full
location will normally be:

```text
C:\Users\YOUR_WINDOWS_NAME\AI-video-auto-converter\assets\faces\target_face.jpg
```

The face photo does not go in `input`; `input` is only for videos that need conversion.
Use one clear, well-lit, front-facing photo with one visible, unobstructed face. Only use
a photo when that person has explicitly permitted face swap and localization.

The file has a `voice_profiles` section and a `face_profiles` section. Replace example
values with your own authorized assets:

- `provider_asset_id` under the voice profile must be the voice ID copied from your
  ElevenLabs account. It is not the ElevenLabs API key.
- `sample_path` must point to the authorized local voice or face file.
- `owner_name` identifies the person who granted permission.
- `consent_timestamp` records when that permission was granted.
- `allowed_languages` must contain the selected language code. For example, it must
  contain `es` for Spanish. Update this in both the selected voice and face profiles.
- `allowed_usage` must permit the requested voice clone, localization, face render,
  and lip-sync work.

For the standard WaveSpeed face swap, the `target_face` part should point to the photo
you just copied. Keep all the consent lines from the example file and replace their
example details truthfully:

```yaml
face_profiles:
  target_face:
    provider: wavespeed
    provider_asset_id: "assets/faces/target_face.jpg"
    sample_path: "assets/faces/target_face.jpg"
    consent:
      owner_id: "person-001"
      owner_name: "Consenting Face Owner"
      consent_timestamp: "2026-08-13T00:00:00Z"
      allowed_languages: ["en"]
      allowed_usage: ["localization", "face_render", "lip_sync"]
      source_sample_path: "assets/faces/target_face.jpg"
      provider_asset_id: "assets/faces/target_face.jpg"
      expires_at: null
```

Change `consent_timestamp` to the real date and time of permission. Add another
language code only if the owner approved that language.

Keep the spaces at the beginning of each YAML line exactly as they are. YAML uses
indentation to understand which settings belong together. Save and close Notepad.

If the project owner already prepared `profiles.yaml` for an authorized person, do not
replace it with the example file. Ask the owner to confirm that the provider IDs still
exist in the accounts connected by your API keys.

If the voice has not been created in ElevenLabs yet, follow **ElevenLabs Professional
Voice Cloning** in the main README. Its upload command can use paths such as:

```powershell
professional-voice-clone upload `
  --profile target_voice `
  --sample ".\assets\voices\pvc\target_voice\sample-1.wav" `
  --sample ".\assets\voices\pvc\target_voice\sample-2.mp3"
```

### Step 7: install automatic processing

Do this before adding a new video to `input`:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install-watcher.ps1
```

Success prints these items:

- the watcher task was installed and started;
- the full `input` folder location;
- the full `output` folder location;
- the log location; and
- the location of **AI Video Localizer Status** on the desktop.

The installer remembers videos already in `input` as old files. That protects you from
accidentally paying to process them again. Therefore, install the watcher first and
then copy in a new video.

### Step 8: process a new video automatically

1. Run `explorer .\input` in PowerShell.
2. Copy one new `.mp4`, `.mov`, `.mkv`, or `.webm` video into the opened `input` folder.
3. Wait until Windows finishes copying the entire file.
4. Keep the computer awake, connected to power, and online.
5. Double-click **AI Video Localizer Status** on the desktop.
6. Wait for **Completed**, then click/open the output folder.

If the input is named `example.mp4`, the normal output name is:

```text
example.localized.mp4
```

That is the default-English name. Spanish produces `example.localized.es.mp4`, German
produces `example.localized.de.mp4`, and so on.

The output is stored here:

```text
C:\Users\YOUR_WINDOWS_NAME\AI-video-auto-converter\output
```

Do not keep adding duplicate copies while one video is processing. Some provider
stages cost money each time they are submitted.

### Step 9: daily Windows use after setup

You do not need to repeat the installation commands. Each day:

1. Turn on the Windows computer and connect it to power and the internet.
2. Put one new video in `AI-video-auto-converter\input`.
3. Open **AI Video Localizer Status**.
4. Wait for **Completed** or read the displayed warning/failure.
5. Collect the finished video from `AI-video-auto-converter\output`.

## 5. Mac setup for a complete beginner

The project can run on macOS, but the Windows scheduled watcher and desktop status
shortcut do not work on a Mac. On a Mac, keep the watcher running in Terminal.

### Step 1: open Terminal

1. Press **Command-Space** to open Spotlight.
2. Type `Terminal`.
3. Press **Return**.

### Step 2: install and check the required tools

You need Git, Python 3.11 or newer, and FFmpeg. A common Mac method is
[Homebrew](https://brew.sh/). Follow Homebrew's official installation instructions,
then run:

```bash
brew install git python ffmpeg
```

Check the installations:

```bash
git --version
python3 --version
ffmpeg -version
```

Each command should print a version. FFmpeg prints many lines; that is normal.

### Step 3: download and locate the project

Run one line at a time:

```bash
cd ~
git clone https://github.com/Lq1224/AI-video-auto-converter.git
cd AI-video-auto-converter
pwd
open .
```

`pwd` means "print working directory." It shows your exact location, normally:

```text
/Users/YOUR_MAC_NAME/AI-video-auto-converter
```

`open .` opens that same folder in Finder. The dot means "the folder I am currently
in."

### Step 4: install the Python project

Run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[dev]"
test -f .env || cp .env.example .env
test -f profiles.yaml || cp profiles.example.yaml profiles.yaml
```

When the environment is active, the prompt normally begins with `(.venv)`.

### Step 5: add keys and authorized profiles

Open the private key file:

```bash
open -e .env
```

Add your own `OPENAI_API_KEY`, `ELEVENLABS_API_KEY`, and `WAVESPEED_API_KEY`. Set
`TARGET_LANGUAGE=en` for American English or choose another code/name, save, and close
the editor. Never send or publish this file.

Open the profile file:

```bash
open -e profiles.yaml
```

Create and open the face folder in Finder:

```bash
mkdir -p assets/faces
open assets/faces
```

Create and open the private voice-recording folder too:

```bash
mkdir -p assets/voices/pvc/target_voice
open assets/voices/pvc/target_voice
```

Copy only authorized recordings into that folder. They remain local and are ignored by
Git. The voice profile may use a relative path such as
`assets/voices/pvc/target_voice/sample-1.wav`.

Copy the authorized face photo into that folder and name it `target_face.jpg`. In
`profiles.yaml`, use the same relative path shown in Windows Step 6:

```text
assets/faces/target_face.jpg
```

Follow the voice/face explanation in Windows Step 6. Windows paths such as
`C:\Users\...` do not work on a Mac. Replace them with Mac paths such as:

```text
/Users/YOUR_MAC_NAME/AI-video-auto-converter/assets/voices/authorized_voice.wav
```

### Step 6: start the Mac watcher

Start the watcher before copying in a new video:

```bash
watch-video-folder \
  --project-root "$HOME/AI-video-auto-converter" \
  --input-dir input \
  --output-dir output \
  --runs-dir runs \
  --profiles profiles.yaml \
  --voice-profile target_voice \
  --face-profile target_face \
  --target-lang es \
  --provider-mode real \
  --subtitle-mode burn
```

Keep this Terminal window open. Closing it or pressing **Control-C** stops the watcher.
In another Terminal window, open the folders with:

```bash
cd "$HOME/AI-video-auto-converter"
open input
open output
```

Copy a new video into `input` only after the watcher starts. The completed video appears
in `output`. English adds `.localized.mp4`; another language also adds its code, such as
`.localized.es.mp4` for Spanish.

To watch the Mac log in another Terminal window:

```bash
cd "$HOME/AI-video-auto-converter"
tail -f .video-localizer-watcher/watcher.log
```

Press **Control-C** to stop watching the log. This does not stop the converter running
in the first Terminal window.

## 6. iPhone and iPad: what is and is not possible

An iPhone or iPad cannot run this project directly. iOS does not provide the desktop
Python, FFmpeg, Demucs, continuous watcher, and provider workflow required by the
project. A Windows computer or Mac must do the actual work.

### Easiest method: use a cloud folder

This method is simple but requires someone to move the file on the computer:

1. On the iPhone/iPad, save the source video to iCloud Drive, OneDrive, Google Drive,
   or another trusted cloud folder.
2. On the Windows computer or Mac, download/copy that video into the project's `input`
   folder.
3. Wait for the computer to generate the result.
4. Copy the result from `output` back to the cloud folder.
5. On the iPhone/iPad, open the cloud app or Files app and save the result.

Never put `.env`, API keys, private voice recordings, or the entire project folder in
a public shared folder.

### More automatic method on the same private network

A Windows user can share only the `input` and `output` folders with a password-protected
Windows account. On the iPhone/iPad:

1. Connect to the same trusted Wi-Fi network as the Windows computer.
2. Open **Files**.
3. Tap **Browse**.
4. Tap the **More (…)** button.
5. Tap **Connect to Server**.
6. Enter `smb://WINDOWS-COMPUTER-NAME` or the computer's private IP address.
7. Choose **Registered User** and enter the Windows username and password.
8. Copy a new video into the shared `input` folder.
9. Later, open `output` and save the `.localized.mp4` file to the device.

Apple explains this feature in
[Transfer files from iPhone to a server or the cloud](https://support.apple.com/guide/iphone/iphe9aff429a/ios).
Use file sharing only on a trusted private network. Do not enable guest access or open
Windows file-sharing ports to the public internet.

### Control the Windows computer from iPhone/iPad

If the Windows edition supports Remote Desktop, install Microsoft's **Windows App**
from the App Store and connect to the computer. This lets you see the Windows desktop,
open **AI Video Localizer Status**, and move files as if you were sitting at the PC.
Microsoft's instructions are here:
[Connect to a remote PC with Windows App](https://learn.microsoft.com/windows-app/get-started-connect-devices-desktops-apps).

For remote access away from home/work, use a correctly configured VPN or Remote
Desktop gateway. Do not expose the Remote Desktop port directly to the internet.

## 7. What the project folders mean

```text
AI-video-auto-converter/
├── input/          Put new source videos here
├── output/         Collect completed localized videos here
├── runs/           Detailed files and reports for each processing attempt
├── assets/         Authorized local voice/face files (keep private)
├── scripts/        Helper programs, including the Windows watcher installer
├── .env            Private API keys (never publish this file)
├── profiles.yaml   Authorized voice/face IDs and consent information
└── README.md       Main technical project instructions
```

Folders beginning with a dot, such as `.venv`, may be hidden. You normally do not need
to open or change them.

## 8. How to know whether a video is working

On Windows, open **AI Video Localizer Status** from the desktop. On Mac, watch the
Terminal or the watcher log. Depending on the video, you may see stages similar to:

1. waiting for the input file to finish copying;
2. extracting and checking audio/video;
3. transcribing Chinese speech;
4. translating it into the selected language (American English is the default);
5. checking that important content was not skipped;
6. generating the authorized cloned voice;
7. separating and preserving music/background sound;
8. creating subtitles;
9. attempting face rendering;
10. attempting lip synchronization;
11. combining the final audio and video; and
12. running the final quality check.

These stages can pause while an online provider processes a paid task. An unchanged
status does not automatically mean it is broken. Long videos can take much longer.

Final meanings:

- **Completed:** the final file passed the required checks and is in `output`.
- **Completed with warnings:** the final video exists, but an optional stage such as
  face rendering or lip sync was skipped or could not be used.
- **Failed:** a required stage such as transcription, translation, authorized voice,
  or valid final media could not finish. Read the error before retrying.

The project stores the detailed report for each attempt under `runs`. A failed run is
kept there for diagnosis; it is not automatically published as a finished result.

## 9. Run one video manually when needed

Automatic watching is easiest for daily use. A manual command is useful for testing
or seeing errors directly.

On Windows, open PowerShell, then run:

```powershell
Set-Location "$HOME\AI-video-auto-converter"
.\.venv\Scripts\Activate.ps1
localize-video `
  --input ".\input\source.mp4" `
  --target-lang en `
  --voice-profile target_voice `
  --face-profile target_face `
  --subtitle-mode burn `
  --out ".\output\source.localized.mp4"
```

This example uses the default English setting. For Spanish, change
`--target-lang en` to `--target-lang Spanish` and change the output name to
`source.localized.es.mp4`. Use the matching language code for other languages.

Replace both occurrences of `source` with the real filename. Keep quotation marks
around names containing spaces or Chinese characters. The PowerShell backtick at the
end of a line means the command continues on the next line.

On Mac, the equivalent is:

```bash
cd "$HOME/AI-video-auto-converter"
source .venv/bin/activate
localize-video \
  --input "input/source.mp4" \
  --target-lang en \
  --voice-profile target_voice \
  --face-profile target_face \
  --subtitle-mode burn \
  --out "output/source.localized.mp4"
```

On Mac, make the same `--target-lang` and output-filename changes when choosing another
language.

The backslash at the end of a Mac line means the command continues on the next line.

## 10. Common problems and simple fixes

### `git` is not recognized

Git is missing or PowerShell/Terminal was open during installation. Install Git from
the official Git website, close the command window, open a new one, and run
`git --version` again.

### `python` or `py` is not recognized on Windows

Python is not installed correctly or Windows is opening the Microsoft Store shortcut.
Install Python from python.org, close and reopen PowerShell, then try:

```powershell
py --version
```

If `py` works, use `py -3 -m venv .venv` for the setup command. Do not continue with
the later installation commands until a real Python version is displayed.

### `source`, `cp`, or `open` is not recognized on Windows

Those are Mac commands. In Windows PowerShell use:

```powershell
.\.venv\Scripts\Activate.ps1
Copy-Item .env.example .env
notepad .env
```

### PowerShell says running scripts is disabled

First confirm you are activating only the `.venv` created inside this trusted project.
Then use a temporary policy for the current PowerShell window:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

This temporary change ends when that PowerShell window closes.

### `localize-video` is not recognized

You are probably outside the project environment, or installation did not finish.
Run:

```powershell
Set-Location "$HOME\AI-video-auto-converter"
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
localize-video --help
```

Success shows a help screen containing the available options.

### GitHub says repository not found

This repository is private. Confirm that:

- you signed in to the correct GitHub account;
- the repository owner invited that account; and
- you accepted the invitation.

### Git says the destination folder already exists

The project was probably downloaded earlier. Do not clone another copy on top of it.
Open the existing copy instead:

```powershell
Set-Location "$HOME\AI-video-auto-converter"
explorer .
```

If that command says the path does not exist, find `AI-video-auto-converter` in File
Explorer and use its actual location. Do not delete an existing project until you have
confirmed it does not contain private settings or work you still need.

### A video in `input` does not start

Check these items in order:

1. The watcher was installed before the video was added.
2. The file finished copying and is not still growing.
3. The computer is awake and connected to the internet.
4. **AI Video Localizer Status** says the watcher is running.
5. A file with the same expected localized name is not already in `output`—for example,
   `.localized.mp4` for English or `.localized.es.mp4` for Spanish.
6. The video extension is `.mp4`, `.mov`, `.mkv`, or `.webm`.

The Windows watcher treats files already present during installation as a baseline and
does not process them. To submit one of those intentionally, move it out of `input`,
wait, and then copy it back with a new filename. Remember that a new run can create new
provider charges.

### The status has not changed for a long time

Do not immediately add another copy of the video. A provider may still be working.
Open the status window and log, check the provider dashboard, and look for a saved task
ID or a clear timeout/error. Blind retries can submit the same paid work again.

### A provider reports insufficient credit

Add credit in that provider's official account dashboard. Confirm you added it to the
same account connected by the API key in `.env`. Retry only after the previous task is
clearly failed rather than still processing.

### Face rendering or lip sync is rejected

Some providers reject a video when the face is too small, hidden, turned away, absent
for part of the video, or outside a provider limit. The default best-effort policy can
skip an optional rejected face/lip-sync stage and preserve the other successful
`newest`-standard stages. A warning therefore may still produce a useful video.

### The output already exists

Batch processing skips existing outputs to prevent accidental repeat charges. Rename
or safely archive the existing output before intentionally generating another version.
Do not delete a good result until you have backed it up.

### The voice or face is the wrong person

Stop processing. Check that `.env` belongs to the expected provider accounts and that
`profiles.yaml` contains the correct authorized provider asset IDs. Never work around
the consent validation by using another person's asset.

## 11. Protect privacy and control costs

- Never publish `.env` or paste API keys into an issue, chat, screenshot, or video.
- Never commit private voice recordings, face files, source videos, finished videos,
  or `runs` diagnostics to GitHub.
- Use only consented voice and face assets.
- Start with a short test clip when changing providers or profiles.
- Watch provider dashboards for cost and task status.
- Do not resubmit a paid task just because the status has not changed recently.
- Back up good output videos before testing a new version.
- Revoke and replace an API key immediately if it is exposed.

## 12. Quick daily-use checklist

After the one-time setup is complete:

1. Turn on and keep the Windows computer or Mac awake and online.
2. Confirm the watcher is running.
3. Copy one new source video into `input`.
4. Watch the status; do not submit duplicate copies.
5. Wait for **Completed** or **Completed with warnings**.
6. Open `output` and play the entire result.
7. Check voice identity, natural pacing, content coverage, subtitle timing, background
   music, scene continuity, and lip sync before publishing it publicly.

For the project's advanced behavior and provider-specific options, return to the
[main README](README.md).
