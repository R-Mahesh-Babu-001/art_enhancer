# Manga Forge

Manga Forge is a locked, local-first manga house-style converter. Every uploaded page is automatically semantically redrawn as modern digital seinen realism: believable anatomy, photorealistic environments, precise thin linework, smooth grayscale gradients, soft shadows, restrained digital textures, and cinematic slice-of-life composition. Speech bubbles, their original text, outlines, tails, and white interiors are protected and composited back from the source pixels.

## Fixed workflow

- One upload produces one fixed visual style; there are no alternative engines, prompts, presets, or style controls.
- A fixed DreamShaper image-to-image model and anime line-art ControlNet perform the semantic redraw while retaining page structure.
- Dialogue protection detects enclosed white speech/narration regions and restores their source pixels after rendering.
- Persistent local job history, before/after comparison, automatic processing, download, and upload validation.
- `ddg.py` provides the same single-style conversion from the command line.

The requested upstream sources are preserved under `vendor/neural-doodle` and `vendor/stable-diffusion`. They are reference code, not copied into the application runtime.

## Run

1. Copy `.env.example` to `.env`.
2. Start the project:

   ```powershell
   docker compose up --build -d
   ```

4. Open <http://127.0.0.1:7870>.

No user prompt or model-access token is required. The first conversion downloads the public fixed model weights into `models/huggingface`; later conversions use the persistent local cache.

## Batch command

With the web stack running:

```powershell
python ddg.py --content C:\art\page.png --output C:\art\output
```

## Operations

```powershell
docker compose ps
docker compose logs -f gpu-worker
docker compose restart gpu-worker
docker compose down
```

The browser UI is served on port 7870, leaving the existing Er0manga (7860) and DeepCreamPy (8080) services untouched.

## Architecture

```text
Browser :7870 -> Nginx/React -> /api -> FastAPI
                                         |-- persistent jobs in ./data
                                         `-- style worker -> fixed prompt-guided redraw
                                                          |-> line-art ControlNet structure
                                                          `-> dialogue-region pixel restore
```

The API and style worker share only the local `data` volume. The worker validates every requested path against that volume and serializes conversion jobs. Bubble pixels are restored after all artwork transformations so later processing cannot modify their text.

## Upstream compatibility notes

The original requested `alexjc/neural-doodle` and `CompVis/stable-diffusion` sources remain archived under `vendor/` for reference and license compliance, but neither is exposed as an alternative user-facing mode. The running product deliberately has one renderer and one output direction.
