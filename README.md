# Pastashrimps ZeroPruned oMLX Patcher

[Download v1.0.1 for macOS](https://github.com/pastashrimps/ZeroPruned-oMLX-Patcher/releases/download/v1.0.1/ZeroPruned-oMLX-Patcher-v1.0.1.zip) · [Checksums](https://github.com/pastashrimps/ZeroPruned-oMLX-Patcher/releases/download/v1.0.1/SHA256SUMS) · [Browse the source](https://github.com/pastashrimps/ZeroPruned-oMLX-Patcher/tree/v1.0.1)

If oMLX stops at `Received 182 parameters not in model` when you load ZeroPruned oQ4e, leave the weight files alone. Those parameters hold the packed experts and the draft model’s scales.

This patcher adds a reader for the three ZeroPruned releases of **NemoChonk Flash 422B A24B**. It builds a separate copy of [oMLX](https://github.com/jundot/omlx) from the app on your Mac. Double-clicking it leaves the installed app and your model files in place.

## Before you start

I tested on an **M5 Ultra with 256 GiB of unified memory**. The reader checks for a generation 17 Apple GPU and Metal. The patcher needs a local APFS volume, `/usr/bin/python3` and the macOS code signing tools. Keep the patcher on the same volume as oMLX.

| oMLX | What I checked |
| --- | --- |
| [0.8.9 (4515)](https://github.com/jundot/omlx/releases/tag/v0.8.9) | The server started from the patched app. All three configurations selected the reader with vision and MTP on and off. The Metal kernels matched the expected results on synthetic inputs. |
| 0.8.8 (4426) | The patch applied, the server started and all three configurations selected the reader. |
| 0.8.7 (4352) | All three models loaded, answered text and image prompts, and completed a throughput run with native MTP. |

The 0.8.8 and 0.8.9 checks stopped before loading model weights. The 0.8.7 runs peaked around 188–192 GiB. Load one model at a time.

## Run it

1. Download the ZIP above and extract it into a writable folder. Keep it outside the app bundle and your model library.
2. Double-click **ZeroPruned Patcher.command**. It reads `/Applications/oMLX.app`, checks the bundled libraries and the code it needs to edit, then signs and verifies a new copy.
3. Quit any running oMLX app and its server. Open the exact **oMLX.app** path printed in Terminal, under `Patched/`. The Dock may open the original.
4. Select the restored model directory in oMLX. Use **MLX VLM**. Leave **Trust Remote Code**, **Force mlx-lm** and **expert offload** off. For the setup I tested, enable vision and native Lightning MTP with adaptive depth up to 3.

The server log should show `ZeroPruned P64 ready`. With MTP on, the reader loads 36 target banks and one draft bank. If the original error comes back, check which app started the server.

**To switch back**, quit the patched app and open `/Applications/oMLX.app`. Both copies use the same oMLX profile, so changes to settings carry over.

## Supported models

The model repositories contain reconstruction archives. Follow **Restore and load** on the model card and run its verification step first. Select the finished folder in oMLX. The patcher supplies the reader, so you can skip the separate reader installation described on the model cards.

| ZeroPruned Vision-MTP release | Restored size |
| --- | ---: |
| [oQ4e](https://huggingface.co/pastashrimps/NemoChonk-Flash-422B-A24B-Uncensored-MLX-ZeroPruned-oQ4e-Vision-MTP#restore-and-load) | 199.86 GB |
| [MXFP4-8bit](https://huggingface.co/pastashrimps/NemoChonk-Flash-422B-A24B-Uncensored-MLX-ZeroPruned-MXFP4-8bit-Vision-MTP#restore-and-load) | 199.88 GB |
| [MXFP4-BF16](https://huggingface.co/pastashrimps/NemoChonk-Flash-422B-A24B-Uncensored-MLX-ZeroPruned-MXFP4-BF16-Vision-MTP#restore-and-load) | 202.65 GB |

Use the original restored files in a real directory. The reader checks release metadata, shard names, sizes, tensor shapes and packed scale data. It rejects extra code, links and unknown layouts. Use the model’s own restore tool for a full checksum check.

## After an oMLX update

Update the original app first, then run the patcher again. Each distinct build gets its own output folder. Running it twice on the same build verifies and reuses the existing copy.

**Upgrading from patcher 1.0.0?** Replace the command in your current patcher folder and keep `Patched/` where it is. Version 1.0.1 uses the same reader. It checks the oMLX version, build number and bundled MLX library versions against the receipt before reusing a copy. If they differ, start from a clean oMLX app and choose a fresh output folder.

If you updated the patched copy itself, the updater may have replaced the reader. Point the patcher at the updated app with `--source`. Run these examples from the extracted folder and substitute the actual app path.

```sh
# Check the default installation without building anything.
"./ZeroPruned Patcher.command" --check

# Build from an updated app in another location.
"./ZeroPruned Patcher.command" --source "/path/to/oMLX.app"

# Verify a patched copy.
"./ZeroPruned Patcher.command" --source "/path/to/patched/oMLX.app" --verify
```

If a check fails, keep using the last working copy. A release can change the loader, the MLX libraries or the app layout. Please include the oMLX version, build number, Mac chip and the exact error when reporting a problem. Remove local paths, tokens and private prompts from logs.

## What changes

[Hygaard’s work in oMLX #6626](https://github.com/jundot/omlx/pull/6626) packs eligible full-width experts in memory. ZeroPruned saves the packed weights and channel masks on disk, with scales stored in P64 blocks. This reader uses those blocks directly and keeps strict weight loading enabled.

The patcher makes targeted edits in a private copy, removes stale bytecode for the edited modules and adds a receipt at `Contents/Resources/ZeroPruned-Patch.json`. The result has a local ad hoc signature. It is an independent build and carries no upstream signing guarantee. Run the patcher as your normal user. It requires no downloads or administrator privileges.

The patcher runs offline. The resulting app retains oMLX’s networking and profile behavior. Automatic throughput and accuracy submissions are skipped for these ZeroPruned runs.

For an optional reversible exchange of two matching, stopped copies, see the [advanced notes](https://github.com/pastashrimps/ZeroPruned-oMLX-Patcher/blob/v1.0.1/docs/advanced.md). Normal use needs no exchange.

## License

The patcher and reader are under [Apache 2.0](https://github.com/pastashrimps/ZeroPruned-oMLX-Patcher/blob/v1.0.1/LICENSE). See [NOTICE](https://github.com/pastashrimps/ZeroPruned-oMLX-Patcher/blob/v1.0.1/NOTICE) for attribution. The app and model weights are distributed separately under their respective licenses.
