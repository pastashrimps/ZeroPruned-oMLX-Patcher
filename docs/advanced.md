# Working with more than one oMLX build

## Check or build a copy

Run these examples in the folder containing the extracted command. Substitute the actual paths. The patcher uses your local oMLX bundle as its source. Only use a source you trust. A valid local signature alone cannot identify who supplied it.

```sh
"./ZeroPruned Patcher.command" --help
"./ZeroPruned Patcher.command" --check
"./ZeroPruned Patcher.command" --source "/path/to/original/oMLX.app" --output "/path/to/new/oMLX.app"
"./ZeroPruned Patcher.command" --source "/path/to/new/oMLX.app" --verify
```

The default destination is `Patched/<version>-<build>-<source id>/oMLX.app` next to the patcher. Use a local APFS volume, a real directory and a new destination. Leave the application outside your model directory. The Mac signs the copy locally after the edits. The patcher checks the signed resources, entitlements and patch receipt before moving the copy into place.

The compatibility checks cover the bundled Python 3.11 layout, MLX and MLX Metal 0.32.x, mlx-lm 0.32.x, mlx-vlm 0.8.x and the specific code being changed. An upstream release can change behavior without changing those interfaces. Try one short conversation before relying on a new build.

## Optional exchange

Most people can just open the patched app. The following command **changes which app occupies the original path**.

Quit both apps and their servers. Check that the two paths refer to the exact original and the copy built from that original. Both bundles must be named `oMLX.app` and be on the same APFS volume. Keep the other copy in a folder you will retain.

```sh
"./ZeroPruned Patcher.command" --source "/path/to/original/oMLX.app" --exchange-with "/path/to/patched/oMLX.app"
```

The two bundles trade places. The second path now holds your original. **Repeat the same command with the same paths to undo it**, before updating or moving either app. Keep the original for vendor updates. If macOS denies the exchange, leave the original in place and launch the separate copy. Do not use sudo.

Exchanging applications has no effect on settings. Both builds use the same oMLX profile and can write to it.

## Rebuild from source

Use a checkout of the release tag. Python 3.9 or later is sufficient for the builder and tests. They use only the standard library, require no models and never run oMLX.

```sh
python3 -B -m unittest discover -s tests -v
python3 -B build.py
```

The builder writes the executable, ZIP and ZIP checksum to `dist/`. Pass `--out` to use a fresh directory. The source of the launcher is `src/patcher.py.in`. The exact before/after edit pairs are in `src/edits.json`. The builder includes only the files listed in `src/reader-files.json`. It embeds the reader and edit pairs as compressed JSON. Compression libraries can produce different ZIP or command bytes, so the tests also verify the uncompressed payload digest.

A release check on a Mac should build and verify a fresh copy, check that a second run leaves it unchanged and exercise the exchange twice on a disposable pair. Keep test profiles separate and report model checks independently of patcher checks.
