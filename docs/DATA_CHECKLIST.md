# Before pushing a change

- `git status` shows no CSV, image, pickle or fit folder
- No absolute path, host name, institution-internal file name or participant identifier:
  `grep -rnE "/nas/|/home/|[A-Z]:[\\/]|[0-9]{6,}" .` returns only the eTIV constant and range, the
  synthetic brain volume and the pySuStaIn commit hash
- Config files with real paths are named `*.local.json`
