# music-flash: the studio's optional "flash" music model

`shim.py` is the studio's adapter. `build/Dockerfile` builds the `studio-music-flash:0.1.2` image from
two upstream pieces that are **not** kept in this repository. Fetch them pinned before building:

- Source: https://github.com/ACE-Music/ACE-Music-V1-Flash at tag `v0.1.2` (commit `d51f48d`),
  checked out into `build/flash/`.
- Binary: that release's `acemusic-linux-x86_64.tar.gz`, sha256
  `6e7826040cf6b85bb810f7f261d9a38a6b4dfa59ba76ff07538d1d09a931f714`, with `acemusic` extracted to `build/bin/acemusic`.

```sh
git clone --branch v0.1.2 https://github.com/ACE-Music/ACE-Music-V1-Flash build/flash
# download the v0.1.2 release asset, check the sha256 above, then extract acemusic to build/bin/
docker build -t studio-music-flash:0.1.2 build
```

Upstream licence: Apache License 2.0 (see `LICENSE` in the upstream repository).
