# Skyrim VR

Support for Skyrim VR 1.4.15 is **experimental** and off by default. A build with
`SNAN_VR` accepts it next to the versions in [Game versions](RUNTIME_SUPPORT.md).

```powershell
cmake --preset default -DSNAN_VR=ON
cmake --build --preset default --config Release
python -I -B scripts/check_plugin_query.py out/build/default/stage/Release/SKSE/Plugins/SkyrimNanite.dll --vr
```

Players need SKSEVR 2.0.12 and
[VR Address Library](https://www.nexusmods.com/skyrimspecialedition/mods/58101).

Distant objects, trees, grass and effects are drawn once for each eye. These stay
off whatever the INI says, see `Config::RestrictToStereoSurfaces`:

- the settings window, photo mode and debug views
- the 3D world map, water reflections and water horizon repair
- virtual terrain, active-cell submission and whitelist, and land surface detail
- ground, distant sun and overlapping shadows, and shadow batching
- grass reuse, predictive streaming, render scale below 1
- cell handoff smoothing, native depth ties and image fog matching
- ENB lighting
- masked software raster, the unified visibility buffer, streamed materials, GPU BVH
  culling and cluster shadow LOD

Edit `SkyrimNanite.ini` or `SkyrimNanite_Custom.ini` instead. A saved change applies
within a second or two. A newly visited world is built at the next start.

The log is `Documents\My Games\Skyrim VR\SKSE\SkyrimNanite.log`. Skyrim VR sorts the
official masters by file date, so the plugin writes the order it saw to
`SkyrimNanite-LoadedOrder.txt` in the same folder for the next build.

The log says "tested in game" for this version. That stands for the port of 0.2.7,
which was played in a headset. On 0.3.5 it only ran headless, and on 0.4.2 it has not
run in the game yet.
