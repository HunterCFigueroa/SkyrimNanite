"""Offline workflow tests. All instances, tools and installs are synthetic."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
from struct import pack
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import build_mo2_cache as workflow


def terrain_bytes(order=123, world=60, spacing=256, x=-4096, width=17, blank=False, height=32600):
    header = pack("<4sIQIIiiII", b"STHF", 1, order, world, spacing, x, 8192, width, 17)
    samples = pack("<H", 0 if blank else height) * (width * 17)
    return header + pack("<Q", workflow.xxh64(samples, workflow.xxh64(header))) + samples


def parents_bytes(order=123, world=60, plugin=b"example.esl", slots=(0, 0xfe005000),
                  parents=((0xabc, 0x3b, 1), (0xfe005abc, 0x3b, 0))):
    header = pack("<4sIQ3I", b"SPAR", 1, order, world, len(slots), len(parents))
    owners = b"".join(pack("<2I", slot, len(name)) + name
                      for slot, name in zip(slots, (b"skyrim.esm", plugin)))
    return header + owners + b"".join(pack("<3I", *record) for record in parents)


def source_table(path, order=123, world=60):
    name = b"foo.esp"
    stamp = pack("<5Q", 1, 2, 3, 4, 5)
    entry = pack("<I", len(name)) + name
    payload = pack("<I", 1) + entry + stamp + pack("<3I", 0, 0, 1) + entry + pack("<I", 0)
    digest = workflow.xxh64(pack("<I", world), order)
    bindings = workflow.profile_bindings(path)
    for field in (pack("<I", 1), name, stamp, bytes(4), bytes(4), pack("<I", 1), name, bytes(4), bindings):
        digest = workflow.xxh64(field, digest)
    return pack("<4sIQI", b"SSRC", 2, order, world) + payload + bindings + pack("<Q", digest)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        scratch = workflow.ROOT / "out"
        scratch.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.instance = self.root / "Test Instance"
        self.base = self.instance / "MODS"
        self.profile = self.base / "profiles/Test Profile"
        self.profile.mkdir(parents=True)
        (self.profile / "modlist.txt").write_text("+Existing\n", encoding="utf-8")
        (self.profile / "plugins.txt").write_bytes(b"*Foo.esp")
        (self.base / "mods/Existing").mkdir(parents=True)
        stock = self.instance / "Stock Game/Data"
        stock.mkdir(parents=True)
        (stock / "Skyrim.esm").write_bytes(b"esm")
        build = self.root / "out/build/default"
        self.build = build
        (build / "Release").mkdir(parents=True)
        for tool in ("snan_scan_world.exe", "snan_cook_world.exe", "snan_grass_lod.exe", "snan_add_season.exe"):
            (build / "Release" / tool).write_bytes(b"stub")
        plugin = build / "stage/Release" / workflow.PLUGIN
        (plugin / workflow.SHADERS).mkdir(parents=True)
        (plugin / "SkyrimNanite.dll").write_bytes(b"dll")
        self.ini = (b"\xef\xbb\xbf[SkyrimNanite]\r\n; EnableGrassLOD=false\r\n"
                    b"  EnableGrassLOD = false  ; private\r\n[Other]\r\nEnableGrassLOD=false\r\n")
        (plugin / "SkyrimNanite.ini").write_bytes(self.ini)
        (self.root / "src/viewer").mkdir(parents=True)
        for shader in workflow.REQUIRED_SHADERS:
            (plugin / workflow.SHADERS / shader).write_bytes(b"shader")
        self.args = ["--instance", str(self.instance), "--profile", self.profile.name, "--name", "[Test] Mod"]
        self.output = self.base / "mods/[Test] Mod"
        self.cook_exit = 0
        self.season_exit = 0
        self.world_version = 1
        self.grass = True
        self.lod = (pack("<4s3I3Q", b"SLOD", 1, 1, 1, 11, 12, 13) +
                    pack("<2I3f", 0, 1, 72, 23, 31) + bytes(348160))
        self.lod_exit = 0
        self.terrain = terrain_bytes()
        self.land_files = ("world.land", "land.satl")
        self.terrain_files = workflow.VIRTUAL_TERRAIN_FILES
        self.terrain_order = 123
        self.parents = None
        self.emittance = None
        self.animations = None
        self.fx = None
        self.object_tiles = {}
        self.city_files = {}
        self.ground_noise = None
        self.broken = False
        self.commands = []
        self.worlds_list = [
            {"form_id": "0000003C", "editor_id": "Tamriel", "owner_plugin": "skyrim.esm",
             "parent_world": "00000000", "parent_use_flags": 0, "flags": 0,
             "cells": 100, "land_cells": 90, "refs": 50000, "bounds": [-10, -10, 10, 10],
             "out_of_window": False, "lod_candidate": True},
            {"form_id": "04000800", "editor_id": "DLC2SolstheimWorld", "owner_plugin": "dragonborn.esm",
             "parent_world": "00000000", "parent_use_flags": 0, "flags": 0,
             "cells": 40, "land_cells": 35, "refs": 12000, "bounds": [0, 0, 20, 20],
             "out_of_window": False, "lod_candidate": True},
            {"form_id": "02001408", "editor_id": "DLC01SoulCairn", "owner_plugin": "dawnguard.esm",
             "parent_world": "00000000", "parent_use_flags": 0, "flags": 0,
             "cells": 12, "land_cells": 0, "refs": 800, "bounds": [-5, -5, 5, 5],
             "out_of_window": False, "lod_candidate": True},
            {"form_id": "0001A26F", "editor_id": "WhiterunWorld", "owner_plugin": "skyrim.esm",
             "parent_world": "0000003C", "parent_use_flags": 3, "flags": 0,
             "cells": 4, "land_cells": 0, "refs": 500, "bounds": [4, -1, 6, 0],
             "out_of_window": False, "lod_candidate": False},
        ]
        self.per_world_empty = set()
        self.per_world_no_grass = set()
        self.per_world_no_terrain = set()

    def tool(self, command, **kwargs):
        self.commands.append(command)
        if command[0].name == "snan_scan_world.exe":
            self.assertIn("--list-worlds", command)
            self.assertIn("--json", command)
            return subprocess.CompletedProcess(command, 0, stdout=json.dumps(self.worlds_list), stderr="")
        if command[0].name == "snan_grass_lod.exe":
            cache = command[1]
            self.assertEqual(cache, self.commands[-2][-1])
            self.assertTrue((cache / "grass.sgrs").is_file())
            self.assertTrue((cache / "diffuse.satl").is_file())
            self.assertFalse((cache / "grass.slod").exists())
            if self.lod is not None:
                (cache / "grass.slod").write_bytes(self.lod)
            return subprocess.CompletedProcess(command, self.lod_exit)
        if command[0].name == "snan_add_season.exe":
            _, cache, work, season = command
            self.assertTrue((cache / "meshes").is_dir() and (cache / "geometry.sidx").is_file())
            self.assertEqual(self.commands[-2][-1], work)
            self.assertFalse((work / "grass.slod").exists())
            (cache / season).mkdir()
            (cache / season / "world.swld").write_bytes(b"season" * 200000)
            return subprocess.CompletedProcess(command, self.season_exit)
        path = command[command.index("--out") + 1]
        self.assertEqual(command[0].name, "snan_cook_world.exe")
        self.assertEqual(command.count("--track-parents"), 1)
        self.assertNotIn("--swld", command)
        world_id = int(command[command.index("--world") + 1], 16) if "--world" in command else 60
        world_hex = f"{world_id:08X}"
        if world_hex in self.per_world_empty:
            header = pack("<4sIQ3I", b"SWLD", self.world_version, 123, world_id, 0, 0)
            (path / "world.swld").write_bytes(header)
            (path / "world.sman").write_bytes(pack("<4s2I", b"SMAN", 1, 0))
            return subprocess.CompletedProcess(command, 0)
        header = pack("<4sIQ3I", b"SWLD", self.world_version, 123, world_id, 2, 8)
        refs = 2 * (pack("<II", 0, 5) + b"x.nif") + bytes(5 * 84) + 3 * pack("<8xI72x", 1)
        snow = pack("<IIff", 1, 123, 70.0, 1.0) if self.world_version >= 2 else b""
        if self.world_version == 3:
            snow += pack("<3f", 0.6, 0.2, 200.0)
        self.assertFalse(list(path.iterdir()))
        (path / "world.swld").write_bytes(header + refs + snow)
        if self.parents is not None:
            (path / "world.spar").write_bytes(self.parents)
        if self.emittance is not None:
            (path / "world.semi").write_bytes(self.emittance)
        if self.animations is not None:
            (path / "world.sani").write_bytes(self.animations)
        if "--static-lights" in command:
            (path / "world.slit").write_bytes(pack("<4sIIQQI", b"SLIT", 1, world_id, 123, 14695981039346656037, 0))
        if self.fx is not None:
            (path / "world.sfx").write_bytes(self.fx)
        if "--city-buildings" in command:
            (path / "city-buildings.txt").write_text("City buildings: summary")
        relative = b"meshes/000000000000000f-rest.snan"
        (path / "meshes").mkdir()
        (path / relative.decode()).write_bytes(b"mesh")
        (path / "meshes/stale.recipe").write_bytes(b"recipe")
        (path / "meshes/unreferenced.snan").write_bytes(b"stray")
        row = pack("<I4Q3I", 0, 15, 0, 0, 4, 1, 1, len(relative)) + relative + bytes(12)
        tail = pack("<I", 3) + bytes(56) if self.cook_exit == 1 else row
        (path / "world.sman").write_bytes(pack("<4s2I", b"SMAN", 1, 2) + row + tail)
        if "--landscape-textures" in command:
            (path / "world.smtl").write_bytes(pack("<4sIQIIQ", b"SMTL", 1, 123, world_id, 0, workflow.xxh64(b"", 123)))
        (path / "world.ssrc").write_bytes(source_table(path, world=world_id))
        for kind, filename in enumerate(("diffuse.satl", "tamriel_normal.satl")):
            width = int(command[command.index("--atlas-size") + 1])
            data = pack("<4s5I", b"SATL", 2, width, kind, 1, 2) + bytes(2 * (4 + {128: 21872, 512: 349552}[width]))
            if not kind and "--native-city-lod" in command:
                native = path / "native-city"
                native.mkdir()
                for name, blob in self.city_files.items():
                    (native / name).write_bytes(blob)
                texture = b"textures\\lod\\wrbuildingslod01.dds"
                data = (data[:24] + pack("<II", 0, len(texture)) + texture +
                        bytes(349552) + b"x" * 349552)
            (path / filename).write_bytes(data[:-1] if self.broken else data)
        for filename in ("geometry.sidx", "diffuse.sidx", "normal.sidx", "unrelated.sidx"):
            (path / filename).write_bytes(b"index")
        if self.grass and world_hex not in self.per_world_no_grass:
            (path / "grass.sgrs").write_bytes(pack("<4s7I", b"SGRS", 2, 1, 3, 3, 1, 1, 0) + bytes(196))
        (path / "grass.slod").write_bytes(b"stale")
        if self.terrain is not None and world_hex not in self.per_world_no_terrain:
            terrain_payload = self.terrain if world_id == 60 else terrain_bytes(world=world_id)
            (path / "terrain.sthf").write_bytes(terrain_payload)
        if "--ground-noise" in command and self.ground_noise is not None:
            (path / "noise.dds").write_bytes(self.ground_noise)
        if "--land-surface" in command:
            for filename in self.land_files:
                (path / filename).write_bytes(b"test LAND payload")
        if "--virtual-terrain" in command:
            # Structural packaging fixtures. Native tests verify decoded samples.
            svt = pack("<4sIIIQII", b"SVT1", 2, world_id, 1, self.terrain_order, 4, 0)
            svm = pack("<4sIII4QIf", b"SVM1", 1, world_id, 1, self.terrain_order, 1, 2, 3, 0, 0.0)
            payload = (svt + bytes(48) + pack("<I", 1) + bytes(9),
                       svm + bytes(1160) + pack("<I", 1) + bytes(9),
                       *(pack("<4s5I", b"SATL", 2, 128, kind, 1, 1) + bytes(4 + 21872) for kind in (0, 1)))
            for filename, content in zip(workflow.VIRTUAL_TERRAIN_FILES, payload):
                if filename in self.terrain_files:
                    (path / filename).write_bytes(content)
        if "--stock-object-lod" in command and self.object_tiles:
            dest = path / "stock-objects"
            dest.mkdir()
            for leaf, data in self.object_tiles.items():
                (dest / leaf).write_bytes(data)
        return subprocess.CompletedProcess(command, self.cook_exit)

    def invoke(self, *extra):
        log = io.StringIO()
        with patch.object(workflow, "ROOT", self.root), patch.object(subprocess, "run", self.tool), \
                redirect_stdout(log), redirect_stderr(log):
            code = workflow.main(self.args + list(extra))
        self.log = log.getvalue()
        return code

    def make_kit(self):
        (self.build / "Release").rename(self.root / "tools")
        (self.build / "stage/Release").rename(self.root / "template")
        (self.root / "src/viewer").rmdir()
        (self.root / "src").rmdir()

    def test_release_shader_list_matches_sources(self):
        sources = (workflow.ROOT / "src/viewer/Shaders").glob("*.hlsl*")
        self.assertEqual(set(workflow.REQUIRED_SHADERS), {source.name for source in sources})

    def test_clean_mesh_tree_and_unexpected_files(self):
        source = self.root / "private"
        target = self.root / "cache"
        target.mkdir()
        folder = source / "meshes"
        folder.mkdir(parents=True)
        mesh = "meshes/0000000000000001.snan"
        (source / mesh).write_bytes(b"valid")
        with self.assertRaisesRegex(ValueError, "Invalid staged mesh"):
            workflow.stage_meshes(source, target, {mesh: 3})
        with self.assertRaisesRegex(ValueError, "Missing cooked mesh"):
            workflow.stage_meshes(source, target, {mesh: 5, "meshes/missing.snan": 1})
        workflow.stage_meshes(source, target, {mesh: 5})
        self.assertFalse(folder.exists())
        self.assertEqual((target / mesh).read_bytes(), b"valid")
        folder.mkdir()
        (source / mesh).write_bytes(b"valid")
        (folder / "stray.snan").write_bytes(b"skip")
        other = self.root / "other"
        other.mkdir()
        workflow.stage_meshes(source, other, {mesh: 5})
        self.assertEqual(list((other / "meshes").iterdir()), [other / mesh])

    def test_compact_cache_never_changes_existing_or_dry_run_folders(self):
        with self.assertRaises(ValueError):
            workflow.compress_new_folder(self.profile)
        with patch.object(workflow, "compress_new_folder", side_effect=ValueError("unsupported drive")) as enable:
            self.assertEqual(self.invoke("--compact", "--install", "--dry-run"), 0, self.log)
            enable.assert_not_called()
            self.assertEqual(self.invoke("--compact", "--install"), 1, self.log)
            self.assertIn("unsupported drive", self.log)
            self.assertFalse(self.output.exists())
            self.assertFalse(self.commands)

    @unittest.skipUnless(os.name == "nt", "NTFS compression is Windows-only")
    def test_compact_inheritance_survives_publication(self):
        probe = self.root / "probe"
        probe.mkdir()
        try:
            workflow.compress_new_folder(probe)
        except ValueError as error:
            self.skipTest(str(error))
        self.assertEqual(self.invoke("--compact", "--install"), 0, self.log)
        cache = self.output / workflow.CACHE
        mesh = next((cache / "meshes").glob("*.snan"))
        self.assertTrue(mesh.stat().st_file_attributes & stat.FILE_ATTRIBUTE_COMPRESSED)
        self.assertEqual(mesh.read_bytes(), b"mesh")
        self.assertTrue(json.loads((cache / "build.json").read_bytes())["compact_requested"])
        self.assertIn("--package", self.commands[0])

    def test_table_bound_to_profile_and_world_before_publication(self):
        original = self.tool

        def produce(command, **kwargs):
            result = original(command, **kwargs)
            if command[0].name == "snan_cook_world.exe":
                file = command[command.index("--out") + 1] / "world.ssrc"
                valid = file.read_bytes()
                if mutation == "missing":
                    file.unlink()
                elif mutation == "manifest":
                    (file.parent / "world.spar").write_bytes(b"unexpected")
                elif mutation == "order":
                    file.write_bytes(source_table(file.parent, 22))
                elif mutation == "short":
                    file.write_bytes(valid[:-1])
                elif mutation == "long":
                    file.write_bytes(valid + b"x")
                elif mutation == "changed":
                    file.write_bytes(valid[:50] + bytes([valid[50] ^ 1]) + valid[51:])
            return result

        self.tool = produce
        output = self.root / "out/mo2/[Test] Mod"
        for mutation in ("missing", "manifest", "order", "short", "long", "changed"):
            with self.subTest(invalid=mutation):
                self.assertNotEqual(self.invoke(), 0)
                self.assertFalse(output.exists())
        mutation = None
        self.assertEqual(self.invoke(), 0, self.log)
        cache = output / workflow.CACHE
        self.assertEqual((cache / "world.ssrc").read_bytes(), source_table(cache))
        self.assertEqual(json.loads((cache / "build.json").read_bytes())["profile_sources"]["full"], 1)

    def test_landscape_materials_are_bound_to_the_original_geometry(self):
        from test_city_house_cache import primary, string
        base = 0xfe123810
        diffuse, normal = b"textures\\field.dds", b"textures\\field_n.dds"
        original = self.tool
        key = (base, 0, 15, 0, 1, diffuse, normal)
        entry = pack("<IIQII272s272s", *key)

        def cook(command, **kwargs):
            self.assertIn("--landscape-textures", command)
            self.assertNotIn("--swld", command)
            result = original(command, **kwargs)
            work = command[-1]
            model = b"meshes\\landscape\\fixture.nif"
            models = bytes(4) + string(model) + bytes(4) + string(b"meshes\\other.nif")
            refs = primary(base=base) + primary(ref=0x902) + primary(ref=0x903, base=base)
            (work / "world.swld").write_bytes(pack("<4sIQ3I", b"SWLD", 1, 123, 60, 2, 3) + models + refs)
            for kind, path in enumerate(("diffuse.satl", "tamriel_normal.satl")):
                (work / path).write_bytes(pack("<4s5I", b"SATL", 2, 128, kind, 1, 2) +
                                          string(b"") + string((diffuse, normal)[kind]) + bytes(2 * 21872))
            data = pack("<4sIQIIQ", b"SMTL", 1, order, 60, len(body) // 568, workflow.xxh64(body, order)) + body
            (work / "world.smtl").write_bytes(data + trailing)
            (work / "world.ssrc").write_bytes(source_table(work))
            return result

        self.tool = cook
        order, body, trailing = 123, entry, b"x"
        self.assertNotEqual(self.invoke("--landscape-textures"), 0)
        trailing, order = b"", 124
        self.assertNotEqual(self.invoke("--landscape-textures"), 0)
        order = 123
        for change in ({0: 0x888}, {1: 1}, {2: 16}, {3: 1}, {4: 2}, {5: normal}, {6: normal + b"\0x"}):
            body = pack("<IIQII272s272s", *(change.get(i, field) for i, field in enumerate(key)))
            with self.subTest(change=change):
                self.assertNotEqual(self.invoke("--landscape-textures"), 0)
                self.assertIn("landscape", self.log.lower())
        body = entry * 2
        self.assertNotEqual(self.invoke("--landscape-textures"), 0)
        body = entry
        self.assertEqual(self.invoke("--landscape-textures"), 0, self.log)
        cache = self.root / "out/mo2/[Test] Mod" / workflow.CACHE
        self.assertEqual((cache / "world.smtl").read_bytes()[32:], entry)
        report = json.loads((cache / "build.json").read_bytes())
        self.assertEqual(report["landscape_textures"], dict(slots=1, bases=1, materials=1, meshes=1, placements=2))
        self.assertEqual(report["meshes"], 1)

    def test_high_detail_staged_kit_and_default_rebuild_are_independent(self):
        self.make_kit()
        ini = workflow.PLUGIN / "SkyrimNanite.ini"
        template = self.root / "template" / ini
        raw = self.ini.replace(b"[Other]", b"  opAquEdETAIL = 0  # detail\r\nGrassMaxDistance=36000\r\n"
                                           b"BenchmarkRun=0\r\n[Other]")
        template.write_bytes(raw)
        expected = (b"\xef\xbb\xbf[SkyrimNanite]\r\nDistantRenderScale=1.0\r\nErrorThresholdPx=2.0\r\n"
                    b"SceneDepthHiZ=true\r\nTerrainShadows=true\r\nENBLighting=true\r\nENBShading=true\r\nGroundShadows=true\r\nRepairWaterHorizon=true\r\n"
                    b"MatchImageFog=true\r\nPreserveNativeDepthTies=true\r\n; EnableGrassLOD=false\r\n  EnableGrassLOD = true  ; private\r\n"
                    b"  opAquEdETAIL = 2  # detail\r\nGrassMaxDistance=47000\r\nBenchmarkRun=0\r\n"
                    b"[Other]\r\nEnableGrassLOD=false\r\n")
        self.lod = self.lod[:8] + pack("<I", 2) + self.lod[12:]
        opt = ("--preset", "high-detail")
        profile = workflow.profile_hashes(self.profile)
        self.assertEqual(self.invoke(*opt, "--dry-run"), 0, self.log)
        for text in ("--atlas-size 512", "--grass-stride 3", "--layers 2", "NGIO", "ENBLighting=true"):
            self.assertIn(text, self.log)
        self.assertFalse(self.commands)
        self.assertFalse((self.root / "out/mo2").exists())
        self.assertEqual(self.invoke(*opt, "--install"), 0, self.log)
        cook, lod = self.commands
        self.assertIn("--city-buildings", cook)
        self.assertIn("--landscape-textures", cook)
        self.assertIn("--terrain-shadows", cook)
        self.assertNotIn("--swld", cook)
        self.assertEqual(lod[2:], ["--layers", "2"])
        self.assertEqual((self.output / ini).read_bytes(), expected)
        cache = self.output / workflow.CACHE
        report = json.loads((cache / "build.json").read_text())
        self.assertEqual(report["preset"], "high-detail")
        self.assertEqual(report["staged_settings"]["GrassMaxDistance"], "47000")
        for name in ("grass.sgrs", "grass.slod", "terrain.sthf", "normal.satl", "city-buildings.txt"):
            self.assertTrue((cache / name).is_file())
        self.grass = False
        self.assertEqual(self.invoke("--reuse-mod", str(self.output)), 0, self.log)
        new = self.root / "out/mo2/[Test] Mod"
        self.assertEqual((new / ini).read_bytes(), raw)
        self.assertNotIn("preset", json.loads((new / workflow.CACHE / "build.json").read_text()))
        self.assertEqual(self.commands[-1][self.commands[-1].index("--atlas-size") + 1], "128")
        self.assertEqual((self.output / ini).read_bytes(), expected)
        self.assertEqual(template.read_bytes(), raw)
        self.assertEqual(workflow.profile_hashes(self.profile), profile)

    def test_high_detail_rejects_conflicting_settings_and_ambiguous_templates(self):
        opt = ("--preset", "high-detail", "--dry-run")
        for option, value in (("--atlas-size", "128"), ("--grass-stride", "1"),
                              ("--grass-lod-layers", "4"), ("--preset", "unknown")):
            err = io.StringIO()
            with redirect_stderr(err), self.assertRaises(SystemExit) as stopped:
                workflow.main(self.args + list(opt) + [option, value])
            self.assertEqual(stopped.exception.code, 2)
            self.assertIn(option, err.getvalue())
        self.assertEqual(self.invoke(*opt, "--atlas-size", "512", "--grass-lod-layers", "2"), 0, self.log)
        template = self.build / "stage/Release" / workflow.PLUGIN / "SkyrimNanite.ini"
        invalid = b"[SkyrimNanite]\nOpaqueDetail=0\n  opaquedetail = 1\n"
        template.write_bytes(invalid)
        self.assertEqual(self.invoke(*opt), 1, self.log)
        self.assertIn("Duplicate OpaqueDetail", self.log)
        self.assertEqual(template.read_bytes(), invalid)
        self.assertFalse(self.commands)

    def test_high_detail_never_silently_drops_required_assets(self):
        original = self.tool
        def missing_normal(command, **kwargs):
            result = original(command, **kwargs)
            if command[0].name == "snan_cook_world.exe":
                (command[-1] / "tamriel_normal.satl").unlink()
            return result

        args = ("--preset", "high-detail", "--allow-partial", "--install")
        self.tool = missing_normal
        self.assertEqual(self.invoke(*args), 1, self.log)
        self.assertIn("normal atlas", self.log)
        self.tool = original
        self.grass = False
        self.assertEqual(self.invoke(*args), 1, self.log)
        self.assertIn("NGIO", self.log)
        self.grass = True
        self.lod = pack("<4s3I3Q", b"SLOD", 1, 2, 0, 11, 12, 13)
        self.assertEqual(self.invoke(*args), 1, self.log)
        self.assertIn("No eligible grass", self.log)
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.base.glob("snan-*")))

    def test_high_detail_original_grass_is_opt_in_and_never_masks_a_failed_bake(self):
        opt = ("--preset", "high-detail", "--allow-source-grass", "--install")
        empty = pack("<4s3I3Q", b"SLOD", 1, 2, 0, 11, 12, 13)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            workflow.main(self.args + ["--allow-source-grass"])
        for grass, code, payload in ((False, 0, empty), (True, 1, empty), (True, 0, empty[:-1])):
            self.grass, self.lod_exit, self.lod = grass, code, payload
            self.assertEqual(self.invoke(*opt, "--allow-partial"), 1, self.log)
            self.assertFalse(self.output.exists())
        self.lod = empty
        self.assertEqual(self.invoke(*opt), 0, self.log)
        self.assertIn("EnableGrassLOD=false", self.log)
        folder = self.output / workflow.CACHE
        report = json.loads((folder / "build.json").read_text())
        self.assertTrue(report["source_grass_fallback"])
        self.assertTrue(report["grass_lod_requested"])
        self.assertIsNone(report["grass_lod"])
        self.assertEqual(report["staged_settings"], dict(workflow.HIGH_DETAIL, EnableGrassLOD="false"))
        self.assertTrue((folder / "grass.sgrs").is_file())
        self.assertFalse((folder / "grass.slod").exists())
        self.assertIn("EnableGrassLOD=false", (self.output / workflow.PLUGIN / "SkyrimNanite.ini").read_text())

    def test_grass_fallback_preserves_eligible_proxies(self):
        self.lod = self.lod[:8] + pack("<I", 2) + self.lod[12:]
        self.assertEqual(self.invoke("--preset", "high-detail", "--allow-source-grass", "--install"), 0, self.log)
        folder = self.output / workflow.CACHE
        report = json.loads((folder / "build.json").read_text())
        self.assertFalse(report["source_grass_fallback"])
        self.assertEqual(report["staged_settings"]["EnableGrassLOD"], "true")
        self.assertTrue((folder / "grass.slod").is_file())

    def test_enable_parents_bound_to_the_new_world_only(self):
        self.parents = parents_bytes()
        self.assertEqual(self.invoke("--terrain-shadows", "--install"), 0, self.log)
        cache = self.output / workflow.CACHE
        self.assertEqual((cache / "world.spar").read_bytes(), self.parents)
        info = json.loads((cache / "build.json").read_text())["enable_parents"]
        self.assertEqual(info, dict(parents=2, owners=2, initially_disabled=1, world="0000003C",
                                    load_order_hash="000000000000007b", bytes=len(self.parents),
                                    sha256=hashlib.sha256(self.parents).hexdigest()))
        self.parents = None
        self.assertEqual(self.invoke("--terrain-shadows", "--reuse-mod", str(self.output)), 0, self.log)
        fresh = self.root / "out/mo2/[Test] Mod" / workflow.CACHE
        self.assertFalse((fresh / "world.spar").exists())
        self.assertIsNone(json.loads((fresh / "build.json").read_text())["enable_parents"])

    def test_emittance_catalog_optional_packaging(self):
        self.emittance = pack("<4sIQIII", b"SEMI", 1, 123, 60, 0, 0)
        self.assertEqual(self.invoke("--terrain-shadows", "--install"), 0, self.log)
        cache = self.output / workflow.CACHE
        self.assertEqual((cache / "world.semi").read_bytes(), self.emittance)
        self.emittance = None
        self.assertEqual(self.invoke("--terrain-shadows", "--reuse-mod", str(self.output)), 0, self.log)
        fresh = self.root / "out/mo2/[Test] Mod" / workflow.CACHE
        self.assertFalse((fresh / "world.semi").exists())

    def test_animation_catalog_optional_packaging(self):
        self.animations = pack("<4sIQII", b"SANI", 1, 123, 60, 0)
        self.assertEqual(self.invoke("--terrain-shadows", "--install"), 0, self.log)
        cache = self.output / workflow.CACHE
        self.assertEqual((cache / "world.sani").read_bytes(), self.animations)
        self.animations = None
        self.assertEqual(self.invoke("--terrain-shadows", "--reuse-mod", str(self.output)), 0, self.log)
        fresh = self.root / "out/mo2/[Test] Mod" / workflow.CACHE
        self.assertFalse((fresh / "world.sani").exists())

    def test_walk_experiment_does_not_require_wide_detail(self):
        self.make_kit()
        self.grass = False
        self.assertEqual(self.invoke("--walk-test", "--install"), 0, self.log)
        ini = (self.output / workflow.PLUGIN / "SkyrimNanite.ini").read_text()
        for key in ("WalkTrace", "SurfaceMasks", "ShadowOverlap", "CompactWorkBuffers", "StaticLights",
                    "ObjectHandoff", "DistantSunShadows", "NativeDetail"):
            self.assertIn(key + "=true", ini)
        self.assertNotIn("WideDetail=true", ini)
        self.assertTrue((self.output / workflow.CACHE / "world.slit").is_file())

    def test_static_lights_are_opt_in_for_each_new_cache(self):
        self.assertEqual(self.invoke("--static-lights", "--install"), 0, self.log)
        self.assertTrue((self.output / workflow.CACHE / "world.slit").is_file())
        self.assertIn(b"StaticLights=true", (self.output / workflow.PLUGIN / "SkyrimNanite.ini").read_bytes())
        self.assertEqual(self.invoke("--reuse-mod", str(self.output)), 0, self.log)
        fresh = self.root / "out/mo2/[Test] Mod" / workflow.CACHE
        self.assertFalse((fresh / "world.slit").exists())

    def test_fx_catalog_optional_packaging(self):
        self.fx = pack("<4sIQIQ", b"SFX1", 1, 123, 60, 0)
        self.assertEqual(self.invoke("--terrain-shadows", "--install"), 0, self.log)
        cache = self.output / workflow.CACHE
        self.assertEqual((cache / "world.sfx").read_bytes(), self.fx)
        self.fx = None
        self.assertEqual(self.invoke("--terrain-shadows", "--reuse-mod", str(self.output)), 0, self.log)
        fresh = self.root / "out/mo2/[Test] Mod" / workflow.CACHE
        self.assertFalse((fresh / "world.sfx").exists())

    def test_bad_parent_catalog_blocks_even_partial_publication(self):
        for value in (b"", parents_bytes()[:-1], parents_bytes() + b"extra", parents_bytes(order=1),
                      parents_bytes(world=1), parents_bytes(plugin=b"a/b.esp"), parents_bytes(plugin=b"E.esl"),
                      parents_bytes(plugin=b"skyrim.esm"), parents_bytes(slots=(0, 0xfe005001)),
                      parents_bytes(parents=((0xfe005abc, 0x3b, 2),)), parents_bytes(parents=((0xabc, 0x3b, 0),)),
                      parents_bytes(parents=((0xfe005abc, 0x3b, 0), (0xabc, 0x3b, 1)))):
            with self.subTest(value=value):
                self.parents = value
                self.assertEqual(self.invoke("--terrain-shadows", "--install", "--allow-partial"), 1, self.log)
                self.assertIn("world.spar", self.log)
                self.assertFalse(self.output.exists())

    def stock_fixture(self):
        archive = self.instance / "Stock Game/Data/Skyrim - Meshes1.bsa"
        archive.write_bytes(b"Archive fixture")
        self.object_tiles = {
            name: b"Gamebryo File Format, Version 20.2.0.7\n" + bytes(64) + name.encode()
            for name in ("tamriel.4.-8.-4.bto", "tamriel.16.0.0.bto", "tamriel.8.0.8.bto")}
        return hashlib.sha256(("\n".join(sorted(self.object_tiles)) + "\n").encode()).hexdigest()

    def test_stock_object_overwrite_is_checked_again_at_publication(self):
        self.make_kit()
        fixture = self.stock_fixture()
        content = hashlib.sha256("".join(
            f"{hashlib.sha256(b).hexdigest()}  {n}\n" for n, b in sorted(self.object_tiles.items())
        ).encode()).hexdigest()
        over = self.base / "overwrite" / workflow.STOCK_OBJECTS
        over.mkdir(parents=True)
        (over / "unrelated.bto").write_bytes(b"unrelated")
        conflict = over / "Tamriel.4.-8.-4.BTO"
        tool = self.tool

        def change_during_build(*args, **kwargs):
            result = tool(*args, **kwargs)
            conflict.write_bytes(b"other winner")
            return result

        with patch("audit_lod_profile.audit", return_value={"clean": True}), \
             patch.object(workflow, "STOCK_OBJECT_HASHES", {content}), \
             patch.object(workflow, "STOCK_OBJECT_GRID", fixture):
            self.assertEqual(self.invoke("--stock-object-lod", "--dry-run"), 0, self.log)
            self.assertIn("will prevent publication", self.log)
            with patch.object(self, "tool", change_during_build):
                self.assertEqual(self.invoke("--stock-object-lod", "--install", "--allow-partial"), 1, self.log)
            self.assertIn("overwrite would replace 1 stock object tile", self.log)
            self.assertFalse(self.output.exists())
            self.assertEqual(conflict.read_bytes(), b"other winner")
            conflict.unlink()
            self.assertEqual(self.invoke("--stock-object-lod", "--install"), 0, self.log)
        self.assertEqual((over / "unrelated.bto").read_bytes(), b"unrelated")

    def test_stock_object_lod_is_opt_in_and_published_outside_the_cache(self):
        self.make_kit()
        fixture = self.stock_fixture()
        content = hashlib.sha256("".join(
            f"{hashlib.sha256(b).hexdigest()}  {n}\n" for n, b in sorted(self.object_tiles.items())
        ).encode()).hexdigest()
        with patch("audit_lod_profile.audit", return_value={"clean": True}) as audit, \
             patch.object(workflow, "STOCK_OBJECT_HASHES", {content}), \
             patch.object(workflow, "STOCK_OBJECT_GRID", fixture):
            self.assertEqual(self.invoke("--stock-object-lod", "--dry-run"), 0, self.log)
            self.assertIn("--stock-object-lod", self.log)
            self.assertFalse(self.commands)
            self.assertEqual(self.invoke("--stock-object-lod", "--install"), 0, self.log)
            self.assertEqual(audit.call_count, 2)
        self.assertEqual(len(self.commands), 1)
        self.assertIn("--stock-object-lod", self.commands[0])
        published = self.output / workflow.STOCK_OBJECTS
        self.assertEqual({p.name: p.read_bytes() for p in published.iterdir()}, self.object_tiles)
        report = json.loads((self.output / workflow.CACHE / "build.json").read_bytes())
        self.assertEqual(report["stock_object_lod"]["grid_sha256"], fixture)
        self.assertEqual(report["stock_object_lod"]["content_sha256"], content)
        self.assertEqual(report["stock_object_lod"]["tiles"], 3)
        self.assertEqual(report["stock_object_lod"]["bytes"], sum(map(len, self.object_tiles.values())))
        self.assertEqual((self.instance / "Stock Game/Data/Skyrim - Meshes1.bsa").read_bytes(), b"Archive fixture")

    def test_ground_noise_goes_where_the_game_looks_for_it(self):
        self.make_kit()
        self.ground_noise = b"DDS " + pack("<4I", 124, 0x2100F, 1024, 1024) + bytes(108 + 5592404)
        self.assertEqual(self.invoke("--ground-noise", "--install"), 0, self.log)
        self.assertEqual((self.output / "textures/terrain/noise.dds").read_bytes(), self.ground_noise)
        report = json.loads((self.output / workflow.CACHE / "build.json").read_bytes())
        self.assertEqual(report["ground_noise_sha256"], hashlib.sha256(self.ground_noise).hexdigest())

    def test_ground_noise_may_be_absent_but_not_broken(self):
        self.make_kit()
        self.assertEqual(self.invoke("--ground-noise", "--install"), 0, self.log)
        self.assertIn("keeps its own brightness", self.log)
        self.assertFalse((self.output / "textures").exists())
        self.setUp()
        self.make_kit()
        self.ground_noise = b"DDS "
        self.assertEqual(self.invoke("--ground-noise", "--install"), 1)
        self.assertIn("Invalid distant ground noise", self.log)

    def test_native_city_requires_an_explicit_clean_city_build(self):
        self.make_kit()
        for flags in [(), ("--city-buildings", "--atlas-size", "512"),
                      ("--stock-object-lod", "--atlas-size", "512"),
                      ("--stock-object-lod", "--city-buildings")]:
            with self.subTest(flags=flags):
                self.assertEqual(self.invoke("--native-city-lod", *flags, "--dry-run"), 1)
                self.assertIn("--native-city-lod requires", self.log)
                self.assertFalse(self.commands)

    def test_native_city_installs_only_the_expected_gpu_chain_and_verified_normal(self):
        self.make_kit()
        grid = self.stock_fixture()
        digest = hashlib.sha256("".join(
            f"{hashlib.sha256(b).hexdigest()}  {n}\n" for n, b in sorted(self.object_tiles.items())
        ).encode()).hexdigest()
        diffuse = b"DDS " + b"a" * 128
        normal = b"DDS " + b"b" * 128
        self.city_files = {"wrbuildingslod01.registered": diffuse, "wrbuildingslod01_n.dds": normal}
        allowed = {(hashlib.sha256(diffuse).hexdigest(), hashlib.sha256(normal).hexdigest())}
        with patch("audit_lod_profile.audit", return_value={"clean": True}), \
             patch.object(workflow, "STOCK_OBJECT_HASHES", {digest}), \
             patch.object(workflow, "STOCK_OBJECT_GRID", grid), \
             patch.dict(workflow.CITY_SHEETS, {"wrbuildingslod01": allowed}):
            self.assertEqual(self.invoke("--native-city-lod", "--stock-object-lod", "--city-buildings",
                                         "--atlas-size", "512", "--install"), 0, self.log)
        self.assertIn("--native-city-lod", self.commands[0])
        target = self.output / "textures/lod"
        self.assertEqual({p.name for p in target.iterdir()}, {"wrbuildingslod01.dds", "wrbuildingslod01_n.dds"})
        self.assertEqual((target / "wrbuildingslod01_n.dds").read_bytes(), normal)
        data = (target / "wrbuildingslod01.dds").read_bytes()
        self.assertEqual(data[:32], pack("<4s7I", b"DDS ", 124, 0xA1007, 512, 512, 262144, 0, 10))
        self.assertEqual(data[84:88], b"DXT5")
        self.assertEqual(data[108:112], pack("<I", 0x401008))
        self.assertEqual(data[128:], b"x" * 349552)
        report = json.loads((self.output / workflow.CACHE / "build.json").read_bytes())["native_city_lod"]
        self.assertEqual(set(report), {"wrbuildingslod01"})
        self.assertTrue(report["wrbuildingslod01"]["registered"])
        self.assertEqual(report["wrbuildingslod01"]["diffuse_sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(report["wrbuildingslod01"]["bytes"], len(data) + len(normal))

    def test_native_city_skips_absent_pairs_and_rejects_partial_or_mixed_sources(self):
        args = SimpleNamespace(atlas_size=256, max_atlas_slices=4096)
        file = self.root / "diffuse.satl"
        stem = "wrbuildingslod01"
        raw, registered, n = stem + ".dds", stem + ".registered", stem + "_n.dds"
        path = ("textures\\lod\\" + raw).encode()
        stride = 87408
        header = pack("<4s7I", b"SATL", 2, 256, 0, 1, 2, 0, len(path)) + path
        file.write_bytes(header + bytes(stride * 2))
        source = self.root / "native-city"
        source.mkdir()
        target = self.root / "textures"
        stage = lambda: workflow.stage_native_city(source, file, self.root, args)
        d, normal = b"d" * 128, b"n" * 128
        allowed = {(hashlib.sha256(d).hexdigest(), hashlib.sha256(normal).hexdigest())}
        with patch.dict(workflow.CITY_SHEETS, {stem: allowed}):
            self.assertEqual(stage(), {})
            for items in ({n: normal}, {raw: d}, {registered: d, n: normal}, {raw: d, n: d},
                          {raw: d, n: normal, registered: d}, {raw: d, n: normal, "extra.dds": d}):
                for key, value in items.items():
                    (source / key).write_bytes(value)
                with self.assertRaises(ValueError):
                    stage()
                self.assertFalse(target.exists())
                for key in items:
                    (source / key).unlink()
            (source / n).write_bytes(normal)
            (source / raw).write_bytes(d)
            file.write_bytes(header.replace(b"lod01", b"lod02") + bytes(stride * 2))
            with self.assertRaisesRegex(ValueError, "Missing native city atlas entry"):
                stage()
            file.write_bytes(header + bytes(stride * 2))
            self.assertFalse(stage()[stem]["registered"])
            self.assertEqual((target / "lod" / raw).read_bytes(), d)

    def test_stock_object_lod_requires_clean_profile_and_stock_archive(self):
        with patch("audit_lod_profile.audit", return_value={"clean": False}) as audit:
            self.assertEqual(self.invoke("--stock-object-lod", "--install"), 1)
            audit.assert_not_called()
            self.stock_fixture()
            self.assertEqual(self.invoke("--stock-object-lod", "--allow-partial", "--install"), 1)
            audit.assert_called_once()
            self.assertIn("--require-clean", self.log)
        self.assertFalse(self.commands)
        self.assertFalse(self.output.exists())

    def test_missing_or_damaged_stock_tiles_never_publish_even_on_partial_cook(self):
        fixture = self.stock_fixture()
        good = self.object_tiles.copy()
        broken = dict(good)
        broken["tamriel.16.0.0.bto"] = b"invalid"
        generated = dict(good)
        generated["tamriel.16.0.0.bto"] += b"Data\\textures\\DynDOLOD\\LOD"
        for tiles in ({}, broken, generated, {"outside.esp": b""}, dict(list(good.items())[1:])):
            self.object_tiles = tiles
            with self.subTest(tiles=list(tiles)), patch("audit_lod_profile.audit", return_value={"clean": True}), \
                 patch.object(workflow, "STOCK_OBJECT_GRID", fixture):
                self.assertEqual(self.invoke("--stock-object-lod", "--terrain-shadows",
                                             "--install", "--allow-partial"), 1, self.log)
                self.assertFalse(self.output.exists())
        with patch("audit_lod_profile.audit", return_value={"clean": True}):
            self.object_tiles = good
            self.assertEqual(self.invoke("--stock-object-lod", "--install"), 1)
            self.assertIn("717-tile", self.log)
        self.assertFalse(self.output.exists())

    def test_stock_object_lod_off_needs_no_archive_or_audit(self):
        with patch("audit_lod_profile.audit", side_effect=AssertionError("unexpected audit")):
            self.assertEqual(self.invoke("--install"), 0, self.log)
        self.assertFalse((self.output / "meshes").exists())
        self.assertNotIn("--stock-object-lod", self.commands[-1])
        self.assertNotIn("stock_object_lod", json.loads((self.output / workflow.CACHE / "build.json").read_bytes()))

    def test_stock_grid_with_intact_headers_but_changed_contents_never_publishes(self):
        fixture = self.stock_fixture()
        self.object_tiles["tamriel.8.0.8.bto"] = self.object_tiles["tamriel.8.0.8.bto"][:-1]
        with patch("audit_lod_profile.audit", return_value={"clean": True}), \
             patch.object(workflow, "STOCK_OBJECT_GRID", fixture):
            self.assertEqual(self.invoke("--stock-object-lod", "--install", "--allow-partial"), 1, self.log)
        self.assertIn("Unverified stock object contents", self.log)
        self.assertFalse(self.output.exists())

    def test_virtual_terrain_requires_a_matching_complete_set(self):
        self.make_kit()
        self.grass = False
        for missing in workflow.VIRTUAL_TERRAIN_FILES:
            self.terrain_files = tuple(n for n in workflow.VIRTUAL_TERRAIN_FILES if n != missing)
            self.assertNotEqual(self.invoke("--virtual-terrain", "--allow-partial", "--install"), 0)
            self.assertIn("Missing virtual terrain sidecar", self.log)
            self.assertFalse(self.output.exists())
        self.terrain_files = workflow.VIRTUAL_TERRAIN_FILES
        self.terrain_order += 1
        self.assertNotEqual(self.invoke("--virtual-terrain", "--install"), 0)
        self.assertIn("Virtual terrain does not match", self.log)
        self.assertFalse(self.output.exists())

    def test_virtual_terrain_native_edge_framing(self):
        self.make_kit()
        self.grass = False
        self.assertEqual(self.invoke("--virtual-terrain", "--install"), 0, self.log)
        cache = self.output / workflow.CACHE
        args = SimpleNamespace(atlas_size=128)
        path = cache / "world.svm"
        v1 = path.read_bytes()
        self.assertEqual(workflow.inspect_virtual_terrain(cache, args)["cells"], 1)
        base = v1[:4] + pack("<I", 2) + v1[8:-8]
        for count in (0, 1, 128):
            path.write_bytes(base + pack("<I", count) + bytes(count * 8) + v1[-8:])
            self.assertEqual(workflow.inspect_virtual_terrain(cache, args)["cells"], 1)
        for count, entries in ((129, 129), (1, 0), (0, 1)):
            path.write_bytes(base + pack("<I", count) + bytes(entries * 8) + v1[-8:])
            with self.assertRaises(ValueError):
                workflow.inspect_virtual_terrain(cache, args)
        path.write_bytes(v1[:4] + pack("<I", 3) + v1[8:])
        with self.assertRaises(ValueError):
            workflow.inspect_virtual_terrain(cache, args)

    def test_virtual_terrain_is_independent_of_legacy_land_surface(self):
        self.make_kit()
        self.grass = False
        self.assertEqual(self.invoke("--virtual-terrain", "--install"), 0, self.log)
        self.assertIn("--terrain-shadows", self.commands[0])
        self.assertIn("--virtual-terrain", self.commands[0])
        self.assertNotIn("--land-surface", self.commands[0])
        cache = self.output / workflow.CACHE
        report = json.loads((cache / "build.json").read_text())
        self.assertFalse(report["land_surface"])
        self.assertEqual(report["virtual_terrain"]["cells"], 1)
        self.assertEqual(report["virtual_terrain"]["nodes"], 4)
        for name in workflow.VIRTUAL_TERRAIN_FILES:
            self.assertTrue((cache / name).is_file())
        self.assertEqual(report["staged_settings"]["VirtualTerrain"], "true")
        ini = workflow.PLUGIN / "SkyrimNanite.ini"
        self.assertIn("VirtualTerrain=true", (self.output / ini).read_text())
        self.assertEqual((self.root / "template" / ini).read_bytes(), self.ini)

    def test_grid_continuity_without_high_detail(self):
        self.make_kit()
        self.grass = False
        self.assertEqual(self.invoke("--grid-continuity", "--install"), 0, self.log)
        self.assertIn("--land-surface", self.commands[0])
        self.assertNotIn("--virtual-terrain", self.commands[0])
        self.assertIn("--terrain-shadows", self.commands[0])
        cache = self.output / workflow.CACHE
        report = json.loads((cache / "build.json").read_text())
        self.assertTrue(report["land_surface"])
        self.assertNotIn("preset", report)
        self.assertNotIn("WideDetail", report["staged_settings"])
        self.assertNotIn("PredictiveStreaming", report["staged_settings"])
        for filename in self.land_files:
            self.assertEqual((cache / filename).read_bytes(), b"test LAND payload")
        ini = workflow.PLUGIN / "SkyrimNanite.ini"
        for setting in ("NativeDetail", "SmoothCellHandoff", "ObjectHandoff", "DistantSunShadows", "TerrainShadows",
                        "SceneDepthHiZ", "RepairWaterHorizon", "SyncMainCopies", "LandSurface"):
            self.assertIn(setting + "=true", (self.output / ini).read_text())
        self.assertNotIn("uGridsToLoad", (self.output / ini).read_text())
        self.assertEqual((self.root / "template" / ini).read_bytes(), self.ini)
        self.assertEqual(self.invoke("--reuse-mod", str(self.output)), 0, self.log)
        fresh = self.root / "out/mo2/[Test] Mod"
        self.assertEqual((fresh / ini).read_bytes(), self.ini)
        for filename in self.land_files:
            self.assertFalse((fresh / workflow.CACHE / filename).exists())

    def test_wide_detail_includes_grid_continuity_without_changing_game_grid(self):
        self.make_kit()
        self.grass = False
        self.assertEqual(self.invoke("--wide-detail", "--install"), 0, self.log)
        self.assertIn("--land-surface", self.commands[0])
        self.assertIn("--terrain-shadows", self.commands[0])
        self.assertNotIn("--wide-detail", self.commands[0])
        report = json.loads((self.output / workflow.CACHE / "build.json").read_text())
        ini = workflow.PLUGIN / "SkyrimNanite.ini"
        text = (self.output / ini).read_text()
        for setting in ("WideDetail", "PredictiveStreaming", "NativeDetail", "LandSurface",
                        "SmoothCellHandoff", "ObjectHandoff", "DistantSunShadows"):
            self.assertEqual(report["staged_settings"][setting], "true")
            self.assertIn(setting + "=true", text)
        self.assertNotIn("uGridsToLoad", text)
        self.assertEqual((self.root / "template" / ini).read_bytes(), self.ini)

    def test_land_surface_requires_both_files_even_for_partial_cook(self):
        self.make_kit()
        for remaining in ((), ("world.land",), ("land.satl",)):
            self.land_files = remaining
            self.assertNotEqual(self.invoke("--land-surface", "--install", "--allow-partial"), 0)
            self.assertIn("Missing LAND sidecar", self.log)
            self.assertFalse(self.output.exists())

    def test_terrain_is_opt_in_and_runs_one_integrated_scan(self):
        self.make_kit()
        self.grass = False
        self.assertEqual(self.invoke("--terrain-shadows", "--dry-run"), 0, self.log)
        self.assertNotIn("snan_scan_world.exe", self.log)
        self.assertNotIn("--swld", self.log)
        self.assertIn("--terrain-shadows", self.log)
        self.assertFalse(self.commands)
        self.assertEqual(self.invoke("--terrain-shadows", "--install"), 0, self.log)
        self.assertEqual(len(self.commands), 1)
        self.assertEqual(self.commands[0][0].name, "snan_cook_world.exe")
        self.assertIn("--terrain-shadows", self.commands[0])
        self.assertNotIn("--swld", self.commands[0])
        cache = self.output / workflow.CACHE
        self.assertEqual((cache / "terrain.sthf").read_bytes(), self.terrain)
        self.assertFalse((cache / "city-buildings.txt").exists())
        info = json.loads((cache / "build.json").read_text())["terrain_shadows"]
        self.assertEqual(info["origin"], [-4096, 8192])
        self.assertEqual(info["load_order_hash"], "000000000000007b")
        self.assertEqual(info["world"], "0000003C")
        self.assertEqual(info["bytes"], len(self.terrain))
        ini = workflow.PLUGIN / "SkyrimNanite.ini"
        self.assertIn(b"TerrainShadows=true\r\n", (self.output / ini).read_bytes())
        self.assertEqual((self.root / "template" / ini).read_bytes(), self.ini)
        self.assertEqual(self.invoke("--reuse-mod", str(self.output)), 0, self.log)
        fresh = self.root / "out/mo2/[Test] Mod"
        self.assertFalse((fresh / workflow.CACHE / "terrain.sthf").exists())
        self.assertEqual((fresh / ini).read_bytes(), self.ini)
        self.assertEqual((cache / "terrain.sthf").read_bytes(), self.terrain)

    def test_mountain_shadows_require_the_matching_ground_grid(self):
        self.assertNotEqual(self.invoke("--mountain-shadows"), 0)
        self.assertIn("requires --terrain-shadows", self.log)
        original = self.tool

        def cook(command, **kwargs):
            self.assertIn("--mountain-shadows", command)
            self.assertIn("--terrain-shadows", command)
            result = original(command, **kwargs)
            (command[-1] / "mountains.sthf").write_bytes(casters)
            return result

        self.tool = cook
        checksum = int.from_bytes(self.terrain[40:48], "little")
        opts = ["--terrain-shadows", "--mountain-shadows", "--install"]
        for casters in [terrain_bytes(), terrain_bytes(checksum, height=32599),
                        terrain_bytes(checksum, x=0), terrain_bytes(checksum, width=18)]:
            self.assertNotEqual(self.invoke(*opts), 0)
            self.assertFalse(self.output.exists())
        casters = terrain_bytes(checksum, height=34123)
        self.assertEqual(self.invoke(*opts), 0, self.log)
        cache = self.output / workflow.CACHE
        self.assertEqual((cache / "terrain.sthf").read_bytes(), self.terrain)
        self.assertEqual((cache / "mountains.sthf").read_bytes(), casters)
        terrain = json.loads((cache / "build.json").read_bytes())["terrain_shadows"]
        self.assertEqual(terrain["mountains"]["land_checksum"], terrain["checksum"])
        self.assertEqual(terrain["mountains"]["raised_samples"], 17 * 17)

    def test_terrain_composes_with_city_grass_and_incremental_rebuild(self):
        self.world_version = 3
        self.assertEqual(self.invoke("--install"), 0, self.log)
        self.assertFalse((self.output / workflow.CACHE / "terrain.sthf").exists())
        self.commands.clear()
        self.assertEqual(self.invoke("--terrain-shadows", "--city-buildings", "--grass-lod",
                                     "--reuse-mod", str(self.output), "--fast-reuse"), 0, self.log)
        self.assertEqual(len(self.commands), 2)
        for option in ("--city-buildings", "--terrain-shadows", "--fast-reuse"):
            self.assertIn(option, self.commands[0])
        mod = self.root / "out/mo2/[Test] Mod"
        ini = (mod / workflow.PLUGIN / "SkyrimNanite.ini").read_bytes()
        self.assertIn(b"TerrainShadows=true", ini)
        self.assertIn(b"EnableGrassLOD = true", ini)
        for name in ("terrain.sthf", "city-buildings.txt", "grass.slod", "world.swld"):
            self.assertTrue((mod / workflow.CACHE / name).is_file())

    def test_terrain_invalid_or_missing_never_publishes_even_if_partial(self):
        self.cook_exit = 1
        good = self.terrain
        for data in (None, b"", good[:23], good[:-1], good + b"x", good[:-1] + b"\0",
                     terrain_bytes(world=61), terrain_bytes(order=321), terrain_bytes(spacing=128),
                     terrain_bytes(x=5), terrain_bytes(x=0x7fffff00), terrain_bytes(width=4098),
                     terrain_bytes(blank=True)):
            self.terrain = data
            self.assertEqual(self.invoke("--terrain-shadows", "--allow-partial", "--install"), 1, self.log)
            self.assertIn("terrain.sthf", self.log)
            self.assertFalse(self.output.exists())
            self.assertFalse(list(self.base.glob("snan-*")))
        self.assertEqual(workflow.xxh64(b"abc"), 0x44BC2CF5AD770999)
        self.assertEqual(workflow.xxh64(bytes(range(256))), 0x1FACBE8406CD904B)

    def test_native_grass_limit_stages_only_the_measured_profile(self):
        self.make_kit()
        ini = workflow.PLUGIN / "SkyrimNanite.ini"
        source = self.root / "template" / ini
        raw = self.ini.replace(b"[Other]", b"NativeGrassLimit=0\r\n[Other]")
        source.write_bytes(raw)
        flag = "--native-grass-limit"
        for value in ("-1", "256", "36000"):
            self.assertEqual(self.invoke(flag, value, "--dry-run"), 1, self.log)
        self.assertFalse(self.commands)
        self.grass = False
        self.assertEqual(self.invoke(flag, "14000", "--install"), 1, self.log)
        self.assertFalse(self.output.exists())
        self.grass = True
        self.assertEqual(self.invoke(flag, "14000", "--install"), 0, self.log)
        report = json.loads((self.output / workflow.CACHE / "build.json").read_text())
        self.assertEqual(report["staged_settings"], {"NativeGrassLimit": "14000"})
        self.assertEqual((self.output / ini).read_bytes(), raw.replace(b"Limit=0", b"Limit=14000"))
        self.assertEqual(source.read_bytes(), raw)
        self.assertEqual(self.invoke("--preset", "high-detail", flag, "36500", "--dry-run"), 0, self.log)
        self.assertIn("NativeGrassLimit=36500", self.log)
        self.assertEqual(self.invoke("--preset", "high-detail", "--dry-run"), 0, self.log)
        self.assertNotIn("NativeGrassLimit=36500", self.log)

    def test_native_grass_limit_fails_closed_for_incompatible_templates(self):
        self.make_kit()
        source = self.root / "template" / workflow.PLUGIN / "SkyrimNanite.ini"
        for key in (b"EnableDistantGrass=false", b"GrassMaxDistance=14000", b"GrassMaxDistance=nan",
                    b"GrassMaxDistance=bad", b"GrassMaxDistance=40000\r\nGrassMaxDistance=35000"):
            source.write_bytes(self.ini.replace(b"[Other]", key + b"\r\n[Other]"))
            self.assertEqual(self.invoke("--native-grass-limit", "14000", "--dry-run"), 1, self.log)
        self.assertFalse(self.commands)
        self.assertEqual(self.invoke("--native-grass-limit", "0", "--dry-run"), 0, self.log)

    def test_seasons_are_baked_against_the_new_world_and_added_to_it(self):
        self.assertEqual(self.invoke("--seasons", "win,aut", "--install"), 0, self.log)
        names = [c[0].name for c in self.commands]
        self.assertEqual(names, ["snan_cook_world.exe", "snan_cook_world.exe", "snan_add_season.exe",
                                 "snan_cook_world.exe", "snan_add_season.exe"])
        usual, winter, _, autumn, _ = self.commands
        self.assertNotIn("--season", usual)
        self.assertEqual(usual[usual.index("--grass-season") + 1], "sum")
        for command, season in ((winter, "win"), (autumn, "aut")):
            self.assertEqual(command[command.index("--season") + 1], season)
            self.assertNotIn("--grass-season", command)
            self.assertTrue(command[command.index("--reuse-cache") + 1].endswith("0000003C"))
        report = json.loads((self.output / workflow.CACHE / "build.json").read_text())
        self.assertEqual(report["seasons"]["win"], dict(placements=8, meshes=1, failed_meshes=0, failed_placements=0, megabytes=1))
        self.assertTrue((self.output / workflow.CACHE / "aut/world.swld").is_file())

    def test_seasons_reject_bad_lists_and_a_failed_season_publishes_nothing(self):
        for extra in (("--seasons", "winter"), ("--seasons", "win,win"), ("--seasons", ""), ("--seasons", "win", "--season", "aut")):
            with self.assertRaises(SystemExit):
                self.invoke(*extra)
        self.assertEqual(self.invoke("--seasons", "win", "--worldspace", "04000800"), 1, self.log)
        self.assertFalse(self.commands)
        self.season_exit = 1
        self.assertEqual(self.invoke("--seasons", "win", "--install"), 1)
        self.assertIn("Could not add season win", self.log)
        self.assertFalse(self.output.exists())

    def test_grass_lod_is_explicit_and_works_from_a_kit(self):
        self.make_kit()
        self.assertEqual(self.invoke("--grass-lod", "--dry-run"), 0, self.log)
        self.assertIn(str(self.root / "tools/snan_grass_lod.exe"), self.log)
        self.assertFalse(self.commands)
        self.assertEqual(self.invoke("--grass-lod", "--install"), 0, self.log)
        self.assertEqual(len(self.commands), 2)
        self.assertNotIn("--grass-lod", self.commands[0])
        self.assertEqual(self.commands[1][0], self.root / "tools/snan_grass_lod.exe")
        cache = self.output / workflow.CACHE
        self.assertEqual((cache / "grass.slod").read_bytes(), self.lod)
        report = json.loads((cache / "build.json").read_text())
        self.assertTrue(report["grass_lod_requested"])
        self.assertEqual(report["grass_lod"], dict(
            version=1, recipe=1, layers=4, meshes=1, bytes=len(self.lod), sgrs_id="000000000000000b",
            satl_id="000000000000000c", payload_id="000000000000000d",
            sha256=hashlib.sha256(self.lod).hexdigest()))
        ini = workflow.PLUGIN / "SkyrimNanite.ini"
        self.assertEqual((self.root / "template" / ini).read_bytes(), self.ini)
        self.assertEqual((self.output / ini).read_bytes(), self.ini.replace(b"= false", b"= true"))

        # Neither the prior companion nor a stray file in the work folder may leak into this build.
        self.assertEqual(self.invoke("--reuse-mod", str(self.output)), 0, self.log)
        new = self.root / "out/mo2/[Test] Mod"
        self.assertFalse((new / workflow.CACHE / "grass.slod").exists())
        self.assertEqual((new / ini).read_bytes(), self.ini)
        self.assertEqual(len(self.commands), 3)
        self.assertEqual((cache / "grass.slod").read_bytes(), self.lod)

    def test_grass_pair_recipe_must_match_requested_layer_count(self):
        self.assertEqual(self.invoke("--grass-lod-layers", "2"), 1, self.log)
        self.assertFalse(self.commands)
        self.assertEqual(self.invoke("--grass-lod", "--grass-lod-layers", "2", "--install"), 1)
        self.assertIn("grass.slod", self.log)
        self.assertFalse(self.output.exists())
        self.lod = self.lod[:8] + pack("<I", 2) + self.lod[12:]
        self.assertEqual(self.invoke("--grass-lod", "--install"), 1)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.invoke("--grass-lod", "--grass-lod-layers", "2", "--install"), 0, self.log)
        self.assertEqual(self.commands[-1][2:], ["--layers", "2"])
        metadata = json.loads((self.output / workflow.CACHE / "build.json").read_text())["grass_lod"]
        self.assertEqual((metadata["recipe"], metadata["layers"]), (2, 2))

    def test_grass_lod_requires_its_own_tool_only_when_requested(self):
        (self.build / "Release/snan_grass_lod.exe").unlink()
        self.assertEqual(self.invoke("--grass-lod"), 1)
        self.assertIn("snan_grass_lod.exe", self.log)
        self.assertFalse(self.commands)
        self.assertEqual(self.invoke(), 0, self.log)

    def test_grass_lod_missing_or_invalid_sources_stop_before_baking(self):
        self.grass = False
        self.assertEqual(self.invoke("--grass-lod", "--allow-partial", "--install"), 1)
        self.assertIn("No grass.sgrs", self.log)
        self.grass = True
        self.broken = True
        self.assertEqual(self.invoke("--grass-lod", "--install"), 1)
        self.assertIn("Incomplete atlas", self.log)
        self.assertEqual(len(self.commands), 2)
        self.assertFalse(self.output.exists())

    def test_grass_lod_bake_failures_never_publish(self):
        data = self.lod
        for status, content in ((1, data), (0, None), (0, data[:-1]), (0, b"WRNG" + data[4:]),
                                (0, data[:44] + pack("<I", 2) + data[48:]),
                                (0, data[:48] + pack("<f", float("nan")) + data[52:])):
            self.lod_exit, self.lod = status, content
            self.assertEqual(self.invoke("--grass-lod", "--install", "--allow-partial"), 1)
            self.assertIn("Grass LOD bake failed" if status else "grass.slod", self.log)
            self.assertFalse(self.output.exists())
            self.assertFalse(list(self.base.glob("snan-*")))

    def test_grass_lod_empty_companion_keeps_source(self):
        self.lod = pack("<4s3I3Q", b"SLOD", 1, 1, 0, 11, 12, 13)
        self.assertEqual(self.invoke("--city-buildings", "--grass-lod", "--install"), 0, self.log)
        self.assertIn("No eligible", self.log)
        cache = self.output / workflow.CACHE
        self.assertFalse((cache / "grass.slod").exists())
        self.assertTrue((cache / "grass.sgrs").exists())
        self.assertIsNone(json.loads((cache / "build.json").read_text())["grass_lod"])
        self.assertEqual((self.output / workflow.PLUGIN / "SkyrimNanite.ini").read_bytes(), self.ini)

    def test_ini_editor_inserts_missing_key_and_rejects_ambiguous_settings(self):
        path = self.root / "test.ini"
        path.write_bytes(b"[skyrimnanite]\n[Other]\n")
        workflow.set_plugin_bool(path, "EnableGrassLOD", True)
        self.assertEqual(path.read_bytes(), b"[skyrimnanite]\nEnableGrassLOD=true\n[Other]\n")
        for invalid in (b"[Other]\n", b"[SkyrimNanite]\n[SkyrimNanite]\n",
                        b"[SkyrimNanite]\nEnableGrassLOD=0\nenablegrasslod=1\n"):
            path.write_bytes(invalid)
            with self.assertRaises(ValueError):
                workflow.set_plugin_bool(path, "EnableGrassLOD", True)
            self.assertEqual(path.read_bytes(), invalid)

    def test_city_buildings_integrates_scan_and_packages_report(self):
        self.assertEqual(self.invoke("--city-buildings", "--install"), 0, self.log)
        self.assertEqual(len(self.commands), 1)
        self.assertNotIn("--swld", self.commands[0])
        self.assertIn("--city-buildings", self.commands[0])
        cache = self.output / workflow.CACHE
        self.assertIn("summary", (cache / "city-buildings.txt").read_text())
        self.assertIn("--city-buildings", json.loads((cache / "build.json").read_text())["cook_options"])

    def test_kit_no_sources_or_build_needed(self):
        self.make_kit()
        (self.root / "tools/snan_scan_world.exe").unlink()
        self.assertEqual(self.invoke("--dry-run"), 0, self.log)
        self.assertFalse(self.commands)
        self.assertIn(str(self.root / "tools/snan_cook_world.exe"), self.log)
        self.assertIn("--track-parents", self.log)
        self.assertNotIn("snan_scan_world.exe", self.log)
        self.assertNotIn("--swld", self.log)
        self.assertIn(str(self.root / "template" / workflow.PLUGIN), self.log)
        self.assertEqual(self.invoke(), 0, self.log)
        self.assertIn("Staged only", self.log)
        self.assertTrue(all(cmd[0].parent == self.root / "tools" for cmd in self.commands))
        stage = self.root / "out/mo2/[Test] Mod" / workflow.PLUGIN
        self.assertEqual({p.name for p in (stage / workflow.SHADERS).iterdir()}, set(workflow.REQUIRED_SHADERS))
        self.assertTrue((stage / "SkyrimNanite/Cache/0000003C/build.json").exists())
        self.assertFalse(self.output.exists())
        self.assertEqual(self.invoke("--install"), 0, self.log)
        self.assertIn("Refresh MO2", self.log)
        self.assertTrue((self.output / workflow.PLUGIN / "SkyrimNanite.dll").exists())

    def test_extracted_script_from_unrelated_working_directory(self):
        self.make_kit()
        script = self.root / "scripts/build_mo2_cache.py"
        script.parent.mkdir()
        shutil.copyfile(workflow.__file__, script)
        result = subprocess.run([sys.executable, "-B", str(script), *self.args, "--dry-run"],
                                cwd=self.profile, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(self.root / "tools/snan_cook_world.exe"), result.stdout)
        self.assertIn(str(self.root / "out/mo2/[Test] Mod"), result.stdout)
        self.assertFalse((self.root / "out/mo2").exists())
        self.assertFalse((self.profile / "out").exists())

    def test_incomplete_kit_fails_before_scanning(self):
        self.make_kit()
        for file in (self.root / "tools/snan_cook_world.exe",
                     self.root / "template" / workflow.PLUGIN / "SkyrimNanite.ini",
                     self.root / "template" / workflow.PLUGIN / workflow.SHADERS / "NaniteDraw.hlsl"):
            data = file.read_bytes()
            file.write_bytes(b"")
            self.assertEqual(self.invoke("--install", "--allow-partial"), 1)
            self.assertIn(str(file), self.log)
            self.assertIn("Extract the entire", self.log)
            file.write_bytes(data)
        self.assertFalse(self.commands)
        self.assertFalse(self.output.exists())

    def test_explicit_cmake_path_and_no_mixed_kits(self):
        (self.root / "template").mkdir()
        self.assertEqual(self.invoke("--dry-run"), 1)
        self.assertEqual(self.invoke("--dry-run", "--build-dir", str(self.build)), 0, self.log)
        self.assertIn(str(self.build / "Release"), self.log)

    def test_profile_discovery(self):
        self.args = ["--instance", str(self.instance), "--list-profiles"]
        (self.base / "profiles/Another Profile").mkdir()
        self.assertEqual(self.invoke(), 0, self.log)
        self.assertIn('--profile "Test Profile"', self.log)
        self.assertIn('--profile "Another Profile"', self.log)
        self.assertFalse(self.commands)
        self.assertFalse((self.root / "out/mo2").exists())

    def test_setup_errors_include_next_step(self):
        for extra, message in [(("--instance", str(self.profile)), "--instance"),
                               (("--profile", "Missing"), "--list-profiles"),
                               (("--stock-data", str(self.root)), "--stock-data")]:
            self.assertEqual(self.invoke(*extra), 1)
            self.assertIn(message, self.log)
        (self.profile / "plugins.txt").unlink()
        self.assertEqual(self.invoke("--install"), 1)
        self.assertIn("plugins.txt", self.log)
        self.assertIn("save the mod list", self.log)
        self.assertFalse(self.commands)
        self.assertFalse(self.output.exists())

    def test_integrated_scan_failure_never_installs(self):
        def failed_scan(command, **kwargs):
            self.commands.append(command)
            return subprocess.CompletedProcess(command, 2)

        self.tool = failed_scan
        self.assertEqual(self.invoke("--install", "--allow-partial"), 1)
        self.assertIn("Cook failed with exit code 2", self.log)
        self.assertEqual(len(self.commands), 1)
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.base.glob("snan-*")))

    def test_dry_run_and_layouts(self):
        self.assertEqual(self.invoke("--dry-run", "--install"), 0, self.log)
        self.assertIn(str(self.base), self.log)
        self.base.rename(self.instance / "old")
        for folder in ("mods", "profiles"):
            (self.instance / "old" / folder).rename(self.instance / folder)
        self.assertEqual(self.invoke("--dry-run"), 0, self.log)
        self.assertNotIn(str(self.base), self.log)
        self.assertFalse(self.commands)
        self.assertFalse((self.root / "out/mo2").exists())

    def test_projected_snow_requires_clear_profile_and_valid_color(self):
        prefs = self.profile / "SkyrimPrefs.ini"
        self.assertIsNone(workflow.projected_snow_prefs(self.profile))
        for bad in ("[Other]\nbEnableImprovedSnow=0", "[Display]\nbEnableImprovedSnow=1",
                    "[Display]\nbEnableImprovedSnow=0\nbEnableImprovedSnow=1",
                    "[DEFAULT]\nbEnableImprovedSnow=0\n[Display]", "[Display]\nbEnableImprovedSnow=?"):
            prefs.write_text(bad, encoding="utf-8")
            self.assertIsNone(workflow.projected_snow_prefs(self.profile))
        prefs.write_bytes(b"\xef\xbb\xbf[display]\n bEnableImprovedSnow = 0 ; local\n")
        self.assertEqual(workflow.projected_snow_prefs(self.profile), hashlib.sha256(prefs.read_bytes()).hexdigest())
        original = self.tool
        color = bytes((151, 162, 178, 255))
        noise = b"textures\\effects\\projectednoise.dds"
        source, stored = noise, color

        def cook(command, **kwargs):
            result = original(command, **kwargs)
            work = command[-1]
            (work / "diffuse.satl").write_bytes(pack("<4s5I", b"SATL", 2, 128, 0, 1, 2) +
                                               pack("<II", 0, len(source)) + source + bytes(2 * 21872))
            seed = workflow.xxh64(color, 123)
            (work / "world.smtl").write_bytes(pack("<4sIQIIQ", b"SMTL", 2, 123, 60, 0,
                                                   workflow.xxh64(b"", seed)) + stored)
            (work / "world.ssrc").write_bytes(source_table(work))
            return result

        self.tool = cook
        self.world_version = 1
        self.assertNotEqual(self.invoke("--landscape-textures"), 0)
        self.assertIn("without snow", self.log)
        self.world_version = 3
        source = b"textures\\other.dds"
        self.assertNotEqual(self.invoke("--landscape-textures"), 0)
        self.assertIn("missing noise", self.log)
        source, stored = noise, bytes((157, 162, 178, 255))
        self.assertNotEqual(self.invoke("--landscape-textures"), 0)
        self.assertIn("checksum", self.log)
        stored = color
        prefs.write_text("[Display]\nbEnableImprovedSnow=1", encoding="utf-8")
        # The snow layer keeps its own texture whichever way the profile sets improved snow.
        self.assertEqual(self.invoke("--landscape-textures", "--name", "Improved snow"), 0, self.log)
        self.assertNotIn("--projected-snow", self.commands[-1])
        prefs.write_text("[Display]\nbEnableImprovedSnow=0", encoding="utf-8")
        self.assertEqual(self.invoke("--landscape-textures"), 0, self.log)
        self.assertIn("--projected-snow", self.commands[-1])
        cache = self.root / "out/mo2/[Test] Mod" / workflow.CACHE
        report = json.loads((cache / "build.json").read_bytes())
        self.assertEqual(report["landscape_textures"]["projected_snow_rgb"], list(color[:3]))
        self.assertEqual(report["snow_prefs_sha256"], hashlib.sha256(prefs.read_bytes()).hexdigest())

    def test_world_with_custom_snow(self):
        self.world_version = 3
        self.assertEqual(self.invoke(), 0, self.log)
        cache = self.root / "out/mo2/[Test] Mod" / workflow.PLUGIN / "SkyrimNanite/Cache/0000003C"
        self.assertEqual(workflow.inspect_meshes(cache)[-1], 1)
        world = cache / "world.swld"
        world.write_bytes(world.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "world cache length"):
            workflow.inspect_meshes(cache)

    def test_install_new_only(self):
        self.world_version = 2
        before = workflow.profile_hashes(self.profile)
        self.assertEqual(self.invoke("--install", "--require-grass"), 0, self.log)
        self.assertEqual(before, workflow.profile_hashes(self.profile))
        self.assertEqual(len(self.commands), 1)
        for command in self.commands:
            self.assertEqual(command[command.index("--mo2-dir") + 1], str(self.base))
        self.assertIn("4096", self.commands[0])
        plugin = self.output / workflow.PLUGIN
        self.assertTrue((plugin / workflow.SHADERS / "NaniteDiffuse.hlsli").is_file())
        cache = plugin / "SkyrimNanite/Cache/0000003C"
        self.assertTrue((cache / "normal.satl").is_file())
        self.assertTrue((cache / "grass.sgrs").is_file())
        self.assertEqual(json.loads((cache / "build.json").read_text())["snow_projections"], 1)
        self.assertEqual(len(list((cache / "meshes").iterdir())), 1)
        self.assertEqual(self.invoke("--install"), 1)
        self.assertEqual(len(self.commands), 1)

    def test_partial_cook_opt_in_and_standalone(self):
        self.cook_exit = 1
        self.grass = False
        self.assertEqual(self.invoke(), 1)
        self.assertIn("Partial cook rejected", self.log)
        self.assertIn("affect 3 of 8 scanned placements", self.log)
        self.assertEqual(self.invoke("--allow-partial", "--require-grass"), 1)
        self.assertEqual(self.invoke("--allow-partial"), 0, self.log)
        self.assertFalse(self.output.exists())
        report = next((self.root / "out/mo2").rglob("build.json"))
        self.assertEqual(json.loads(report.read_text())["failed_meshes"], 1)
        self.assertEqual(json.loads(report.read_text())["failed_placements"], 3)

    def test_missing_geometry_reports_manifest_reason_and_cooked_cell(self):
        cache = self.root / "audit"
        cache.mkdir()
        header = pack("<4sIQ3I", b"SWLD", 3, 123, 60, 2, 2)
        paths = pack("<II", 0, 5) + b"x.nif" + pack("<II", 0, 5) + b"y.nif"
        refs = pack("<III32xii32x", 0xfe001036, 0x112233, 1, -12, 19) + pack("<III32xii32x", 77, 88, 1, 3, 4)
        (cache / "world.swld").write_bytes(header + paths + refs + bytes(4) + pack("<3f", .45, .25, 50))
        relative = b"meshes/000000000000000f.snan"
        (cache / "meshes").mkdir()
        (cache / relative.decode()).write_bytes(b"mesh")
        good = pack("<I4Q3I", 0, 15, 0, 0, 4, 1, 1, len(relative)) + relative + bytes(12)
        reason = b"Mesh absent from VFS"
        failed = pack("<I4Q4I", 3, 0, 0, 0, 0, 0, 0, 0, len(reason)) + reason + bytes(8)
        (cache / "world.sman").write_bytes(pack("<4sII", b"SMAN", 1, 2) + good + failed)
        missing = workflow.inspect_meshes(cache)[2]
        self.assertEqual(missing, [{"mesh": "y.nif", "placements": 2, "reason": reason.decode(),
                                    "example": {"cooked_ref": "FE001036", "cooked_base": "00112233",
                                                "cell": [-12, 19]}}])

    def test_normal_named_diffuse_is_flagged_only_for_eligible_placements(self):
        cache = self.root / "materials"
        (cache / "meshes").mkdir(parents=True)
        def text(s):
            return pack("<I", len(s)) + s
        meshes = (b"logs.nif", b"plain.nif", b"meshes\\effects\\haze.nif", b"unused.nif")
        paths = b"".join(bytes(4) + text(m) for m in meshes)
        refs = b"".join(pack("<III32xii32x", i + 1, i + 8, slot, 0, 0)
                        for i, slot in enumerate([0, 2, 0, 1]))
        (cache / "world.swld").write_bytes(pack("<4sIQ3I", b"SWLD", 1, 123, 60, 4, 4) + paths + refs)
        relative = b"meshes/000000000000000f.snan"
        (cache / relative.decode()).write_bytes(b"mesh")
        header = pack("<I4Q2I", 1, 15, 0, 0, 4, 1, 1) + text(relative) + text(b"")
        normal = pack("<I", 1) + text(b"rock_n.dds")
        suspect = pack("<I", 2) + text(b"Vapor_N.DDS") + text(b"mist_msn.dds")
        records = b"".join(header + d + normal for d in [suspect, bytes(4), suspect, suspect])
        (cache / "world.sman").write_bytes(pack("<4sII", b"SMAN", 1, 4) + records)
        warnings = []
        self.assertEqual(workflow.inspect_meshes(cache, diffuse_warnings=warnings)[2], [])
        self.assertEqual(warnings, [dict(mesh="logs.nif", placements=2, textures=["Vapor_N.DDS", "mist_msn.dds"])])

    def test_reuse_previous_build_without_replacing_it(self):
        self.make_kit()
        self.assertEqual(self.invoke("--install"), 0, self.log)
        prior = self.output / workflow.CACHE
        self.assertEqual(set(p.name for p in prior.glob("*.sidx")), {"geometry.sidx", "diffuse.sidx", "normal.sidx"})
        self.assertNotIn("--reuse-cache", self.commands[-1])
        original = {p: p.read_bytes() for p in prior.rglob("*") if p.is_file()}
        (self.profile / "plugins.txt").write_bytes(b"*Changed.esp")
        reuse = ("--reuse-mod", str(self.output), "--install", "--name", "Updated Mod")
        self.assertEqual(self.invoke(*reuse, "--dry-run"), 0, self.log)
        self.assertIn("--reuse-cache", self.log)
        self.assertEqual(len(self.commands), 1)
        self.assertEqual(self.invoke(*reuse), 0, self.log)
        self.assertEqual(len(self.commands), 2)
        self.assertNotIn("--reuse-cache", self.commands[-2])
        cook = self.commands[-1]
        self.assertEqual(cook[cook.index("--reuse-cache") + 1], str(prior))
        self.assertNotIn("--fast-reuse", cook)
        self.assertNotEqual(cook[cook.index("--out") + 1], prior)
        report = json.loads((self.base / "mods/Updated Mod" / workflow.CACHE / "build.json").read_text())
        self.assertTrue(report["reuse_requested"])
        self.assertEqual(report["profile_sha256"], workflow.profile_hashes(self.profile))
        self.assertNotIn(str(self.output), json.dumps(report))
        self.assertEqual(original, {p: p.read_bytes() for p in prior.rglob("*") if p.is_file()})
        self.assertEqual(self.invoke("--reuse-mod", str(self.output), "--install"), 1)
        self.assertIn("Refusing to replace", self.log)
        self.assertEqual(len(self.commands), 2)

    def test_fast_reuse_requires_a_previous_mod_and_is_explicit(self):
        self.assertEqual(self.invoke("--fast-reuse"), 1)
        self.assertFalse(self.commands)
        self.assertIn("requires --reuse-mod", self.log)
        self.assertEqual(self.invoke("--install"), 0, self.log)
        self.assertEqual(self.invoke("--reuse-mod", str(self.output), "--fast-reuse"), 0, self.log)
        self.assertIn("--fast-reuse", self.commands[-1])
        self.assertNotIn("--fast-reuse", self.commands[-2])
        report = json.loads((self.root / "out/mo2/[Test] Mod" / workflow.CACHE / "build.json").read_text())
        self.assertTrue(report["fast_reuse"])

    def test_legacy_mod_and_invalid_reuse_folder(self):
        self.assertEqual(self.invoke("--reuse-mod", str(self.profile)), 1)
        self.assertIn("Select the generated mod folder", self.log)
        self.assertFalse(self.commands)
        old = self.base / "mods/Old"
        cache = old / workflow.CACHE
        cache.mkdir(parents=True)
        (cache / "world.sman").write_bytes(b"old manifest")
        self.assertEqual(self.invoke("--reuse-mod", str(old), "--fast-reuse"), 0, self.log)
        self.assertIn("Performing a full build", self.log)
        self.assertNotIn("--reuse-cache", self.commands[-1])
        self.assertNotIn("--fast-reuse", self.commands[-1])
        self.assertEqual((cache / "world.sman").read_bytes(), b"old manifest")
        self.assertFalse(list(cache.glob("*.sidx")))

    def test_hard_failure_and_truncated_atlas(self):
        self.cook_exit = 2
        self.assertEqual(self.invoke("--install", "--allow-partial"), 1)
        self.cook_exit = 0
        self.broken = True
        self.assertEqual(self.invoke("--install", "--allow-partial"), 1)
        self.assertIn("Incomplete atlas", self.log)
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.base.glob("snan-*")))

    def test_profile_changed_mid_cook(self):
        original = self.tool

        def change_profile(command, **kwargs):
            result = original(command, **kwargs)
            (self.profile / "plugins.txt").write_bytes(b"*Bar.esp")
            return result

        self.tool = change_profile
        self.assertEqual(self.invoke("--install"), 1)
        self.assertIn("Input profile changed", self.log)
        self.assertFalse(self.output.exists())

    def test_second_atlas_bank(self):
        path = self.root / "banked.satl"
        count = 2049
        with path.open("wb") as stream:
            stream.write(pack("<4s5I", b"SATL", 3, 64, 0, 1, count))
            stream.write(bytes(4 * count))
            stream.truncate(stream.tell() + count * 5488)
        args = SimpleNamespace(atlas_size=64, max_atlas_slices=4096)
        self.assertEqual(workflow.atlas_count(path, 0, args), count)
        args.max_atlas_slices = 2048
        with self.assertRaises(ValueError):
            workflow.atlas_count(path, 0, args)

    def test_refuse_unsafe_or_already_enabled_destination(self):
        for name in ("..", r"..\Existing", "C:temp", "CON", "Existing"):
            self.assertEqual(self.invoke("--install", "--name", name), 1)
        (self.profile / "modlist.txt").write_bytes(b"+[Test] Mod")
        self.assertEqual(self.invoke("--install"), 1)
        self.assertFalse(self.commands)

    def test_list_worldspaces_and_single_non_tamriel_worldspace(self):
        self.assertEqual(self.invoke("--list-worldspaces"), 0, self.log)
        self.assertIn("04000800", self.log)
        self.assertIn("DLC2SolstheimWorld", self.log)
        self.assertFalse(self.output.exists())

        # Pure hex FormID builds directly without needing snan_scan_world.exe.
        self.commands.clear()
        self.make_kit()
        (self.root / "tools/snan_scan_world.exe").unlink()
        self.assertEqual(self.invoke("--worldspace", "04000800", "--install"), 0, self.log)
        self.assertEqual(len(self.commands), 1)
        self.assertIn("--world", self.commands[0])
        self.assertEqual(self.commands[0][self.commands[0].index("--world") + 1], "04000800")
        sol_cache = self.output / workflow.cache_dir("04000800")
        self.assertTrue((sol_cache / "world.swld").is_file())
        self.assertFalse((self.output / workflow.CACHE).exists())
        report = json.loads((sol_cache / "build.json").read_text())
        self.assertEqual(report["world_form_id"], "04000800")
        self.assertFalse((self.output / workflow.CACHE_ROOT / "index.json").exists())

        # Tamriel-only flags fail loudly when Tamriel is not selected.
        self.assertEqual(self.invoke("--worldspace", "04000800", "--stock-object-lod"), 1)
        self.assertIn("only apply to Tamriel", self.log)

    def test_multi_worldspace_all_worlds_high_detail_and_cross_reuse(self):
        self.lod = self.lod[:8] + pack("<I", 2) + self.lod[12:]
        self.per_world_no_grass.add("02001408")
        self.per_world_no_terrain.add("02001408")
        self.assertEqual(
            self.invoke("--all-worldspaces", "--preset", "high-detail", "--install"), 0, self.log
        )
        # Tamriel + Solstheim + SoulCairn built; WhiterunWorld (lod_candidate=False) excluded.
        for fid in ("0000003C", "04000800", "02001408"):
            self.assertTrue((self.output / workflow.cache_dir(fid) / "build.json").is_file())
        self.assertFalse((self.output / workflow.cache_dir("0001A26F")).exists())
        # Tamriel got --city-buildings; non-Tamriel skipped it.
        cooks = [cmd for cmd in self.commands if cmd[0].name == "snan_cook_world.exe"]
        self.assertEqual(len(cooks), 3)
        self.assertIn("--city-buildings", cooks[0])
        self.assertNotIn("--city-buildings", cooks[1])
        self.assertNotIn("--city-buildings", cooks[2])
        # SoulCairn gracefully published without grass or terrain under --preset high-detail,
        # while shared INI kept EnableGrassLOD=true because Tamriel & Solstheim have grass.slod.
        sc_report = json.loads((self.output / workflow.cache_dir("02001408") / "build.json").read_text())
        self.assertFalse(sc_report["grass"])
        self.assertIsNone(sc_report["terrain_shadows"])
        self.assertEqual(sc_report["world_editor_id"], "DLC01SoulCairn")
        self.assertIn(b"EnableGrassLOD = true", (self.output / workflow.PLUGIN / "SkyrimNanite.ini").read_bytes())
        # index.json records all 3 worldspaces.
        index = json.loads((self.output / workflow.CACHE_ROOT / "index.json").read_text())
        self.assertEqual([w["form_id"] for w in index["worldspaces"]], ["0000003C", "04000800", "02001408"])

        # --exclude-worldspace, --min-refs, empty-world skip, and EditorID resolution.
        self.commands.clear()
        self.per_world_empty.add("04000800")
        self.assertEqual(
            self.invoke("--all-worldspaces", "--exclude-worldspace", "DLC01SoulCairn",
                        "--name", "Filtered Mod"), 0, self.log
        )
        filtered = self.root / "out/mo2/Filtered Mod"
        self.assertTrue((filtered / workflow.cache_dir("0000003C") / "build.json").is_file())
        self.assertFalse((filtered / workflow.cache_dir("04000800")).exists())  # skipped empty
        self.assertFalse((filtered / workflow.cache_dir("02001408")).exists())  # excluded

        # Cross-world --reuse-mod: building a brand-new worldspace (EditorID resolved) falls back to Tamriel's reuse cache.
        self.per_world_empty.clear()
        self.commands.clear()
        self.assertEqual(
            self.invoke("--worldspace", "DLC2SolstheimWorld", "--reuse-mod", str(filtered),
                        "--name", "Solstheim Reuse"), 0, self.log
        )
        cook_cmd = [cmd for cmd in self.commands if cmd[0].name == "snan_cook_world.exe"][0]
        self.assertIn("--reuse-cache", cook_cmd)
        self.assertEqual(cook_cmd[cook_cmd.index("--reuse-cache") + 1], str(filtered / workflow.CACHE))


if __name__ == "__main__":
    unittest.main()
