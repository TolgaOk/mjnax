"""Tests of writing bundles as web pages."""

import base64
import dataclasses
import gzip
import json
import re
import sys
from importlib import resources
from urllib.parse import unquote

import pytest
from conftest import write_bundle
from mjweb.cli import main

from mjweb import Bundle, Html, Look, Scene, page


def _block(text: str, name: str) -> str:
    match = re.search(rf'<script type="[^"]+" id="{name}">(.*?)</script>', text, re.DOTALL)
    assert match is not None
    return match.group(1)


@pytest.fixture
def scene(bundle_path) -> Scene:
    return Scene.of(Bundle.read(bundle_path), fps=20)


def test_page_needs_nothing_else(scene):
    text = page(scene)
    assert re.search(r"<script[^>]*\ssrc=", text) is None
    assert re.search(r'<link[^>]*\shref="(?!data:)', text) is None
    assert text.count("</script>") == 4
    assert "<title>Test/clip</title>" in text


def test_page_carries_its_icon(scene):
    match = re.search(r'<link rel="icon" href="data:image/svg\+xml,([^"]+)">', page(scene))
    assert match is not None
    icon = (resources.files("mjweb") / "web" / "icon.svg").read_text()
    assert unquote(match.group(1)) == " ".join(icon.split())


def test_page_holds_the_scene_look_and_data(scene):
    look = Look(sun=1.5, camera="orbit")
    text = page(scene, look)
    description, data = scene.pack()
    assert json.loads(_block(text, "scene")) == json.loads(json.dumps(description))
    assert json.loads(_block(text, "look")) == dataclasses.asdict(look)
    assert gzip.decompress(base64.b64decode(_block(text, "data"))) == data


def test_page_keeps_text_from_ending_its_scripts(bundle_path):
    meta = json.loads((bundle_path / "meta.json").read_text())
    (bundle_path / "meta.json").write_text(json.dumps(meta | {"label": "a</script>b"}))
    text = page(Scene.of(Bundle.read(bundle_path), fps=20))
    assert text.count("</script>") == 4
    assert json.loads(_block(text, "scene"))["label"] == "a</script>b"


def test_look_reads_saved_panels(tmp_path):
    path = tmp_path / "look.json"
    path.write_text(json.dumps({"sun": 3.0, "shadows": False}))
    assert Look.read(path) == Look(sun=3.0, shadows=False)
    path.write_text(json.dumps({"sun": 3.0, "glow": 1}))
    with pytest.raises(ValueError, match="glow"):
        Look.read(path)


def test_html_writes_a_page_per_bundle(tmp_path, bundle_path):
    other = write_bundle(tmp_path / "other", label=None)
    look = tmp_path / "look.json"
    look.write_text(json.dumps({"exposure": 1.4}))
    paths = Html(bundles=(bundle_path, other), out=tmp_path / "pages", fps=10, look=look).run()
    assert [path.name for path in paths] == ["clip.html", "other.html"]
    text = paths[1].read_text()
    assert json.loads(_block(text, "look"))["exposure"] == 1.4
    assert json.loads(_block(text, "scene"))["frames"] == 6
    assert "<title>other</title>" in text


def test_html_opens_pages_when_asked(tmp_path, bundle_path, monkeypatch):
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    Html(bundles=(bundle_path,), out=tmp_path / "quiet").run()
    assert opened == []
    (path,) = Html(bundles=(bundle_path,), out=tmp_path / "shown", open=True).run()
    assert opened == [path.resolve().as_uri()]


def test_command_writes_pages(tmp_path, bundle_path, monkeypatch):
    out = tmp_path / "pages"
    monkeypatch.setattr(sys, "argv", ["mjweb", str(bundle_path), "--out", str(out)])
    main()
    assert (out / "clip.html").exists()
