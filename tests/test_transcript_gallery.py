"""The gallery must travel as one HTML file, and its archive must contain the same figures."""

from base64 import b64decode
from html.parser import HTMLParser
import sys
from zipfile import ZipFile

from transcript_plot_gallery import main


class Assets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.anchors = set()
        self.images = []
        self.downloads = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if tag == "img":
            self.images.append(attrs["src"])
        if tag == "a":
            if "download" in attrs:
                self.downloads[attrs["download"]] = attrs["href"]
            else:
                assert attrs["href"].startswith("#")
                self.anchors.add(attrs["href"][1:])


def test_portable_gallery(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["gallery", "--out", str(tmp_path)])
    main()
    page = (tmp_path / "index.html").read_bytes()
    assets = Assets()
    assets.feed(page.decode("utf-8"))
    assert len(assets.images) == 4 and len(assets.downloads) == 12
    assert assets.anchors and assets.anchors <= assets.ids
    assert set(assets.images) <= set(assets.downloads.values())
    with ZipFile(tmp_path / "allos-transcript-plots.zip") as archive:
        assert archive.read("index.html") == page
        assert set(archive.namelist()) == {"index.html"} | {"figures/" + f for f in assets.downloads}
        for filename, url in assets.downloads.items():
            media, payload = url.split(",", 1)
            assert media.startswith("data:") and media.endswith(";base64")
            assert b64decode(payload, validate=True) == archive.read("figures/" + filename)
