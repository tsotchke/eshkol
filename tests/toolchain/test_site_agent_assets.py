"""Offline checks for the public Eshkol documentation index and agent skill."""

from pathlib import Path
import re
import sys
import unittest
from urllib.parse import unquote, urlsplit

import yaml

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "site/static"
sys.path.insert(0, str(ROOT / "scripts"))
import build_site_content as site  # noqa: E402
from check_artifact_paths import scan_bytes  # noqa: E402


def links(text):
    """Collect Markdown and HTML destinations and bare URLs in shell examples."""
    targets = set(re.findall(r'\]\(\s*<?([^\s)>]+)', text))
    targets.update(re.findall(r'(?m)^\s*\[[^\]]+\]:\s*<?([^\s>]+)', text))
    targets.update(re.findall(r"""\b(?:href|src)\s*=\s*["']([^"']+)["']""", text, re.I))
    targets.update(re.findall(r'''https://eshkol\.ai/[^\s<>"')\x60]*''', text))
    return {target.rstrip(".,;") for target in targets}


def skill_metadata(text):
    parts = text.splitlines()
    if not parts or parts[0] != "---" or "---" not in parts[1:]:
        raise ValueError("missing YAML frontmatter")
    header = yaml.safe_load("\n".join(parts[1:parts.index("---", 1)]))
    if not isinstance(header, dict) or header.get("name") != "eshkol":
        raise ValueError("expected name eshkol")
    description = header.get("description")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("expected a nonempty description")
    return header


class SiteAgentAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        doc = site.load_page_list()
        cls.routes = {site.page_href(doc, p): site.content_url(p) for p in doc["published"]}
        cls.views = {v["route"]: v["default"] for v in doc["views"].values()}

    def check_link(self, filename, url):
        parts = urlsplit(url)
        if parts.hostname and parts.hostname != "eshkol.ai":
            return  # External references are outside this offline check.
        self.assertIn(parts.scheme, ("", "https"), url)
        path = unquote(parts.path)
        fragment = unquote(parts.fragment)
        if path in self.views:
            page, _, fragment = fragment.partition("&")
            route = path + "#" + (page or "page=" + self.views[path])
            self.assertIn(route, self.routes, url)
            path = self.routes[route]
        if path == "/":
            path = "/index.html"
        target = (STATIC / (path.lstrip("/") or filename)).resolve()
        self.assertTrue(target.is_relative_to(STATIC.resolve()), url)
        self.assertTrue(target.is_file(), url)
        self.assertGreater(target.stat().st_size, 0, url)
        if fragment:
            body = target.read_text(encoding="utf-8")
            ids = set(re.findall(r'\bid="([^"]+)"', body))
            for title in re.findall(r"(?m)^#{1,6}\s+(.+)$", body):
                ids.add(re.sub(r"[^\w\s-]", "", title.lower()).strip().replace(" ", "-"))
            self.assertIn(fragment, ids, url)

    def check_paths(self, name, text):
        decoded = unquote(text)
        self.assertFalse(scan_bytes(name, decoded.encode()), name)
        self.assertNotRegex(decoded, r"(?i)\bfile:/|\b[a-z]:[\\/]|/(?:Volumes|private|tmp|root|var/folders)/"
                                     r"|(?:^|[^\w])\.(?:worktrees|scratch)/")

    def check_asset(self, name):
        path = STATIC / name
        self.assertTrue(path.is_file(), name)
        text = path.read_text(encoding="utf-8")
        self.check_paths(name, text)
        targets = links(text)
        for installer in ("install.sh", "install.ps1"):
            self.assertIn("https://eshkol.ai/" + installer, targets)
        for url in sorted(targets):
            with self.subTest(asset=name, link=url):
                self.check_link(name, url)
        return text

    def test_llms_index(self):
        text = self.check_asset("llms.txt")
        self.assertIn("v1.4.0-connection", text)
        local = [urlsplit(u) for u in links(text) if urlsplit(u).hostname == "eshkol.ai"]
        self.assertTrue(any(u.path.startswith("/content/") or u.path in self.views for u in local))

    def test_eshkol_skill(self):
        text = self.check_asset("SKILL.md")
        skill_metadata(text)
        self.assertIn("https://eshkol.ai/llms.txt", links(text))

    def test_rejects_invalid_skill_metadata(self):
        for header in ("", "name: unrelated\ndescription: valid", "name: eshkol\ndescription: ' '",
                       "name: eshkol\ndescription: ["):
            with self.subTest(header=header), self.assertRaises((ValueError, yaml.YAMLError)):
                skill_metadata(f"---\n{header}\n---\n# Skill")

    def test_rejects_unpublished_and_broken_links(self):
        for url in ("https://eshkol.ai/docs#page=not_a_page", "/tutorials#page=quickstart",
                    "https://eshkol.ai/content/missing-doc.html", "./missing-doc.html",
                    "../pages.json", "llms.txt#missing-heading"):
            with self.subTest(url=url):
                self.assertIn(url, links(f"[test]({url})"))
                self.assertIn(url, links(f'<a href="{url}">test</a>'))
                with self.assertRaises(AssertionError):
                    self.check_link("SKILL.md", url)

    def test_rejects_local_paths(self):
        for path in ("/Users/example/project", "/home/example/project",
                     r"C:\Users\example\project", "file:///opt/example", "/Volumes/example"):
            with self.subTest(path=path), self.assertRaises(AssertionError):
                self.check_paths("llms.txt", path)


if __name__ == "__main__":
    unittest.main()
