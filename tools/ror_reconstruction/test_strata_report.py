"""Тесты HTML-отчёта strata_report.report: ссылки, инъекции, статусы."""
import os
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strata_report

BASE = {"name": "walk", "action": "walk", "file": "01.glb", "status": "accepted"}
OK = "Все анимации приняты."


def row(**kw):
    data = dict(BASE)
    data.update(kw)
    return data


def html_of(rows):
    return strata_report.report(rows)


class ReportTest(unittest.TestCase):
    def test_sibling_links(self):
        h = html_of([row(path="jobs/a/01/model.glb")])
        self.assertIn('href="jobs/a/01/model.glb"', h)
        self.assertIn('href="jobs/a/01/worst.png"', h)

    def test_no_external_links(self):
        h = html_of([row(path="https://evil/x.glb")])
        for href in re.findall(r'href="([^"]+)"', h):
            self.assertFalse("://" in href or href.startswith(("//", "/")))

    def test_no_script_injection(self):
        h = html_of([row(name="<script>alert(1)</script>", note="<script>x</script>",
                         path="javascript:alert(1)")])
        self.assertEqual(h.count("<script"), 0)
        self.assertNotIn('href="javascript:', h)

    def test_success_when_all_accepted(self):
        self.assertIn(OK, html_of([row(), row(status="auxiliary")]))

    def test_blocked_precludes_success(self):
        h = html_of([row(), row(status="blocked")])
        self.assertNotIn(OK, h)
        self.assertIn("Не все анимации приняты", h)

    def test_needs_at_least_one(self):
        for rows in ([], [row(status="auxiliary")]):
            self.assertNotIn(OK, html_of(rows))


if __name__ == "__main__":
    unittest.main()
