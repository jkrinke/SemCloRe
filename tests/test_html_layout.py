"""Optional real-browser checks for source and table overflow, without npm packages."""

import html
import json
import os
import re
import shutil
import subprocess

import pytest

from semclore.html_report import render_html

BROWSER = next(
    (
        path
        for name in ("chromium", "chromium-browser", "google-chrome")
        if (path := shutil.which(name))
    ),
    None,
)


@pytest.mark.skipif(BROWSER is None, reason="Chromium needed for report layout assurance")
def test_long_sources_and_paths_stay_inside_viewport(tmp_path):
    source = "start " + "x" * 500 + " END"
    report = {
        "run": {
            "status": "complete",
            "config": {"unit": "file", "primary": "exact", "secondary": [], "threshold": 1},
            "comparators": {"exact": {"kind": "similarity"}},
        },
        "units": [
            {
                "id": name,
                "root": "/" + "root" * 80,
                "path": name + "p" * 300,
                "language": "python",
                "start_line": 42,
                "source": source,
                "comparison_text": "normalized " + source,
            }
            for name in ("left", "right")
        ],
        "pairs": [{"left": "left", "right": "right", "primary_score": 1, "secondary_scores": {}}],
        "groups": [],
        "diagnostics": [],
        "statistics": {},
    }
    secondary = [f"secondary-{index}" for index in range(12)]
    report["run"]["config"]["secondary"] = secondary
    report["run"]["comparators"].update({name: {"kind": "similarity"} for name in secondary})
    report["pairs"][0]["secondary_scores"] = dict.fromkeys(secondary, 0.123456)
    report["pairs"] = [dict(report["pairs"][0]) for _ in range(30)]
    page = render_html(report)
    # Iframes provide exact mobile/desktop viewports even if headless Chrome imposes
    # a minimum top-level window size. Inspect actual layout, not CSS declarations.
    script = """
const results = [];
for (const width of [1440, 375]) {
  const frame = document.createElement('iframe');
  frame.style.width = width + 'px'; frame.style.height = '900px';
  frame.onload = () => {
    const doc = frame.contentDocument;
    const measure = () => {
      const panes = [...doc.querySelectorAll('#sources pre')];
      const table = doc.querySelector('.pair-table');
      table.scrollLeft = table.scrollWidth;
      table.scrollTop = table.scrollHeight;
      const heading = doc.querySelector('.pair-table th');
      return {
        width: frame.contentWindow.innerWidth,
        viewport: doc.documentElement.clientWidth,
        page: doc.documentElement.scrollWidth,
        tableEndReachable: table.scrollLeft + table.clientWidth >= table.scrollWidth - 1,
        tableRows: doc.querySelectorAll('#pairs tr').length,
        tableVerticalScroll: table.scrollHeight > table.clientHeight && table.scrollTop > 0,
        headingSticks: Math.abs(heading.getBoundingClientRect().top -
                               table.getBoundingClientRect().top) < 2,
        panes: panes.map(pre => {
          pre.scrollLeft = pre.scrollWidth;
          const rect = pre.getBoundingClientRect();
          return {left: rect.left, right: rect.right,
                  scrollable: pre.scrollWidth > pre.clientWidth,
                  endReachable: pre.scrollLeft + pre.clientWidth >= pre.scrollWidth - 1,
                  text: pre.textContent};
        })
      };
    };
    const original = measure();
    doc.getElementById('normalized').click();
    results.push({original, normalized: measure()});
    if (results.length === 2) {
      document.getElementById('layout-results').textContent = JSON.stringify(results);
    }
  };
  frame.srcdoc = PAGE;
  document.body.append(frame);
}
""".replace("PAGE", json.dumps(page).replace("<", "\\u003c"))
    fixture = tmp_path / "layout.html"
    fixture.write_text(
        '<!doctype html><body><pre id="layout-results"></pre><script>' + script + "</script>",
        encoding="utf-8",
    )
    browser_env = os.environ.copy()
    browser_env.pop("DBUS_SESSION_BUS_ADDRESS", None)
    browser_env.pop("XDG_RUNTIME_DIR", None)
    result = subprocess.run(
        [
            BROWSER,
            "--headless",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--disable-background-networking",
            "--disable-component-update",
            "--disable-extensions",
            "--no-first-run",
            f"--user-data-dir={tmp_path / 'browser'}",
            "--dump-dom",
            "--virtual-time-budget=2000",
            fixture.as_uri(),
        ],
        capture_output=True,
        text=True,
        env=browser_env,
        timeout=60,
        check=True,
    )
    match = re.search(r'<pre id="layout-results">(.*?)</pre>', result.stdout, re.DOTALL)
    assert match and match[1], result.stderr
    results = json.loads(html.unescape(match[1]))
    assert len(results) == 2
    assert {item["original"]["width"] for item in results} == {1440, 375}
    for item in results:
        for mode, measurements in item.items():
            assert measurements["page"] <= measurements["viewport"]
            assert measurements["tableEndReachable"]
            assert measurements["tableRows"] == 30
            assert measurements["tableVerticalScroll"]
            assert measurements["headingSticks"]
            assert len(measurements["panes"]) == 2
            for pane in measurements["panes"]:
                assert 0 <= pane["left"] < pane["right"] <= measurements["viewport"]
                assert pane["scrollable"] and pane["endReachable"]
                expected = "42  " + source if mode == "original" else "1  normalized " + source
                assert pane["text"] == expected
