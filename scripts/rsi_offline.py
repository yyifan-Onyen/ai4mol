"""Preserve exact bytes in downloads from file:// reports, including a standalone HTML copy."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

DOWNLOADS = """
<script>
(() => {
  const assets=/*ATTACHMENTS*/;
  for(const link of document.querySelectorAll('a[href]')){
    const name=link.getAttribute('href');
    if(!Object.hasOwn(assets,name)) continue;
    link.download=name;
    link.addEventListener('click',event=>{
      event.preventDefault();
      const bytes=Uint8Array.from(atob(assets[name]),c=>c.charCodeAt(0));
      const url=URL.createObjectURL(new Blob([bytes],{type:'application/octet-stream'}));
      const anchor=document.createElement('a');
      anchor.href=url;anchor.download=name;
      document.body.appendChild(anchor);
      anchor.click();anchor.remove();
      setTimeout(()=>URL.revokeObjectURL(url),30000);
    });
  }
})();
</script>
"""


def attach(html: str, folder: Path, names: tuple[str, ...]) -> str:
    if html.count("</body>") != 1 or len(set(names)) != len(names):
        raise ValueError("Expected one body and unique attachment names")
    assets = {}
    for name in names:
        path = folder / name
        if (
            not re.fullmatch(r"[a-z][a-z0-9_-]*\.(?:sdf|csv|zip|pdf|json)", name)
            or f'href="{name}"' not in html
            or not path.is_file()
            or path.is_symlink()
        ):
            raise ValueError("Unexpected local attachment")
        assets[name] = base64.b64encode(path.read_bytes()).decode("ascii")
    return html.replace(
        "</body>", DOWNLOADS.replace("/*ATTACHMENTS*/", json.dumps(assets)) + "</body>"
    )


def overlay(template: str, pair: str) -> str:
    """Insert the shared canvas controls and rendering code for a pair of molecular graphs."""
    viewer = Path(__file__).with_name("rsi_overlay.js").read_text().rstrip()
    if template.count("/*OVERLAY*/") != 1 or viewer.count("/*PAIR*/") != 1:
        raise ValueError("Expected a single overlay viewer and graph pair")
    return template.replace("/*OVERLAY*/", viewer.replace("/*PAIR*/", pair))
