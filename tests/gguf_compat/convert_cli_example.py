#!/usr/bin/env python3
"""Example CLI wrapper using gguf_compat package (Granite-Docling converter)."""
import sys
from pathlib import Path

# Add parent to path so we can import gguf_compat
sys.path.insert(0, str(Path(__file__).parent))

from gguf_compat import get_descriptor, StreamingConverter

SRC_DIR = Path.home() / "models/granite-docling"
OUT = Path.home() / "gpu-mux/00-engine/baremetal/build/Granite-Docling-text-q8_0-compat.gguf"


def main():
    if "--help" in sys.argv:
        print(__doc__)
        print(f"Usage: {sys.argv[0]} [--source DIR] [--output PATH]")
        print(f"Defaults: source={SRC_DIR}, output={OUT}")
        return
    
    # Get descriptor
    desc = get_descriptor("granite_text")
    print(f"Converting with descriptor: {desc.arch_id} v{desc.version}")
    
    # Run conversion
    converter = StreamingConverter(desc, SRC_DIR, OUT)
    manifest = converter.convert()
    
    print(f"WROTE {OUT} ({OUT.stat().st_size} bytes)")
    print(f"Manifest: {OUT.with_suffix('.gguf.manifest.json')}")
    print(f"Output SHA256: {manifest['output_sha256']}")


if __name__ == "__main__":
    main()
