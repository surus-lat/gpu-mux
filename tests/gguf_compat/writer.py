"""Shared GGUF v3 writer."""
import struct
from pathlib import Path
from typing import Dict, Tuple, List


GGUF_F32, GGUF_Q8_0 = 0, 8
ALIGN = 32


class GGUFWriter:
    """GGUF v3 writer with arch-prefixed metadata."""
    
    def __init__(self, path: Path):
        self.path = Path(path)
        self.f = open(path, "wb")
        self.tensors = []
        
    def __enter__(self):
        return self
        
    def __exit__(self, *args):
        self.close()
        
    def close(self):
        if self.f and not self.f.closed:
            self.f.close()
    
    def put_str(self, s: str):
        """Write GGUF string (length + utf8 bytes)."""
        b = s.encode("utf-8")
        self.f.write(struct.pack("<Q", len(b)) + b)
    
    def write_header(self, n_tensors: int, metadata: Dict[str, Tuple[int, any]],
                     token_arrays: Dict[str, List] = None):
        """Write GGUF v3 header + metadata.
        
        Args:
            n_tensors: tensor count
            metadata: {key: (type_id, value)} from ArchDescriptor.gguf_metadata()
            token_arrays: optional {"tokens": [...], "merges": [...], "token_type": [...]}
        """
        n_kv = len(metadata)
        if token_arrays:
            n_kv += len(token_arrays)  # tokens, merges, token_type arrays
        
        # Magic, version, tensor count, kv count
        self.f.write(struct.pack("<IIQQ", 0x46554747, 3, n_tensors, n_kv))
        
        # Write metadata key-value pairs
        for key, (type_id, value) in metadata.items():
            self.put_str(key)
            self.f.write(struct.pack("<I", type_id))
            if type_id == 4:  # U32
                self.f.write(struct.pack("<I", value))
            elif type_id == 6:  # F32
                self.f.write(struct.pack("<f", value))
            elif type_id == 7:  # BOOL
                self.f.write(struct.pack("<?", value))
            elif type_id == 8:  # STR
                self.put_str(value)
            else:
                raise ValueError(f"Unsupported metadata type {type_id} for key {key}")
        
        # Write tokenizer arrays
        if token_arrays:
            for arr_key, arr_val in token_arrays.items():
                full_key = f"tokenizer.ggml.{arr_key}"
                self.put_str(full_key)
                self.f.write(struct.pack("<I", 9))  # ARRAY type
                if arr_key in ("tokens", "merges"):
                    # String array
                    self.f.write(struct.pack("<IQ", 8, len(arr_val)))
                    for s in arr_val:
                        self.put_str(s)
                elif arr_key == "token_type":
                    # INT32 array
                    self.f.write(struct.pack("<IQ", 5, len(arr_val)))
                    for v in arr_val:
                        self.f.write(struct.pack("<i", v))
    
    def tensor_info(self, name: str, dims: List[int], ttype: int, offset: int):
        """Write one tensor info entry."""
        self.put_str(name)
        self.f.write(struct.pack("<I", len(dims)))
        for d in dims:
            self.f.write(struct.pack("<Q", d))
        self.f.write(struct.pack("<IQ", ttype, offset))
    
    def align(self):
        """Align file position to ALIGN boundary."""
        pad = (-self.f.tell()) % ALIGN
        if pad:
            self.f.write(b"\x00" * pad)
    
    def write_tensor_data(self, data: bytes):
        """Write tensor data chunk and align."""
        self.f.write(data)
        pad = (-len(data)) % ALIGN
        if pad:
            self.f.write(b"\x00" * pad)
