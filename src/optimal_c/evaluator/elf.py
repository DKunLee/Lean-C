"""Pure-Python ELF64 section/symbol parser with macOS Mach-O dev fallback."""

from __future__ import annotations

import re
import struct
import subprocess
from pathlib import Path

from .types import SectionSizes

ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1
ELFDATA2MSB = 2

SHT_PROGBITS = 1
SHT_SYMTAB = 2
SHF_EXECINSTR = 0x4
STT_FUNC = 2
SHN_XINDEX = 0xFFFF

SectionHeader = tuple[int, int, int, int, int, int, int, int, int, int]


def _read_cstr(blob: bytes, offset: int) -> str:
    if offset < 0 or offset >= len(blob):
        return ""
    end = blob.find(b"\x00", offset)
    if end == -1:
        end = len(blob)
    return blob[offset:end].decode("utf-8", errors="replace")


def _is_synthesized_func_symbol(name: str) -> bool:
    if not name:
        return False
    return (
        name.startswith(("OUTLINED_FUNCTION_", "_OUTLINED_FUNCTION_"))
        or name.endswith(".cold")
        or ".cold." in name
    )


def _parse_elf64_header(elf_bytes: bytes) -> tuple[str, int, int, int, int]:
    if len(elf_bytes) < 64 or elf_bytes[:4] != ELF_MAGIC:
        raise ValueError("Invalid ELF64 header: missing magic or truncated file")

    ei_class = elf_bytes[4]
    if ei_class != ELFCLASS64:
        raise ValueError(f"Unsupported ELF class {ei_class}; expected ELF64 (2)")

    ei_data = elf_bytes[5]
    if ei_data == ELFDATA2LSB:
        endian = "<"
    elif ei_data == ELFDATA2MSB:
        endian = ">"
    else:
        raise ValueError(f"Unsupported ELF endianness {ei_data}")

    e_shoff = struct.unpack_from(f"{endian}Q", elf_bytes, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(f"{endian}HHH", elf_bytes, 58)
    return endian, e_shoff, e_shentsize, e_shnum, e_shstrndx


def _load_elf64_sections(
    elf_bytes: bytes,
    endian: str,
    e_shoff: int,
    e_shentsize: int,
    e_shnum: int,
    e_shstrndx: int,
) -> tuple[list[SectionHeader], bytes]:
    if e_shentsize < 64:
        raise ValueError(f"Invalid ELF64 section header entry size: {e_shentsize}")

    shdr_fmt = f"{endian}IIQQQQIIQQ"
    if e_shnum == 0:
        if e_shoff + 64 > len(elf_bytes):
            raise ValueError("ELF64 section header 0 extends past end of file")
        sh0 = struct.unpack_from(shdr_fmt, elf_bytes, e_shoff)
        e_shnum = sh0[5]
        if e_shstrndx == SHN_XINDEX:
            e_shstrndx = sh0[6]

    if e_shnum == 0:
        return [], b""

    if e_shoff + e_shnum * e_shentsize > len(elf_bytes):
        raise ValueError("ELF64 section header table extends past end of file")

    sections = [
        struct.unpack_from(shdr_fmt, elf_bytes, e_shoff + idx * e_shentsize)
        for idx in range(e_shnum)
    ]
    if e_shstrndx >= len(sections):
        raise ValueError(f"Invalid e_shstrndx {e_shstrndx} for {len(sections)} sections")

    shstr_off, shstr_size = sections[e_shstrndx][4], sections[e_shstrndx][5]
    if shstr_off + shstr_size > len(elf_bytes):
        raise ValueError("ELF64 .shstrtab extends past end of file")
    return sections, elf_bytes[shstr_off : shstr_off + shstr_size]


def _count_elf64_defined_funcs(
    elf_bytes: bytes,
    endian: str,
    sections: list[SectionHeader],
    sym_sec: SectionHeader,
) -> int:
    sh_offset, sh_size, sh_link, sh_entsize = sym_sec[4], sym_sec[5], sym_sec[6], sym_sec[9]
    if sh_offset + sh_size > len(elf_bytes):
        raise ValueError("ELF64 .symtab extends past end of file")

    strtab = b""
    if 0 <= sh_link < len(sections):
        st_off, st_size = sections[sh_link][4], sections[sh_link][5]
        if st_off + st_size <= len(elf_bytes):
            strtab = elf_bytes[st_off : st_off + st_size]

    entsize = max(sh_entsize, 24)
    sym_fmt = f"{endian}IBBHQQ"
    count = sh_size // entsize
    defined = 0
    for s_idx in range(count):
        s_off = sh_offset + s_idx * entsize
        st_name, st_info, _st_other, st_shndx, _st_value, _st_size = struct.unpack_from(
            sym_fmt, elf_bytes, s_off
        )
        if (st_info & 0x0F) == STT_FUNC and st_shndx != 0:
            sym_name = _read_cstr(strtab, st_name) if strtab else ""
            if not _is_synthesized_func_symbol(sym_name):
                defined += 1
    return defined


def parse_elf64_sections(elf_bytes: bytes) -> SectionSizes:
    """Parse ELF64 object bytes and return .text/.rodata/.data sizes + defined STT_FUNC count."""
    endian, e_shoff, e_shentsize, e_shnum, e_shstrndx = _parse_elf64_header(elf_bytes)
    if e_shoff == 0:
        return SectionSizes(text_bytes=0, rodata_bytes=0, data_bytes=0, defined_func_count=0)

    sections, shstrtab = _load_elf64_sections(
        elf_bytes, endian, e_shoff, e_shentsize, e_shnum, e_shstrndx
    )
    if not sections:
        return SectionSizes(text_bytes=0, rodata_bytes=0, data_bytes=0, defined_func_count=0)

    text_bytes = 0
    rodata_bytes = 0
    data_bytes = 0
    defined_func_count = 0

    for sec in sections:
        sh_name, sh_type, sh_flags, _addr, _off, sh_size = sec[:6]
        name = _read_cstr(shstrtab, sh_name)
        if sh_type == SHT_PROGBITS:
            if name == ".text" or name.startswith(".text.") or (sh_flags & SHF_EXECINSTR):
                text_bytes += sh_size
            elif name == ".rodata" or name.startswith(".rodata."):
                rodata_bytes += sh_size
            elif name == ".data" or name.startswith(".data."):
                data_bytes += sh_size
        elif sh_type == SHT_SYMTAB:
            defined_func_count += _count_elf64_defined_funcs(elf_bytes, endian, sections, sec)

    return SectionSizes(
        text_bytes=text_bytes,
        rodata_bytes=rodata_bytes,
        data_bytes=data_bytes,
        defined_func_count=defined_func_count,
    )


_MACHO_OBJ_SEC_RE = re.compile(r"^\s*Section\s+\(([^,]+),\s*([^)]+)\):\s+(\d+)")
_MACHO_BIN_SEC_RE = re.compile(r"^\s*Section\s+([^\s:]+):\s+(\d+)")


def parse_macho_sections_darwin(obj_path: Path) -> SectionSizes:
    """Fallback Mach-O parser using macOS `size -m` and `nm -P` for local Darwin dev tests."""
    size_proc = subprocess.run(
        ["size", "-m", str(obj_path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=10.0,
    )
    text_bytes = 0
    rodata_bytes = 0
    data_bytes = 0
    current_seg = ""

    for line in size_proc.stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("Segment "):
            current_seg = stripped.removeprefix("Segment ").split(":", 1)[0].strip()
            continue

        obj_match = _MACHO_OBJ_SEC_RE.match(line)
        if obj_match:
            seg_name = obj_match.group(1).strip()
            sec_name = obj_match.group(2).strip()
            sec_size = int(obj_match.group(3))
        else:
            bin_match = _MACHO_BIN_SEC_RE.match(line)
            if not bin_match:
                continue
            seg_name = current_seg
            sec_name = bin_match.group(1).strip()
            sec_size = int(bin_match.group(2))

        if seg_name == "__TEXT":
            if sec_name == "__text":
                text_bytes += sec_size
            elif sec_name in {"__cstring", "__const", "__literal4", "__literal8", "__literal16"}:
                rodata_bytes += sec_size
        elif seg_name.startswith("__DATA"):
            if sec_name == "__data":
                data_bytes += sec_size
            elif sec_name == "__const":
                rodata_bytes += sec_size

    nm_proc = subprocess.run(
        ["nm", "-P", str(obj_path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=10.0,
    )
    defined_func_count = 0
    for line in nm_proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1] in {"T", "t"}:
            sym_name = parts[0]
            if not sym_name.startswith(("ltmp", "L_", "l_")) and not _is_synthesized_func_symbol(
                sym_name
            ):
                defined_func_count += 1

    return SectionSizes(
        text_bytes=text_bytes,
        rodata_bytes=rodata_bytes,
        data_bytes=data_bytes,
        defined_func_count=defined_func_count,
    )
