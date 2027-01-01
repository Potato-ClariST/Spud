"""Static AMDGPU linked-kernel audit. No HIP import, launch, or disassembly tool.

Compare exactly the ELF function extent, excluding inter-symbol alignment.
Only proven PC-relative read-only table addresses may be normalized. A table
is identified by its length, complete contents and byte displacement within it.
This checks linked instructions and resources, not runtime numerical behavior.
"""
import argparse
import csv
import difflib
import hashlib
import json
import mmap
from pathlib import Path
import re
import struct


BASE = ("fp_fast_10", "fp_fast_12", "iq3_pack_rows")
LAST = ("input_fast_10", "input_fast_12", "extra_skip_7")
DOWN = ("extra_down_fast_12", "extra_down_skip_4", "extra_down_skip_7")
RESOURCES = {
    "wave":"wavefront_size", "vgpr":"vgpr_count", "sgpr":"sgpr_count",
    "lds":"group_segment_fixed_size", "private":"private_segment_fixed_size",
    "vgpr_spill":"vgpr_spill_count", "sgpr_spill":"sgpr_spill_count",
    "max_threads":"max_flat_workgroup_size",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def serial(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def require(condition, error):
    if not condition:
        raise ValueError(error)


def notes_for(path):
    text = path.read_text(encoding="utf-8-sig")
    result = {}
    for section in re.split(r"(?m)^  - \.args:", text)[1:]:
        fields = dict(re.findall(r"(?m)^    \.(\w+):[ \t]+([^\n]+)", section))
        if "name" not in fields:
            continue
        name = fields["name"].strip()
        require(name not in result, f"duplicate note {name}")
        result[name] = section, {k:v.strip() for k,v in fields.items()}
    return result


def abi_for(section, fields):
    args = []
    arguments = re.split(r"(?m)^    \.",section,1)[0]
    for part in re.split(r"(?m)^      - ",arguments)[1:]:
        arg = {k:v.strip() for k,v in re.findall(r"(?m)^[ \t]*\.(\w+):[ \t]+([^\n]+)",part)
               if k not in ("name", "type_name")}
        require({"offset","size","value_kind"} <= arg.keys(), "incomplete argument metadata")
        args.append(arg)
    size = int(fields["kernarg_segment_size"])
    require(args and max(int(a["offset"])+int(a["size"]) for a in args) <= size,
            "arguments missing or out of bounds")
    return dict(args=args, size=size, align=int(fields["kernarg_segment_align"]),
                uniform=fields.get("uniform_work_group_size"), dynamic=fields.get("uses_dynamic_stack"),
                processor_mode=fields.get("workgroup_processor_mode"))


def unpack_metadata(data):
    """Minimal MessagePack reader for local AMDGPU code-object notes."""
    pos = 0
    def take(n):
        nonlocal pos
        require(pos+n <= len(data), "truncated AMDGPU metadata")
        part = data[pos:pos+n]
        pos += n
        return part

    def uint(n):
        return int.from_bytes(take(n), "big")

    def read():
        tag = uint(1)
        if tag < 128:
            return tag
        if tag >= 0xe0:
            return tag-256
        if 0xcc <= tag <= 0xd3:
            return int.from_bytes(take(1 << ((tag-0xcc)%4)), "big", signed=tag >= 0xd0)
        if tag in (0xc0,0xc2,0xc3):
            return {0xc0:None,0xc2:False,0xc3:True}[tag]
        if 0xa0 <= tag <= 0xbf or 0xd9 <= tag <= 0xdb:
            n = tag & 31 if tag <= 0xbf else uint(1 << (tag-0xd9))
            return take(n).decode()
        if 0x90 <= tag <= 0x9f or tag in (0xdc,0xdd):
            n = tag & 15 if tag <= 0x9f else uint(2 if tag == 0xdc else 4)
            return [read() for _ in range(n)]
        if 0x80 <= tag <= 0x8f or tag in (0xde,0xdf):
            n = tag & 15 if tag <= 0x8f else uint(2 if tag == 0xde else 4)
            result = {read():read() for _ in range(n)}
            require(len(result) == n, "duplicate MessagePack key")
            return result
        raise ValueError(f"unsupported metadata tag {tag:#x}")
    result = read()
    require(pos == len(data), "trailing AMDGPU metadata")
    return result


def embedded_notes(image, sections):
    for sec in sections:
        if sec[1] != 7:
            continue
        off = sec[4]
        while off < sec[4]+sec[5]:
            namesz, size, tag = struct.unpack_from("<III",image,off)
            name = image[off+12:off+12+namesz].rstrip(b"\0")
            off += 12 + ((namesz+3)&~3)
            if name == b"AMDGPU" and tag == 32:
                note = unpack_metadata(image[off:off+size])
                require("gfx1201" in note["amdhsa.target"], "unexpected embedded GPU target")
                items = note["amdhsa.kernels"]
                result = {entry[".name"]:entry for entry in items}
                require(len(result) == len(items), "duplicate embedded kernel")
                return result
            off += (size+3)&~3
    raise ValueError("missing embedded AMDGPU metadata")


def check_sidecar(embedded, fields, abi):
    # Check the human-readable sidecar against the actual code object as well.
    def value(v):
        return str(v).lower() if isinstance(v,bool) else str(v)
    args = [{k[1:]:value(v) for k,v in arg.items() if k not in (".name",".type_name")}
            for arg in embedded[".args"]]
    require(abi["args"] == args, "ABI sidecar disagrees with code object")
    for k in (*RESOURCES.values(),"kernarg_segment_size","kernarg_segment_align",
              "uniform_work_group_size","uses_dynamic_stack","workgroup_processor_mode"):
        actual = value(embedded["."+k]) if "."+k in embedded else None
        require(actual == fields.get(k), f"sidecar disagrees with code object: {k}")


class Module:
    def __init__(self, path):
        self.path = path
        self.image = path.read_bytes()
        self.sha = digest(self.image)
        self.notes = notes_for(path.with_suffix(".notes"))
        self.notes_sha = digest(path.with_suffix(".notes").read_bytes())
        h = struct.unpack_from("<16sHHIQQQIHHHHHH", self.image)
        require(h[0][:7] == b"\x7fELF\x02\x01\x01" and h[2] == 224 and h[11] == 64,
                f"expected AMDGPU ELF64 {path}")
        self.flags = h[7]
        self.sections = [struct.unpack_from("<IIQQQQIIQQ",self.image,h[6]+i*h[11]) for i in range(h[12])]
        self.embedded = embedded_notes(self.image,self.sections)
        shstr = self.sections[h[13]][4]
        self.locations = {}
        self.tables = []
        for sec in self.sections:
            if sec[1] not in (2,11):
                continue
            strings = self.sections[sec[6]][4]
            require(sec[9] == 24, "invalid ELF symbol stride")
            for offset in range(sec[4],sec[4]+sec[5],sec[9]):
                label, tag, _, sect, pc, size = struct.unpack_from("<IBBHQQ",self.image,offset)
                if not size or not 0 < sect < len(self.sections) or tag&15 not in (1,2):
                    continue
                name = self.string(strings+label)
                s = self.sections[sect]
                section = self.string(shstr+s[0])
                if section not in (".text",".rodata"):
                    continue
                require(s[3] <= pc and pc+size <= s[3]+s[5], "symbol spans outside section")
                file_offset = s[4]+pc-s[3]
                sym = (pc, size, file_offset)
                if tag&15 == 2 or name.endswith(".kd"):
                    require(self.locations.setdefault(name,sym) == sym, f"ambiguous symbol {name}")
                elif section == ".rodata" and not s[2]&1:
                    self.tables.append((name,*sym))

    def string(self,offset):
        return self.image[offset:self.image.index(b"\0",offset)].decode()

    def table(self, addr):
        matches = set()
        for name, pc, size, off in self.tables:
            if pc <= addr < pc+size:
                matches.add((size,addr-pc,digest(self.image[off:off+size])))
        require(len(matches) == 1, f"unresolved or ambiguous PC-relative table at {addr:#x}")
        n, delta, sha = matches.pop()
        return f"rodata[{n}]+{delta}@{sha}"

    def instructions(self, name):
        pc,size,off = self.locations[name]
        code = self.image[off:off+size]
        inst = []
        with self.path.with_suffix(".isa").open("rb") as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as asm:
            require(b"gfx1201" in asm[:4096], "expected gfx1201 disassembly")
            head = f"<{name}>:".encode()
            pos = asm.find(head)
            require(pos >= 0, "missing disassembly for "+name)
            start = asm.rfind(b"\n",0,pos)+1
            require(int(asm[start:pos].strip(),16) == pc, "function PC differs from ELF")
            asm.seek(asm.find(b"\n",pos)+1)
            used = 0
            while used < size:
                line = asm.readline().decode().strip()
                require(line, f"truncated disassembly at +{used:#x}")
                op, sep, annotation = line.partition("//")
                require(sep and op.strip() and "<unknown>" not in op, "unrecognized instruction "+line)
                pos_str, _, words = annotation.partition(":")
                require(int(pos_str.strip(),16) == pc+used, f"unexpected instruction PC at +{used:#x}")
                data = []
                for token in words.split():
                    if not re.fullmatch(r"[A-Fa-f0-9]{8}",token):
                        break
                    data.append(int(token,16))
                binary = struct.pack(f"<{len(data)}I",*data)
                require(data and binary == code[used:used+len(binary)], f"ISA bytes disagree with ELF at +{used:#x}")
                inst.append([pc+used, " ".join(op.split()), data])
                used += len(binary)
            require(used == size, "invalid function extent")
        return code, inst

    def normalize(self, inst):
        refs = []
        def next_operand(j):
            # Advance only the PC-expression cursor. A wait neither writes the
            # SGPR pair nor changes the carry. Keep its position, operands and
            # raw words in both comparison streams, including repeated waits.
            while j < len(inst) and inst[j][1].startswith("s_wait_alu "):
                j += 1
            require(j < len(inst), "truncated PC materialization")
            return j

        for i, (pc, op, words) in enumerate(inst):
            if not op.startswith("s_getpc"):
                continue
            pair = re.fullmatch(r"s_getpc_b64 s\[(\d+):(\d+)\]",op)
            require(pair and len(words) == 1, "unrecognized PC materialization "+op)
            low, high = map(int,pair.groups())
            require(high == low+1, "noncontiguous PC pair")
            j = next_operand(i+1)
            if inst[j][1] == f"s_sext_i32_i16 s{high}, s{high}":
                j = next_operand(j+1)
            locations = (j, next_operand(j+1))
            values, texts = [], []
            for index, opcode, reg in ((locations[0],"s_add_co_u32",low),(locations[1],"s_add_co_ci_u32",high)):
                _, text, binary = inst[index]
                prefix = f"{opcode} s{reg}, s{reg}, "
                require(text.startswith(prefix), "unverified PC expression "+text)
                arg = text[len(prefix):]
                if arg.startswith("lit(") and arg.endswith(")"):
                    arg = arg[4:-1]
                literal = int(arg,0)&0xffffffff
                require(len(binary) == 2 and binary[-1] == literal, "unverified PC literal "+text)
                values.append(literal)
                texts.append(prefix)
            target = (pc+4 + values[0] + (values[1]<<32)) & 0xffffffffffffffff
            ref = self.table(target)
            refs.append(ref)
            # Only the verified literal word changes. Preserve every opcode,
            # register field, branch displacement and unrelated immediate.
            for k, part in enumerate(("lo32","hi32")):
                inst[locations[k]][1] = texts[k]+part+"("+ref+")"
                inst[locations[k]][2][-1] = part+"("+ref+")"
        return refs

    def inspect(self, name):
        section, fields = self.notes[name]
        abi = abi_for(section,fields)
        check_sidecar(self.embedded[name],fields,abi)
        resources = {key:int(fields[field]) for key,field in RESOURCES.items()}
        kd, n, off = self.locations[name+".kd"]
        desc = self.image[off:off+n]
        require(n == 64, "unknown AMDGPU kernel descriptor size")
        lds, private, size, entry = struct.unpack_from("<III4xq",desc)
        require((lds,private,size) == (resources["lds"],resources["private"],abi["size"]),
                "descriptor resource fields disagree with notes")
        require(kd+entry == self.locations[name][0], "incorrect entry displacement")
        # The sole address field is checked above against the function symbol.
        descriptor = (desc[:16]+bytes(8)+desc[24:]).hex()
        code, inst = self.instructions(name)
        refs = self.normalize(inst)
        lines = [v[1] for v in inst]
        encoded = [serial(v[2]) for v in inst]
        resources["spill"] = resources["vgpr_spill"]+resources["sgpr_spill"]
        resources["scratch"] = sum(op.startswith(("scratch_load","scratch_store")) for op in lines)
        return dict(code=digest(code), raw_descriptor=digest(desc), isa=digest("\n".join(lines).encode()),
                    words=digest("\n".join(encoded).encode()), count=len(lines), size=len(code),
                    descriptor=descriptor, abi=abi, resources=resources, rodata=refs, flags=self.flags,
                    module=self.sha, notes=self.notes_sha, lines=lines, encoding=encoded)


def details(tag, result):
    row = {tag+"_"+k+"_sha256":result[k] for k in ("module","notes","code","raw_descriptor","isa","words")}
    row[tag+"_instructions"] = result["count"]
    row[tag+"_bytes"] = result["size"]
    row[tag+"_abi"] = serial(result["abi"])
    row[tag+"_rodata"] = serial(result["rodata"])
    row.update({tag+"_"+k:v for k,v in result["resources"].items()})
    return row


def compare(name, ref, target):
    issues = []
    row = dict(kernel=name, **details("ref",ref), **details("linked",target))
    row["raw_code_equal"] = ref["code"] == target["code"]
    row["raw_descriptor_equal"] = ref["raw_descriptor"] == target["raw_descriptor"]
    for k in ("isa","words","abi","descriptor","rodata","flags"):
        row[k+"_equal"] = ref[k] == target[k]
        if not row[k+"_equal"]:
            issues.append(k)
    for k, v in ref["resources"].items():
        row[k+"_equal"] = v == target["resources"][k]
        if not row[k+"_equal"] or k == "wave" and v != 32:
            issues.append(k)
    row["equivalent"] = not issues
    raw = row["raw_code_equal"] and row["raw_descriptor_equal"]
    row["status"] = "different" if issues else "identical" if raw else "relocated"
    row["reason"] = ", ".join(issues)
    diff = []
    if issues:
        for field in ("abi","descriptor","rodata","resources","flags"):
            if ref[field] != target[field]:
                diff.extend(["- "+field+" "+serial(ref[field]),"+ "+field+" "+serial(target[field])])
        for field in ("lines","encoding"):
            diff.extend(difflib.unified_diff(ref[field],target[field],f"reference/{field}",f"linked/{field}",n=3,lineterm=""))
    return row, diff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--down",nargs="+",default=DOWN)
    args = parser.parse_args()
    if len(set(args.down)) != len(args.down) or not all(re.fullmatch(r"extra_down_\w+",n) for n in args.down):
        parser.error("supply distinct extra_down_* names")
    root = args.root.resolve()
    out = root/"direct"
    out.mkdir(exist_ok=True)
    linked = out/"linked"/"quants.hsaco"
    groups = ((root/"iqfix"/"linked"/"quants.hsaco",BASE),
              (root/"L0-last"/"challenge.co",LAST),(root/"L0-down"/"down.co",args.down))
    cache, rows = {}, []
    def inspect(path,name):
        if path not in cache:
            cache[path] = Module(path)
        return cache[path].inspect(name)
    for reference, names in groups:
        for name in names:
            parts, failures = {}, []
            for tag, path in (("ref",reference),("linked",linked)):
                try:
                    parts[tag] = inspect(path,name)
                except (ValueError, OSError, KeyError, IndexError, TypeError, struct.error) as exc:
                    failures.append(f"{tag} {type(exc).__name__} {exc}")
            if failures:
                row = dict(kernel=name,status="unverified",equivalent=False,reason=" | ".join(failures))
                for tag, part in parts.items():
                    row.update(details(tag,part))
                diffs = []
            else:
                row, diffs = compare(name,parts["ref"],parts["linked"])
            row["reference"] = str(reference.relative_to(root))
            row["linked"] = str(linked.relative_to(root))
            if not row["equivalent"]:
                folder = out/"isa-diffs"
                folder.mkdir(exist_ok=True)
                path = folder/(name+".diff")
                row["diff"] = str(path.relative_to(out))
                path.write_text("\n".join([row["reference"],row["linked"],name,row["reason"],*diffs])+"\n",
                                encoding="utf8")
            rows.append(row)
            print(name,row["status"],row["reason"],flush=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (out/"isa-check.csv").open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=fields,restval="N/A")
        writer.writeheader()
        writer.writerows(rows)
    if not all(r["equivalent"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
