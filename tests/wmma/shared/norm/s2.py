"""Recover the exact S2 sources from the later L0 superset, without a second kernel copy."""
from hashlib import sha256
from pathlib import Path
import sys


SOURCES = {
    "norm.hip": "5998b7e048377407ecd33b9ad746fdcf9f52f01809131db8a85b636d23227255",
    "kernels/shared/norm/prompt.hpp": "b31b961d411d36dc8e636480a22cac616992415b865876de53d7a726d807ca02",
    "wave.hpp": "f425bceb647d7d7de7730f48e7609a2a65fe3531d6b490fc0b07f005d9ddc883",
}
MODULE = "81b59be50472cf9eac7609029ed993503b6c399eaf567b06fdd86978a3546641"


def sources(root):
    hip = Path(__file__).with_name("norm.hip").read_text(encoding="utf8")
    hip = hip.split("\n#define GROUPED_NORM", 1)[0]
    header = (root/"kernels/shared/norm/prompt.hpp").read_text(encoding="utf8")
    # Drop the grouped and biased experiments. Reproduce the original
    # register indexing and inline reduction, including compiler scheduling.
    header = header.split("\n    // Amortize one pair", 1)[0] + "};\n} // namespace shared_norm\n"
    start = header.index("    // The spacing at")
    header = header[:start] + header[header.index("    // Contiguous groups", start):]
    header = header.replace("    template<bool Biased = false>\n", "")
    start = header.index("            const U byte =")
    header = header[:start] + (
        "            const int q = live ? int(nearbyintf(v[e] * inv)) : 0;\n"
        "            bytes[e / 4] |= U(uint8_t(q)) << (8 * (e % 4));\n"
    ) + header[header.index("        }\n", start):]
    start = header.index("template<U Width>\n")
    header = header[:start] + header[header.index("template<U Width, U Streams, U GatePitch", start):]
    header = header.replace("tile_col(t)", "(t / 32) * 32 + (lane / 4) * 256 + (lane % 4) * 8")
    header = header.replace("        const float r = finish<Width>(partial, lane, epsilon);", """\
        // The two omitted upper XORs in total() only add +0 to these
        // nonnegative wave totals. No later operation reuses this LDS.
        float ss = partial[lane % 8];
        ss += partner<4>(ss);
        ss += partner<2>(ss);
        ss += partner<1>(ss);
        const float r = 1.f / sqrtf(ss / float(Width) + epsilon);""")
    wave = (root/"wave.hpp").read_text(encoding="utf8").replace("\n", "\r\n")
    for name, data in zip(SOURCES, (hip, header, wave), strict=True):
        raw = data.encode("utf8")
        if sha256(raw).hexdigest() != SOURCES[name]:
            raise ValueError("S2 source mismatch: "+name)
        yield name, raw


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if len(sys.argv) == 3 and sys.argv[2] == "--verify":
        actual = sha256((out/"norm.hsaco").read_bytes()).hexdigest()
        if actual != MODULE:
            raise ValueError("different S2 object; check compiler, paths and __hip_cuid_: "+actual)
        print("S2 HSACO SHA-256", actual)
    else:
        for name, data in sources(Path("crates/spud")):
            with (out/name).open("xb") as f:
                f.write(data)
