#pragma once

// A minimal .npz reader for the committed goldens of tests/fixtures/inkling2_vision, the way
// tools/inkling2_vision/golden.py writes them: a ZIP container whose every member is a v1.0 .npy
// stream compressed with DEFLATE. The reader returns raw little-endian bytes with the dtype tag
// and shape, so each test interprets its own arrays (BF16 stays a uint16 bit pattern, exactly as
// the manifest documents). Refusals - unknown or non-native dtype, a compressed member that fails
// to inflate or fails its CRC, a truncated or mis-sized file, fortran order, a data descriptor or
// an encrypted member, a shape that disagrees with the stored byte count - throw
// std::runtime_error by name, the house test style. Qualified by test_inkling2_npz_reader
// against all 103 fixtures. Limitation: no ZIP64 support (member counts and offsets are parsed
// as 16/32 bit, EOCD scan is the classic 66 + 65535 window). The committed fixtures are far below
// the ZIP64 threshold; a container past it would hit the boundary checks of the central-directory
// walk and throw a named refusal, never a mis-parse (sizes are validated before every read).

#include <zlib.h>

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::testing {

// The dtype tags of the npy descrs golden.py writes. BF16 is uint16 bit patterns (<u2).
enum class NpyDtype : int { U8, I16, I32, I64, F32, F64, BF16 };

[[nodiscard]] inline std::size_t npy_element_size(NpyDtype dtype) {
    return dtype == NpyDtype::U8                                 ? 1
           : (dtype == NpyDtype::I16 || dtype == NpyDtype::BF16) ? 2
           : (dtype == NpyDtype::I32 || dtype == NpyDtype::F32)  ? 4
                                                                 : 8;
}

struct NpyArray {
    std::string name;
    NpyDtype dtype = NpyDtype::U8;
    std::vector<std::int64_t> shape;
    std::vector<std::uint8_t> bytes;

    [[nodiscard]] std::size_t elements() const {
        std::size_t count = 1;
        for (const auto dim : shape) { count *= std::size_t(dim); }
        return count;
    }
};

struct NpzFile {
    std::vector<NpyArray> arrays;

    [[nodiscard]] const NpyArray& at(std::string_view name) const {
        for (const auto& array : arrays) {
            if (array.name == name) { return array; }
        }
        throw std::runtime_error("the npz has no member " + std::string(name));
    }
};

namespace npz_detail {

[[nodiscard]] inline std::uint16_t le16(const std::uint8_t* p) {
    return std::uint16_t(p[0]) | (std::uint16_t(p[1]) << 8U);
}

[[nodiscard]] inline std::uint32_t le32(const std::uint8_t* p) {
    return le16(p) | (std::uint32_t(le16(p + 2)) << 16U);
}

[[nodiscard]] inline std::vector<std::uint8_t>
inflate(const std::uint8_t* data, std::size_t size, std::size_t expect, const std::string& what) {
    std::vector<std::uint8_t> out;
    out.reserve(expect);
    z_stream stream{};
    if (inflateInit2(&stream, -MAX_WBITS) != Z_OK) {
        throw std::runtime_error("zlib cannot start for " + what);
    }
    stream.next_in  = const_cast<Bytef*>(data);
    stream.avail_in = uInt(size);
    std::uint8_t buffer[65536];
    int code = Z_OK;
    while (code != Z_STREAM_END) {
        stream.next_out  = buffer;
        stream.avail_out = uInt(sizeof(buffer));
        code             = inflate(&stream, Z_NO_FLUSH);
        out.insert(out.end(), buffer, buffer + sizeof(buffer) - stream.avail_out);
        const bool stalled = stream.avail_in == 0 && stream.avail_out == sizeof(buffer);
        if ((code != Z_OK && code != Z_STREAM_END) || (stalled && code != Z_STREAM_END)) {
            inflateEnd(&stream);
            throw std::runtime_error("member " + what + " does not inflate");
        }
        if (out.size() > expect) { break; } // a garbage stream cannot grow the test memory
    }
    inflateEnd(&stream);
    if (out.size() != expect) {
        throw std::runtime_error("member " + what + " inflates to " + std::to_string(out.size()) +
                                 " bytes, the directory says " + std::to_string(expect));
    }
    return out;
}

// A v1.0 .npy stream: magic, the ASCII dict region of the declared length, then the raw
// little-endian elements from the end of that region. numpy ends the region with the '\n' after
// its alignment padding; older writers place the '\n' first and pad after it - both are accepted
// when the region's last newline really ends it.
inline void parse_npy(const std::vector<std::uint8_t>& stream, NpyArray& array) {
    const std::string& what = array.name;
    if (stream.size() < 10 || std::memcmp(stream.data(), "\x93NUMPY", 6) != 0 || stream[6] != 1 ||
        stream[7] != 0) {
        throw std::runtime_error("member " + what + " is not a v1.0 npy stream");
    }
    const std::size_t declared = std::size_t(le16(stream.data() + 8)); // bytes 10 .. 10+declared
    if (declared == 0 || 10 + declared > stream.size()) {
        throw std::runtime_error("member " + what + " is truncated inside its npy header");
    }
    const std::string_view region(reinterpret_cast<const char*>(stream.data()) + 10, declared);
    const auto newline = region.rfind('\n');
    if (newline == std::string_view::npos) {
        throw std::runtime_error("member " + what + " has no npy header terminator");
    }
    if (region.find_first_not_of(' ', newline + 1) != std::string_view::npos) {
        throw std::runtime_error("member " + what + " has no npy header terminator");
    }
    std::size_t dict_len = newline; // the dict text, alignment spaces dropped
    while (dict_len > 0 && region[dict_len - 1] == ' ') { --dict_len; }
    const std::string dict(region.substr(0, dict_len));
    // 'descr' is quoted, 'fortran_order' the bare token; both end at the next , } or '.
    const auto value_at = [&](std::string_view key) -> std::string_view {
        const auto found = dict.find(key), colon = dict.find(':', found);
        const auto begin =
            dict.find_first_not_of(" \'", colon == std::string::npos ? 0 : colon + 1);
        const auto end = dict.find_first_of(",}'", begin);
        if (found == std::string::npos || colon == std::string::npos ||
            begin == std::string::npos || end == std::string::npos) {
            throw std::runtime_error("member " + what + " has no readable " + std::string(key));
        }
        return std::string_view(dict).substr(begin, end - begin);
    };
    // '<' is little-endian, '|' numpy's not-applicable byte order (single-byte dtypes only);
    // anything else (big-endian, structured, complex, void) is refused.
    const auto descr  = value_at("'descr'");
    const auto width  = descr.size() > 2 ? std::atoi(std::string(descr.substr(2)).c_str()) : 0;
    const bool native = descr.size() >= 3 && (descr[0] == '<' || (descr[0] == '|' && width == 1));
    const char kind   = native ? descr[1] : '?';
    if (kind == 'u' && width == 1) {
        array.dtype = NpyDtype::U8;
    } else if (kind == 'u' && width == 2) {
        array.dtype = NpyDtype::BF16;
    } else if (kind == 'i' && width == 2) {
        array.dtype = NpyDtype::I16;
    } else if (kind == 'i' && width == 4) {
        array.dtype = NpyDtype::I32;
    } else if (kind == 'i' && width == 8) {
        array.dtype = NpyDtype::I64;
    } else if (kind == 'f' && width == 4) {
        array.dtype = NpyDtype::F32;
    } else if (kind == 'f' && width == 8) {
        array.dtype = NpyDtype::F64;
    } else {
        throw std::runtime_error((native ? "member " + what + " has unsupported dtype "
                                         : "member " + what + " has non-native byte order ") +
                                 std::string(descr));
    }
    if (value_at("'fortran_order'") != "False") {
        throw std::runtime_error("member " + what + " is fortran-ordered");
    }
    const auto key_at = dict.find("'shape'"), open = dict.find('(', key_at);
    const auto close = dict.find(')', open);
    if (key_at == std::string::npos || open == std::string::npos || close == std::string::npos) {
        throw std::runtime_error("member " + what + " has an unreadable shape");
    }
    for (std::size_t i = open + 1; i < close;) {
        std::size_t number = 0;
        bool any           = false;
        while (i < close && std::isdigit(static_cast<unsigned char>(dict[i]))) {
            number = number * 10 + (std::size_t(dict[i]) - std::size_t('0'));
            ++i;
            any = true;
        }
        if (any) { array.shape.push_back(std::int64_t(number)); }
        ++i; // the separating comma or space
    }
    const std::size_t payload_at = 10 + declared;
    std::size_t count            = 1;
    for (const auto dim : array.shape) { count *= std::size_t(dim); }
    if (payload_at + count * npy_element_size(array.dtype) != stream.size()) {
        throw std::runtime_error(
            "member " + what + " stores " + std::to_string(stream.size()) +
            " bytes, its shape needs " +
            std::to_string(payload_at + count * npy_element_size(array.dtype)));
    }
    array.bytes.assign(stream.begin() + long(payload_at), stream.end());
}

} // namespace npz_detail

// Parse an in-memory ZIP container (the npz bytes) into its npy members.
[[nodiscard]] inline NpzFile parse_npz(const std::vector<std::uint8_t>& file) {
    using namespace npz_detail;
    NpzFile out;
    constexpr std::size_t kEocdSpan = 66 + 65535; // EOCD 22 bytes, comment at most 65535
    const std::size_t low           = file.size() > kEocdSpan ? file.size() - kEocdSpan : 0;
    std::size_t eocd                = 0;
    bool found                      = false;
    for (std::size_t i = file.size(); i-- > low;) {
        if (i + 22 <= file.size() && le32(file.data() + i) == 0x06054b50U) {
            eocd  = i;
            found = true;
            break;
        }
    }
    if (!found) { throw std::runtime_error("the npz has no end-of-central-directory record"); }
    const auto entries          = le16(file.data() + eocd + 10);
    const std::size_t directory = le32(file.data() + eocd + 16);
    if (entries == 0 || directory + 46 > eocd) {
        throw std::runtime_error("the npz central directory is truncated");
    }
    std::size_t at = directory;
    for (std::uint16_t entry = 0; entry < entries; ++entry) {
        if (at + 46 > eocd || le32(file.data() + at) != 0x02014b50U) {
            throw std::runtime_error("the npz central directory is malformed");
        }
        const std::uint16_t flags    = le16(file.data() + at + 8);
        const std::uint16_t method   = le16(file.data() + at + 10);
        const std::uint32_t crc      = le32(file.data() + at + 16);
        const std::uint32_t packed   = le32(file.data() + at + 20);
        const std::uint32_t unpacked = le32(file.data() + at + 24);
        const std::uint32_t local    = le32(file.data() + at + 42);
        if (flags & (1U << 0 | 1U << 3)) {
            throw std::runtime_error("the npz uses encrypted members or data descriptors");
        }
        const std::string name(reinterpret_cast<const char*>(file.data() + at + 46),
                               le16(file.data() + at + 28));
        at += 46 + size_t(le16(file.data() + at + 28)) + size_t(le16(file.data() + at + 30)) +
              size_t(le16(file.data() + at + 32));
        if (local + 30 > eocd || le32(file.data() + local) != 0x04034b50U) {
            throw std::runtime_error("member " + name + " has no local header");
        }
        const std::size_t data =
            local + 30 + le16(file.data() + local + 26) + le16(file.data() + local + 28);
        if (data + packed > eocd) { throw std::runtime_error("member " + name + " is truncated"); }
        std::vector<std::uint8_t> npy;
        if (method == 0) {
            npy.assign(file.data() + data, file.data() + data + packed);
        } else if (method == 8) {
            npy = inflate(file.data() + data, packed, unpacked, name);
        } else {
            throw std::runtime_error("member " + name + " uses unsupported compression " +
                                     std::to_string(method));
        }
        if (crc32(0L, npy.data(), uLong(npy.size())) != crc) {
            throw std::runtime_error("member " + name + " fails its CRC-32");
        }
        if (name.size() < 4 || name.compare(name.size() - 4, 4, ".npy") != 0) {
            throw std::runtime_error("the npz member " + name + " is not a .npy");
        }
        NpyArray array;
        array.name = name.substr(0, name.size() - 4);
        parse_npy(npy, array);
        out.arrays.push_back(std::move(array));
    }
    return out;
}

[[nodiscard]] inline NpzFile read_npz(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) { throw std::runtime_error("cannot open " + path); }
    const std::vector<std::uint8_t> file{std::istreambuf_iterator<char>(input),
                                         std::istreambuf_iterator<char>()};
    try {
        return parse_npz(file);
    } catch (const std::runtime_error& error) {
        throw std::runtime_error(path + ": " + error.what());
    }
}

} // namespace ninfer::testing
