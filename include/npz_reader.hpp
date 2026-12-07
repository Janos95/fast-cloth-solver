#pragma once
// Minimal, header-only NumPy .npz / .npy reader (requires only zlib: -lz).
// Reads stored (method 0) and deflated (method 8) ZIP entries via Central Directory,
// parses NumPy v1.0 / v2.0 headers (<f4, <f8, <i4, <i8, <u1, |b1), and returns typed vectors.

#include <zlib.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace npz {

struct Array {
    std::string dtype; // e.g. "<f4", "<f8", "<i4", "<i8", "<u1", "|b1"
    bool fortran_order = false;
    std::vector<size_t> shape;
    std::vector<uint8_t> raw;

    size_t numel() const {
        size_t n = 1;
        for (size_t s : shape) n *= s;
        return n;
    }

    // Reorder N-D Fortran (column-major) flat buffer into C (row-major) order
    template <typename T>
    std::vector<T> to_c_order(std::vector<T>&& v) const {
        if (!fortran_order || shape.size() <= 1) return std::move(v);
        size_t n = v.size();
        size_t nd = shape.size();
        std::vector<size_t> f_stride(nd, 1), c_stride(nd, 1);
        for (size_t d = 1; d < nd; ++d) f_stride[d] = f_stride[d - 1] * shape[d - 1];
        for (size_t d = nd - 1; d-- > 0; ) c_stride[d] = c_stride[d + 1] * shape[d + 1];
        std::vector<T> out(n);
        for (size_t ci = 0; ci < n; ++ci) {
            size_t rem = ci, fi = 0;
            for (size_t d = 0; d < nd; ++d) {
                size_t coord = rem / c_stride[d];
                rem %= c_stride[d];
                fi += coord * f_stride[d];
            }
            out[ci] = v[fi];
        }
        return out;
    }

    std::vector<float> as_f32() const {
        size_t n = numel();
        std::vector<float> out(n);
        if (dtype == "<f4" || dtype == "f4") {
            std::memcpy(out.data(), raw.data(), n * sizeof(float));
        } else if (dtype == "<f8" || dtype == "f8") {
            const double* p = reinterpret_cast<const double*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
        } else if (dtype == "<i4" || dtype == "i4") {
            const int32_t* p = reinterpret_cast<const int32_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
        } else if (dtype == "<i8" || dtype == "i8") {
            const int64_t* p = reinterpret_cast<const int64_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
        } else {
            throw std::runtime_error("Unsupported dtype for as_f32: " + dtype);
        }
        return to_c_order(std::move(out));
    }

    std::vector<double> as_f64() const {
        size_t n = numel();
        std::vector<double> out(n);
        if (dtype == "<f8" || dtype == "f8") {
            std::memcpy(out.data(), raw.data(), n * sizeof(double));
        } else if (dtype == "<f4" || dtype == "f4") {
            const float* p = reinterpret_cast<const float*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<double>(p[i]);
        } else {
            throw std::runtime_error("Unsupported dtype for as_f64: " + dtype);
        }
        return to_c_order(std::move(out));
    }

    std::vector<int32_t> as_i32() const {
        size_t n = numel();
        std::vector<int32_t> out(n);
        if (dtype == "<i4" || dtype == "i4") {
            std::memcpy(out.data(), raw.data(), n * sizeof(int32_t));
        } else if (dtype == "<i8" || dtype == "i8") {
            const int64_t* p = reinterpret_cast<const int64_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(p[i]);
        } else if (dtype == "<u4" || dtype == "u4") {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(p[i]);
        } else {
            throw std::runtime_error("Unsupported dtype for as_i32: " + dtype);
        }
        return to_c_order(std::move(out));
    }
};

namespace detail {

inline uint16_t rd16(const uint8_t* p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }
inline uint32_t rd32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
inline uint64_t rd64(const uint8_t* p) {
    return uint64_t(rd32(p)) | (uint64_t(rd32(p + 4)) << 32);
}

inline Array parse_npy(const uint8_t* buf, size_t len) {
    if (len < 10 || std::memcmp(buf, "\x93NUMPY", 6) != 0)
        throw std::runtime_error("Invalid .npy magic");
    uint8_t major = buf[6];
    size_t hdr_len = (major == 1) ? rd16(buf + 8) : rd32(buf + 8);
    size_t data_off = (major == 1) ? (10 + hdr_len) : (12 + hdr_len);
    if (data_off > len) throw std::runtime_error("Truncated .npy header");

    std::string hdr(reinterpret_cast<const char*>(buf + (major == 1 ? 10 : 12)), hdr_len);
    Array arr;

    // Parse 'descr': '...'
    auto dp = hdr.find("'descr'");
    if (dp == std::string::npos) dp = hdr.find("\"descr\"");
    auto q1 = hdr.find_first_of("'\"", hdr.find(':', dp) + 1);
    auto q2 = hdr.find_first_of("'\"", q1 + 1);
    arr.dtype = hdr.substr(q1 + 1, q2 - q1 - 1);

    // Parse 'fortran_order': True/False
    auto fp = hdr.find("fortran_order");
    if (fp != std::string::npos) {
        auto tp = hdr.find("True", fp);
        auto sp_pos = hdr.find("shape", fp);
        arr.fortran_order = (tp != std::string::npos && (sp_pos == std::string::npos || tp < sp_pos));
    }

    // Parse 'shape': (...)
    auto sp = hdr.find("'shape'");
    if (sp == std::string::npos) sp = hdr.find("\"shape\"");
    auto p1 = hdr.find('(', sp);
    auto p2 = hdr.find(')', p1);
    std::string sstr = hdr.substr(p1 + 1, p2 - p1 - 1);
    size_t pos = 0;
    while (pos < sstr.size()) {
        while (pos < sstr.size() && (sstr[pos] == ' ' || sstr[pos] == ',')) ++pos;
        if (pos >= sstr.size()) break;
        size_t end = pos;
        while (end < sstr.size() && sstr[end] >= '0' && sstr[end] <= '9') ++end;
        if (end > pos) arr.shape.push_back(std::stoull(sstr.substr(pos, end - pos)));
        pos = end;
    }

    arr.raw.assign(buf + data_off, buf + len);
    return arr;
}

inline std::vector<uint8_t> inflate_raw(const uint8_t* src, size_t comp_size, size_t uncomp_size) {
    std::vector<uint8_t> out(uncomp_size);
    z_stream zs{};
    zs.next_in = const_cast<Bytef*>(src);
    zs.avail_in = static_cast<uInt>(comp_size);
    zs.next_out = out.data();
    zs.avail_out = static_cast<uInt>(uncomp_size);
    if (inflateInit2(&zs, -MAX_WBITS) != Z_OK)
        throw std::runtime_error("zlib inflateInit2 failed");
    int rc = inflate(&zs, Z_FINISH);
    inflateEnd(&zs);
    if (rc != Z_STREAM_END)
        throw std::runtime_error("zlib inflate failed (rc=" + std::to_string(rc) + ")");
    return out;
}

} // namespace detail

struct File {
    std::unordered_map<std::string, Array> arrays;

    bool has(const std::string& name) const { return arrays.find(name) != arrays.end(); }
    const Array& at(const std::string& name) const {
        auto it = arrays.find(name);
        if (it == arrays.end()) throw std::runtime_error("NPZ missing key: " + name);
        return it->second;
    }
};

inline File load(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open NPZ file: " + path);
    size_t fsize = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint8_t> data(fsize);
    ifs.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(fsize));

    // Locate End of Central Directory (EOCD: 0x06054b50)
    size_t scan_lo = (fsize > 65557) ? (fsize - 65557) : 0;
    size_t eocd = std::string::npos;
    for (size_t p = fsize - 22; ; --p) {
        if (detail::rd32(data.data() + p) == 0x06054b50u) { eocd = p; break; }
        if (p == scan_lo) break;
    }
    if (eocd == std::string::npos) throw std::runtime_error("Not a valid ZIP/NPZ: " + path);

    uint64_t cd_entries = detail::rd16(data.data() + eocd + 10);
    uint64_t cd_offset  = detail::rd32(data.data() + eocd + 16);

    // Handle ZIP64 EOCD locator if present
    if (cd_offset == 0xFFFFFFFFu && eocd >= 20 && detail::rd32(data.data() + eocd - 20) == 0x07064b50u) {
        uint64_t z64_off = detail::rd64(data.data() + eocd - 12);
        if (z64_off + 56 <= fsize && detail::rd32(data.data() + z64_off) == 0x06064b50u) {
            cd_entries = detail::rd64(data.data() + z64_off + 32);
            cd_offset  = detail::rd64(data.data() + z64_off + 48);
        }
    }

    File out;
    size_t cur = static_cast<size_t>(cd_offset);
    for (uint64_t e = 0; e < cd_entries; ++e) {
        if (cur + 46 > fsize || detail::rd32(data.data() + cur) != 0x02014b50u)
            throw std::runtime_error("Corrupt ZIP central directory in: " + path);
        uint16_t method = detail::rd16(data.data() + cur + 10);
        uint64_t comp_sz = detail::rd32(data.data() + cur + 20);
        uint64_t uncomp_sz = detail::rd32(data.data() + cur + 24);
        uint16_t name_len = detail::rd16(data.data() + cur + 28);
        uint16_t extra_len = detail::rd16(data.data() + cur + 30);
        uint16_t comm_len = detail::rd16(data.data() + cur + 32);
        uint64_t loc_off = detail::rd32(data.data() + cur + 42);

        std::string name(reinterpret_cast<const char*>(data.data() + cur + 46), name_len);
        // Check ZIP64 extra field if needed
        if (comp_sz == 0xFFFFFFFFu || uncomp_sz == 0xFFFFFFFFu || loc_off == 0xFFFFFFFFu) {
            size_t ep = cur + 46 + name_len, ee = ep + extra_len;
            while (ep + 4 <= ee) {
                uint16_t tag = detail::rd16(data.data() + ep);
                uint16_t sz = detail::rd16(data.data() + ep + 2);
                ep += 4;
                if (tag == 0x0001) {
                    size_t p = ep;
                    if (uncomp_sz == 0xFFFFFFFFu) { uncomp_sz = detail::rd64(data.data() + p); p += 8; }
                    if (comp_sz == 0xFFFFFFFFu)   { comp_sz = detail::rd64(data.data() + p); p += 8; }
                    if (loc_off == 0xFFFFFFFFu)   { loc_off = detail::rd64(data.data() + p); p += 8; }
                    break;
                }
                ep += sz;
            }
        }
        cur += 46 + name_len + extra_len + comm_len;

        // Strip trailing ".npy"
        if (name.size() > 4 && name.compare(name.size() - 4, 4, ".npy") == 0) {
            std::string key = name.substr(0, name.size() - 4);
            size_t lo = static_cast<size_t>(loc_off);
            uint16_t l_nlen = detail::rd16(data.data() + lo + 26);
            uint16_t l_elen = detail::rd16(data.data() + lo + 28);
            const uint8_t* payload = data.data() + lo + 30 + l_nlen + l_elen;
            if (method == 0) {
                out.arrays.emplace(std::move(key), detail::parse_npy(payload, static_cast<size_t>(uncomp_sz)));
            } else if (method == 8) {
                auto dec = detail::inflate_raw(payload, static_cast<size_t>(comp_sz), static_cast<size_t>(uncomp_sz));
                out.arrays.emplace(std::move(key), detail::parse_npy(dec.data(), dec.size()));
            } else {
                throw std::runtime_error("Unsupported ZIP compression method in: " + path);
            }
        }
    }
    return out;
}

} // namespace npz
