// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <fstream>

namespace ink2 {

class DiskSessionIo {
public:
    DiskSessionIo(std::fstream& file, bool reading) : file_(file), reading_(reading) {}

    bool block(void* data, size_t size) {
        auto* bytes = static_cast<char*>(data);
        if (reading_) file_.read(bytes, static_cast<std::streamsize>(size));
        else file_.write(bytes, static_cast<std::streamsize>(size));
        if (!file_) return false;
        for (size_t i = 0; i < size; ++i) hash_ = (hash_ ^ static_cast<uint8_t>(bytes[i])) * 1099511628211ull;
        return true;
    }

    bool finish() {
        uint64_t checksum = hash_;
        if (reading_) file_.read(reinterpret_cast<char*>(&checksum), sizeof(checksum));
        else file_.write(reinterpret_cast<const char*>(&checksum), sizeof(checksum));
        return file_ && checksum == hash_;
    }

    bool reading() const { return reading_; }

private:
    std::fstream& file_;
    bool reading_;
    uint64_t hash_ = 14695981039346656037ull;
};

}  // namespace ink2
